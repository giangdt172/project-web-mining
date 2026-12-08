"""Milestone 5: Frozen test evaluation, ablation suite, segment breakdowns, responded-vs-useful, and shift analyses (Section 9)."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from so_expert_rec.config import ExperimentConfig, config_to_dict
from so_expert_rec.evaluation.metrics import evaluate_ranked_user_ids
from so_expert_rec.evaluation.significance import (
    HypothesisTestResult,
    apply_holm_correction,
    compare_systems_paired,
)
from so_expert_rec.evaluation.tuning import (
    MonthlyEvalQueries,
    benchmark_online_b6_latency,
    evaluate_systems_on_batches,
    load_eval_queries_by_month,
)
from so_expert_rec.features.snapshot import (
    PrecomputedStore,
    load_question_bm25_texts,
    month_start_day,
)
from so_expert_rec.models.ltr import B7Artifact

ALL_TEST_SYSTEMS: tuple[str, ...] = (
    "B0",
    "B1",
    "B2",
    "B3",
    "B4",
    "B4w",
    "B4w_1hop",
    "B5",
    "B6_ppr_text",
    "B6_text_sim",
    "B6",
)


def _apply_holm_dict(
    hyp_results: dict[str, HypothesisTestResult],
    alpha: float = 0.05,
) -> dict[str, dict[str, Any]]:
    """Apply Holm-Bonferroni correction across a family of HypothesisTestResult objects."""
    raw_p = {hid: res.raw_p_value for hid, res in hyp_results.items()}
    adj = apply_holm_correction(raw_p, alpha=alpha)
    out: dict[str, dict[str, Any]] = {}
    for hid, res in hyp_results.items():
        holm_p, is_sig = adj[hid]
        out[hid] = asdict(replace(res, holm_p_value=holm_p, significant=is_sig))
    return out


def resolve_b5_fusion_reference(
    config: ExperimentConfig,
    b5_config: ExperimentConfig | None = None,
) -> tuple[str, dict[str, float]]:
    """Resolve the frozen 2-way B5 fusion `(method, weights)` reference.

    Priority:
    1. Explicit `b5_config` (e.g., `tuned_milestone3_config.yaml`).
    2. `b5_fusion_reference` block if embedded inside `config.raw`.
    3. Renormalized `(expertise, ppr)` weights from `config.fusion` (falling back to 0.5/0.5).
    """
    if b5_config is not None:
        return b5_config.fusion.method, dict(b5_config.fusion.weights)

    embedded = config.raw.get("b5_fusion_reference") if isinstance(config.raw, dict) else None
    if isinstance(embedded, dict) and "method" in embedded:
        w_raw = embedded.get("weights") or {"expertise": 0.5, "ppr": 0.5}
        return str(embedded["method"]), {str(k): float(v) for k, v in w_raw.items()}

    w = config.fusion.weights
    w_exp = float(w.get("expertise", 0.5))
    w_ppr = float(w.get("ppr", 0.5))
    denom = w_exp + w_ppr
    if denom > 0.0:
        w2 = {"expertise": w_exp / denom, "ppr": w_ppr / denom}
    else:
        w2 = {"expertise": 0.5, "ppr": 0.5}
    return config.fusion.method, w2


def apply_config_overrides(
    config: ExperimentConfig,
    overrides: dict[str, Any],
    ablation_name: str | None = None,
) -> tuple[ExperimentConfig, dict[str, Any]]:
    """Apply dotted-key ablation overrides (from `configs/ablations.yaml`) to an ExperimentConfig.

    For contrast ablations (`alt_expertise_variant`, `alt_fusion_method`), automatically flips to
    the opposite variant if the YAML override matches the tuned config's current setting so the
    ablation always measures a non-trivial contrast.
    """
    section_updates: dict[str, dict[str, Any]] = {}
    effective_overrides: dict[str, Any] = {}

    for dotted_key, value in overrides.items():
        if "." not in dotted_key:
            raise ValueError(f"Expected 'section.field' override key, got {dotted_key!r}")
        section_name, field_name = dotted_key.split(".", 1)
        if not hasattr(config, section_name):
            raise ValueError(f"Unknown config section {section_name!r} in override {dotted_key!r}")
        section_obj = getattr(config, section_name)
        if not hasattr(section_obj, field_name):
            raise ValueError(f"Unknown field {field_name!r} in section {section_name!r}")

        eff_val = value
        if ablation_name == "alt_expertise_variant" and dotted_key == "quality.expertise_variant":
            if str(value) == config.quality.expertise_variant:
                eff_val = "E_prod" if config.quality.expertise_variant == "E_sum" else "E_sum"
        elif ablation_name == "alt_fusion_method" and dotted_key == "fusion.method":
            if str(value) == config.fusion.method:
                eff_val = "linear" if config.fusion.method == "rrf" else "rrf"

        section_updates.setdefault(section_name, {})[field_name] = eff_val
        effective_overrides[dotted_key] = eff_val

    updated_sections: dict[str, Any] = {}
    for section_name, field_map in section_updates.items():
        updated_sections[section_name] = replace(getattr(config, section_name), **field_map)

    new_cfg = replace(config, **updated_sections)
    # Keep B2 tau aligned if quality.tau_days changed so H1 comparators stay consistent
    if "quality.tau_days" in effective_overrides:
        new_cfg = replace(
            new_cfg,
            baselines=replace(new_cfg.baselines, b2_tau_days=new_cfg.quality.tau_days),
        )
    return new_cfg, effective_overrides


def summarize_label_distribution(
    monthly_batches: list[MonthlyEvalQueries],
    label_mode: str = "useful",
) -> dict[str, Any]:
    """Report distribution of labeled answerers per question (Section 9.1)."""
    counts: list[int] = []
    for batch in monthly_batches:
        gt_list = batch.useful_ground_truth if label_mode == "useful" else batch.responded_ground_truth
        counts.extend(len(gt) for gt in gt_list)

    if not counts:
        return {
            "num_queries": 0,
            "mean_labeled_answerers": 0.0,
            "median_labeled_answerers": 0.0,
            "max_labeled_answerers": 0,
            "share_single_answerer": 0.0,
            "share_multi_answerer": 0.0,
            "histogram": {"1": 0, "2": 0, "3": 0, "4+": 0},
        }

    arr = np.asarray(counts, dtype=np.int64)
    n = arr.size
    return {
        "num_queries": int(n),
        "mean_labeled_answerers": float(arr.mean()),
        "median_labeled_answerers": float(np.median(arr)),
        "max_labeled_answerers": int(arr.max()),
        "share_single_answerer": float(np.mean(arr == 1)),
        "share_multi_answerer": float(np.mean(arr >= 2)),
        "histogram": {
            "1": int(np.sum(arr == 1)),
            "2": int(np.sum(arr == 2)),
            "3": int(np.sum(arr == 3)),
            "4+": int(np.sum(arr >= 4)),
        },
    }


def build_query_segment_metadata(
    monthly_batches: list[MonthlyEvalQueries],
    store: PrecomputedStore,
    label_mode: str = "useful",
    head_tag_percentile: float = 80.0,
) -> list[dict[str, Any]]:
    """Build strictly point-in-time per-query metadata aligned with concatenated `per_query` arrays.

    Computes the three Section 9.3 segment dimensions without leaking future events:
    1. `tag_frequency_bucket`: `"head_tags"` vs `"tail_tags"` (plus `"unseen_tags"`) using
       snapshot document frequency `df_M(t)` strictly `< YYYY-MM-01`.
    2. `answerer_history_bucket`: `"cold_start"` (0), `"few_history"` (1–4),
       `"moderate_history"` (5–19), `"many_history"` (>=20) based on the maximum historical
       cluster answer count `< YYYY-MM-01` among the query's labeled answerers.
    3. `answerer_count_bucket`: `"single_answerer"` (1) vs `"multi_answerer"` (>=2).
    """
    metadata: list[dict[str, Any]] = []
    num_users = len(store.user_ids)

    for batch in monthly_batches:
        snap_day = month_start_day(batch.month)
        q_end = int(np.searchsorted(store.question_days, snap_day, side="left"))
        if q_end > 0:
            tag_df = np.asarray(store.qt_matrix[:q_end].sum(axis=0)).ravel().astype(np.float64)
        else:
            tag_df = np.zeros(len(store.tags), dtype=np.float64)

        seen_df = tag_df[tag_df > 0.0]
        head_threshold = float(np.percentile(seen_df, head_tag_percentile)) if seen_df.size > 0 else 0.0

        ans_end = int(np.searchsorted(store.cum_votes.answer_days, snap_day, side="left"))
        if ans_end > 0 and num_users > 0:
            user_hist_counts = np.bincount(
                store.answer_user_idx[:ans_end],
                minlength=num_users,
            ).astype(np.int64)
        else:
            user_hist_counts = np.zeros(num_users, dtype=np.int64)

        gt_list = batch.useful_ground_truth if label_mode == "useful" else batch.responded_ground_truth
        qt_csr = batch.query_tag_matrix.tocsr()

        for i, qid in enumerate(batch.question_ids):
            # 1. Head vs tail tags strictly from snapshot df_M(t)
            tag_cols = qt_csr.indices[qt_csr.indptr[i] : qt_csr.indptr[i + 1]]
            if tag_cols.size == 0:
                mean_df = 0.0
                tag_bucket = "unseen_tags"
            else:
                q_dfs = tag_df[tag_cols]
                mean_df = float(q_dfs.mean())
                if float(q_dfs.max()) <= 0.0:
                    tag_bucket = "unseen_tags"
                elif mean_df >= head_threshold:
                    tag_bucket = "head_tags"
                else:
                    tag_bucket = "tail_tags"

            # 2. Labeled answerers' point-in-time historical answer count bucket
            gt = gt_list[i]
            n_labeled = len(gt)
            hist_vals: list[int] = []
            for uid in gt:
                u_idx = store.user_to_idx.get(int(uid))
                hist_vals.append(int(user_hist_counts[u_idx]) if u_idx is not None else 0)
            max_hist = max(hist_vals) if hist_vals else 0
            if max_hist == 0:
                hist_bucket = "cold_start"
            elif max_hist <= 4:
                hist_bucket = "few_history"
            elif max_hist <= 19:
                hist_bucket = "moderate_history"
            else:
                hist_bucket = "many_history"

            # 3. Single vs multiple labeled answerers
            cnt_bucket = "single_answerer" if n_labeled <= 1 else "multi_answerer"

            metadata.append(
                {
                    "month": batch.month,
                    "question_id": int(qid),
                    "num_labeled_answerers": int(n_labeled),
                    "answerer_count_bucket": cnt_bucket,
                    "tag_frequency_bucket": tag_bucket,
                    "mean_tag_df": mean_df,
                    "head_tag_df_threshold": head_threshold,
                    "answerer_history_bucket": hist_bucket,
                    "max_answerer_past_answers": int(max_hist),
                }
            )

    return metadata


def evaluate_segments(
    per_query_metrics: dict[str, dict[str, np.ndarray]],
    query_metadata: list[dict[str, Any]],
    segment_fields: tuple[str, ...] = (
        "tag_frequency_bucket",
        "answerer_history_bucket",
        "answerer_count_bucket",
    ),
) -> dict[str, Any]:
    """Break down per-system metrics by head vs tail tags, user history bucket, and 1 vs >=2 labeled answerers."""
    n_queries = len(query_metadata)
    if n_queries == 0:
        return {"num_queries": 0, "segments": {field: {} for field in segment_fields}}

    for sys_name, m_dict in per_query_metrics.items():
        for metric_name, arr in m_dict.items():
            if len(arr) != n_queries:
                raise ValueError(
                    f"Length mismatch for {sys_name}.{metric_name}: "
                    f"got {len(arr)}, expected {n_queries}"
                )

    canonical_order: dict[str, tuple[str, ...]] = {
        "tag_frequency_bucket": ("head_tags", "tail_tags", "unseen_tags"),
        "answerer_history_bucket": ("cold_start", "few_history", "moderate_history", "many_history"),
        "answerer_count_bucket": ("single_answerer", "multi_answerer"),
    }

    segments_out: dict[str, dict[str, Any]] = {}
    for field in segment_fields:
        vals = [str(row.get(field, "unknown")) for row in query_metadata]
        present = set(vals)
        ordered_buckets = [b for b in canonical_order.get(field, ()) if b in present]
        for extra in sorted(present - set(ordered_buckets)):
            ordered_buckets.append(extra)

        field_res: dict[str, Any] = {}
        for bucket in ordered_buckets:
            mask = np.asarray([v == bucket for v in vals], dtype=bool)
            count = int(mask.sum())
            if count == 0:
                continue

            sys_summary: dict[str, dict[str, float]] = {}
            for sys_name, m_dict in per_query_metrics.items():
                sys_summary[sys_name] = {
                    metric_name: float(np.asarray(arr, dtype=np.float64)[mask].mean())
                    for metric_name, arr in m_dict.items()
                }

            deltas: dict[str, float] = {}
            for pair_name, a_sys, b_sys in (
                ("H1_B3_minus_B2", "B3", "B2"),
                ("H2_B5_minus_B3", "B5", "B3"),
                ("H3_B4w_minus_B4", "B4w", "B4"),
                ("H4_B6_minus_B5", "B6", "B5"),
                ("B6_minus_B3", "B6", "B3"),
                ("B7_minus_B6", "B7", "B6"),
            ):
                if a_sys in sys_summary and b_sys in sys_summary:
                    if "ndcg@10" in sys_summary[a_sys] and "ndcg@10" in sys_summary[b_sys]:
                        deltas[pair_name] = float(
                            sys_summary[a_sys]["ndcg@10"] - sys_summary[b_sys]["ndcg@10"]
                        )

            field_res[bucket] = {
                "num_queries": count,
                "share_of_queries": float(count / n_queries),
                "systems": sys_summary,
                "ndcg10_deltas": deltas,
            }
        segments_out[field] = field_res

    return {"num_queries": n_queries, "segments": segments_out}


def evaluate_responded_vs_useful(
    system_rankings: dict[str, np.ndarray],
    useful_labels: list[dict[int, int]],
    responded_labels: list[dict[int, int]],
    bootstrap_samples: int = 1000,
    randomization_trials: int = 10_000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare systems (e.g., B0, B2, B3) on secondary 'responded' vs primary 'useful' labels (Section 9.5).

    Operates directly on precomputed `(N, K)` ranked user-ID arrays aligned with `useful_labels`
    and `responded_labels`. Queries without any positive label under a given definition are
    excluded from that definition's mean so denominators match Section 9.1.
    """
    n_total = len(useful_labels)
    if len(responded_labels) != n_total:
        raise ValueError("useful_labels and responded_labels must have identical lengths.")

    def _eval_under_labels(
        labels: list[dict[int, int]],
        tag: str,
    ) -> dict[str, Any]:
        keep_idx = [i for i, gt in enumerate(labels) if any(v > 0 for v in gt.values())]
        filtered_labels = [labels[i] for i in keep_idx]
        if not keep_idx:
            return {"num_queries": 0, "systems": {}, "comparisons": {}}

        per_sys_ndcg: dict[str, np.ndarray] = {}
        systems_out: dict[str, dict[str, float]] = {}
        for sys_name, ranked_uids in system_rankings.items():
            sub_ranked = np.asarray(ranked_uids, dtype=np.int64)[keep_idx]
            m = evaluate_ranked_user_ids(sub_ranked, filtered_labels, k_ndcg=10, k_recall=(5, 10), k_mrr=10)
            per_sys_ndcg[sys_name] = m["ndcg@10"]
            systems_out[sys_name] = {
                "ndcg_at_10": float(m["ndcg@10"].mean()),
                "recall_at_5": float(m["recall@5"].mean()),
                "recall_at_10": float(m["recall@10"].mean()),
                "mrr_at_10": float(m["mrr@10"].mean()),
            }

        comparisons: dict[str, dict[str, Any]] = {}
        for comp_name, sys_a, sys_b in (
            ("B3_vs_B2", "B3", "B2"),
            ("B3_vs_B0", "B3", "B0"),
            ("B2_vs_B0", "B2", "B0"),
        ):
            if sys_a in per_sys_ndcg and sys_b in per_sys_ndcg:
                res = compare_systems_paired(
                    hypothesis_id=f"{comp_name}_{tag}",
                    system_a=sys_a,
                    system_b=sys_b,
                    scores_a=per_sys_ndcg[sys_a],
                    scores_b=per_sys_ndcg[sys_b],
                    n_bootstrap=bootstrap_samples,
                    n_trials=randomization_trials,
                    alpha=alpha,
                    seed=seed,
                )
                comparisons[comp_name] = asdict(res)

        return {
            "num_queries": len(keep_idx),
            "systems": systems_out,
            "comparisons": comparisons,
        }

    useful_res = _eval_under_labels(useful_labels, "useful")
    responded_res = _eval_under_labels(responded_labels, "responded")

    h1_interpretation = "insufficient_systems"
    if "B3_vs_B2" in useful_res["comparisons"] and "B3_vs_B2" in responded_res["comparisons"]:
        u_delta = useful_res["comparisons"]["B3_vs_B2"]["delta_mean"]
        r_delta = responded_res["comparisons"]["B3_vs_B2"]["delta_mean"]
        if u_delta > 0.0 and r_delta <= 0.0:
            h1_interpretation = "quality_wins_useful_activity_wins_responded"
        elif u_delta > r_delta and u_delta > 0.0:
            h1_interpretation = "quality_gain_larger_on_useful_than_responded"
        elif u_delta <= 0.0:
            h1_interpretation = "no_quality_gain_on_useful"
        else:
            h1_interpretation = "quality_wins_both_similarly"

    return {
        "useful": useful_res,
        "responded": responded_res,
        "h1_contrast_interpretation": h1_interpretation,
    }


def run_responded_vs_useful_analysis(
    config: ExperimentConfig,
    snapshots_dir: Path,
    output_dir: Path,
    start_date: str,
    end_date: str,
    split_name: str = "test_main",
    systems: tuple[str, ...] = ("B0", "B2", "B3"),
    store: PrecomputedStore | None = None,
) -> dict[str, Any]:
    """Run full Section 9.5 responded-vs-useful contrast for H1 over a date split."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    processed_dir = config.paths.processed_dir
    if store is None:
        store = PrecomputedStore.load(processed_dir)

    strict_cfg = replace(
        config,
        baselines=replace(config.baselines, b2_tau_days=config.quality.tau_days),
    )

    useful_batches = load_eval_queries_by_month(
        processed_dir / "eval_queries.parquet",
        processed_dir / "labels.parquet",
        store.tag_to_idx,
        start_date,
        end_date,
        require_useful=True,
    )
    responded_batches = load_eval_queries_by_month(
        processed_dir / "eval_queries.parquet",
        processed_dir / "labels.parquet",
        store.tag_to_idx,
        start_date,
        end_date,
        require_useful=False,
    )

    useful_ev = evaluate_systems_on_batches(
        useful_batches,
        strict_cfg,
        store,
        processed_dir,
        snapshots_dir,
        systems=systems,
        label_mode="useful",
        use_snapshot_cache=True,
    )
    resp_ev = evaluate_systems_on_batches(
        responded_batches,
        strict_cfg,
        store,
        processed_dir,
        snapshots_dir,
        systems=systems,
        label_mode="responded",
        use_snapshot_cache=True,
    )

    def _compare(ev: dict[str, Any], tag: str) -> dict[str, Any]:
        pq = ev["per_query"]
        comps: dict[str, Any] = {}
        for cname, a, b in (("B3_vs_B2", "B3", "B2"), ("B3_vs_B0", "B3", "B0")):
            if a in pq and b in pq:
                comps[cname] = asdict(
                    compare_systems_paired(
                        hypothesis_id=f"{cname}_{tag}",
                        system_a=a,
                        system_b=b,
                        scores_a=pq[a]["ndcg@10"],
                        scores_b=pq[b]["ndcg@10"],
                        n_bootstrap=config.evaluation.bootstrap_samples,
                        n_trials=config.evaluation.randomization_trials,
                        alpha=config.evaluation.alpha,
                        seed=config.evaluation.random_seed,
                    )
                )
        return comps

    useful_comps = _compare(useful_ev, f"{split_name}_useful")
    resp_comps = _compare(resp_ev, f"{split_name}_responded")

    report = {
        "split": split_name,
        "start_date": start_date,
        "end_date": end_date,
        "useful": {
            "pool": useful_ev["pool"],
            "systems": useful_ev["systems"],
            "comparisons": useful_comps,
        },
        "responded": {
            "pool": resp_ev["pool"],
            "systems": resp_ev["systems"],
            "comparisons": resp_comps,
        },
    }
    (output_dir / f"responded_vs_useful_{split_name}.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def _run_h1_to_h4_holm(
    per_query: dict[str, dict[str, np.ndarray]],
    config: ExperimentConfig,
    tag: str,
) -> dict[str, Any]:
    """Compute H1–H4 Holm-Bonferroni significance tests plus standard diagnostics."""
    hyps: dict[str, HypothesisTestResult] = {}
    specs = [
        ("H1", "B3", "B2"),
        ("H2", "B5", "B3"),
        ("H3", "B4w", "B4"),
        ("H4", "B6", "B5"),
    ]
    for hid, sys_a, sys_b in specs:
        if sys_a in per_query and sys_b in per_query:
            hyps[hid] = compare_systems_paired(
                hypothesis_id=f"{hid}_{tag}",
                system_a=sys_a,
                system_b=sys_b,
                scores_a=per_query[sys_a]["ndcg@10"],
                scores_b=per_query[sys_b]["ndcg@10"],
                n_bootstrap=config.evaluation.bootstrap_samples,
                n_trials=config.evaluation.randomization_trials,
                alpha=config.evaluation.alpha,
                seed=config.evaluation.random_seed,
            )

    holm_dict = _apply_holm_dict(hyps, alpha=config.evaluation.alpha)

    diagnostics: dict[str, dict[str, Any]] = {}
    for dname, sys_a, sys_b in (
        ("B6_vs_B3", "B6", "B3"),
        ("B4w_vs_B4w_1hop", "B4w", "B4w_1hop"),
        ("B6_ppr_text_vs_B4w", "B6_ppr_text", "B4w"),
        ("B7_vs_B6", "B7", "B6"),
        ("B7_vs_B3", "B7", "B3"),
        ("B7_vs_B5", "B7", "B5"),
    ):
        if sys_a in per_query and sys_b in per_query:
            diagnostics[dname] = asdict(
                compare_systems_paired(
                    hypothesis_id=f"{dname}_{tag}",
                    system_a=sys_a,
                    system_b=sys_b,
                    scores_a=per_query[sys_a]["ndcg@10"],
                    scores_b=per_query[sys_b]["ndcg@10"],
                    n_bootstrap=config.evaluation.bootstrap_samples,
                    n_trials=config.evaluation.randomization_trials,
                    alpha=config.evaluation.alpha,
                    seed=config.evaluation.random_seed,
                )
            )

    return {"hypotheses_holm": holm_dict, "diagnostics": diagnostics}


def _write_systems_csv(path: Path, systems: dict[str, dict[str, Any]]) -> None:
    fieldnames = [
        "system",
        "num_queries",
        "ndcg_at_10",
        "recall_at_5",
        "recall_at_10",
        "mrr_at_10",
        "top1pct_slot_share",
        "gini_top5",
        "batch_p50_ms",
        "batch_p95_ms",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for sys_name, metrics in systems.items():
            lat = metrics.get("batch_latency_ms", {})
            writer.writerow(
                {
                    "system": sys_name,
                    "num_queries": metrics["num_queries"],
                    "ndcg_at_10": f"{metrics['ndcg_at_10']:.6f}",
                    "recall_at_5": f"{metrics['recall_at_5']:.6f}",
                    "recall_at_10": f"{metrics['recall_at_10']:.6f}",
                    "mrr_at_10": f"{metrics['mrr_at_10']:.6f}",
                    "top1pct_slot_share": f"{metrics['top1pct_slot_share']:.6f}",
                    "gini_top5": f"{metrics['gini_top5']:.6f}",
                    "batch_p50_ms": f"{lat.get('p50_ms', 0.0):.3f}",
                    "batch_p95_ms": f"{lat.get('p95_ms', 0.0):.3f}",
                }
            )


def _write_monthly_trends_csv(
    path: Path,
    per_month: list[dict[str, Any]],
    focus_systems: tuple[str, ...] = ("B0", "B2", "B3", "B4w", "B5", "B6"),
) -> None:
    present_sys = [
        s for s in focus_systems if per_month and s in per_month[0].get("systems", {})
    ]
    fieldnames = [
        "month",
        "num_queries",
        "pool_size",
        "candidate_recall",
        "cold_start_share",
        *[f"{s}_ndcg10" for s in present_sys],
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rec in per_month:
            row: dict[str, Any] = {
                "month": rec["month"],
                "num_queries": rec["num_queries"],
                "pool_size": rec["pool_size"],
                "candidate_recall": f"{rec['candidate_recall']:.6f}",
                "cold_start_share": f"{rec['cold_start_share']:.6f}",
            }
            for s in present_sys:
                row[f"{s}_ndcg10"] = f"{rec['systems'][s]['ndcg_at_10']:.6f}"
            writer.writerow(row)


def run_ablation_suite(
    tuned_config: ExperimentConfig,
    ablations_path: Path,
    snapshots_dir: Path,
    output_dir: Path,
    store: PrecomputedStore | None = None,
    b5_fusion_override: tuple[str, dict[str, float]] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    split_name: str = "test_main",
    systems: tuple[str, ...] = ("B3", "B4w", "B5", "B6"),
    ablation_names: list[str] | None = None,
) -> dict[str, Any]:
    """Run all Section 9.2 ablations on B5/B6 (plus B3/B4w) and export summary tables."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    processed_dir = tuned_config.paths.processed_dir
    if store is None:
        store = PrecomputedStore.load(processed_dir)

    with Path(ablations_path).open("r", encoding="utf-8") as fh:
        abl_yaml = yaml.safe_load(fh) or {}
    abl_specs: dict[str, dict[str, Any]] = abl_yaml.get("ablations", {})
    if ablation_names is not None:
        unknown = [n for n in ablation_names if n not in abl_specs]
        if unknown:
            raise ValueError(f"Unknown ablation names {unknown}; available: {sorted(abl_specs)}")
        abl_specs = {n: abl_specs[n] for n in ablation_names}

    if start_date is None or end_date is None:
        if split_name == "val_all":
            start_date = tuned_config.splits.val_tune_start
            end_date = tuned_config.splits.val_check_end
        elif split_name == "val_check":
            start_date = tuned_config.splits.val_check_start
            end_date = tuned_config.splits.val_check_end
        elif split_name == "test_shift":
            if not tuned_config.splits.has_shift_test():
                raise ValueError("test_shift split is not configured (test_shift_start/end is null).")
            assert tuned_config.splits.test_shift_start is not None
            assert tuned_config.splits.test_shift_end is not None
            start_date = tuned_config.splits.test_shift_start
            end_date = tuned_config.splits.test_shift_end
        else:
            start_date = tuned_config.splits.test_main_start
            end_date = tuned_config.splits.test_main_end

    batches = load_eval_queries_by_month(
        processed_dir / "eval_queries.parquet",
        processed_dir / "labels.parquet",
        store.tag_to_idx,
        start_date,
        end_date,
        require_useful=True,
    )
    question_bm25_texts = (
        load_question_bm25_texts(processed_dir, store)
        if any(s in ("B6_ppr_text", "B6_text_sim", "B6") for s in systems)
        else None
    )

    b5_ref = b5_fusion_override or resolve_b5_fusion_reference(tuned_config)

    # 1. Reference full tuned system
    full_ev = evaluate_systems_on_batches(
        batches,
        tuned_config,
        store,
        processed_dir,
        snapshots_dir,
        systems=systems,
        use_snapshot_cache=True,
        b5_fusion_override=b5_ref,
        question_bm25_texts=question_bm25_texts,
    )

    # 2. Run each single-component ablation
    ablation_results: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []

    for abl_name, spec in abl_specs.items():
        desc = str(spec.get("description", ""))
        raw_overrides = dict(spec.get("overrides", {}))
        abl_cfg, eff_overrides = apply_config_overrides(
            tuned_config, raw_overrides, ablation_name=abl_name
        )

        # Keep B5 fusion aligned if fusion.method is being ablated
        abl_b5_ref = b5_ref
        if "fusion.method" in eff_overrides:
            abl_method = str(eff_overrides["fusion.method"])
            abl_b5_ref = (abl_method, dict(b5_ref[1]))

        abl_ev = evaluate_systems_on_batches(
            batches,
            abl_cfg,
            store,
            processed_dir,
            snapshots_dir,
            systems=systems,
            use_snapshot_cache=True,
            b5_fusion_override=abl_b5_ref,
            question_bm25_texts=question_bm25_texts,
        )

        deltas_vs_full: dict[str, dict[str, Any]] = {}
        for sys_name in systems:
            comp = compare_systems_paired(
                hypothesis_id=f"ablation_{abl_name}_{sys_name}",
                system_a=f"{sys_name}_{abl_name}",
                system_b=f"{sys_name}_full",
                scores_a=abl_ev["per_query"][sys_name]["ndcg@10"],
                scores_b=full_ev["per_query"][sys_name]["ndcg@10"],
                n_bootstrap=tuned_config.evaluation.bootstrap_samples,
                n_trials=tuned_config.evaluation.randomization_trials,
                alpha=tuned_config.evaluation.alpha,
                seed=tuned_config.evaluation.random_seed,
            )
            deltas_vs_full[sys_name] = asdict(comp)

            m = abl_ev["systems"][sys_name]
            csv_rows.append(
                {
                    "ablation": abl_name,
                    "description": desc,
                    "system": sys_name,
                    "ndcg_at_10": f"{m['ndcg_at_10']:.6f}",
                    "delta_ndcg10_vs_full": f"{comp.delta_mean:+.6f}",
                    "ci_low": f"{comp.ci_low:+.6f}",
                    "ci_high": f"{comp.ci_high:+.6f}",
                    "p_value": f"{comp.raw_p_value:.6g}",
                    "recall_at_5": f"{m['recall_at_5']:.6f}",
                    "recall_at_10": f"{m['recall_at_10']:.6f}",
                    "mrr_at_10": f"{m['mrr_at_10']:.6f}",
                    "top1pct_slot_share": f"{m['top1pct_slot_share']:.6f}",
                    "gini_top5": f"{m['gini_top5']:.6f}",
                    "candidate_recall": f"{abl_ev['pool']['candidate_recall']:.6f}",
                }
            )

        ablation_results[abl_name] = {
            "description": desc,
            "requested_overrides": raw_overrides,
            "effective_overrides": eff_overrides,
            "pool": abl_ev["pool"],
            "systems": abl_ev["systems"],
            "delta_vs_full_ndcg10": deltas_vs_full,
        }

    report = {
        "split": split_name,
        "start_date": start_date,
        "end_date": end_date,
        "systems": list(systems),
        "b5_fusion_reference": {"method": b5_ref[0], "weights": b5_ref[1]},
        "full_reference": {
            "pool": full_ev["pool"],
            "systems": full_ev["systems"],
        },
        "ablations": ablation_results,
    }

    (output_dir / f"ablations_{split_name}.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    csv_path = output_dir / f"ablations_{split_name}.csv"
    if csv_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    # Compact Markdown table focused on B5 and B6 (or evaluated systems)
    md_lines = [
        f"# Ablation Suite ({split_name}: {start_date} to {end_date})",
        "",
        "| Ablation | System | NDCG@10 | Δ vs Full | 95% CI | p-value | Rec@10 | Top1% |",
        "|---|---|---:|---:|---|---:|---:|---:|",
    ]
    for sys_name in systems:
        fm = full_ev["systems"][sys_name]
        md_lines.append(
            f"| `full` (reference) | {sys_name} | {fm['ndcg_at_10']:.4f} | +0.0000 | — | — | "
            f"{fm['recall_at_10']:.4f} | {fm['top1pct_slot_share']:.3f} |"
        )
    for abl_name, abl_data in ablation_results.items():
        for sys_name in systems:
            m = abl_data["systems"][sys_name]
            d = abl_data["delta_vs_full_ndcg10"][sys_name]
            md_lines.append(
                f"| `{abl_name}` | {sys_name} | {m['ndcg_at_10']:.4f} | {d['delta_mean']:+.4f} | "
                f"[{d['ci_low']:+.4f}, {d['ci_high']:+.4f}] | {d['raw_p_value']:.4g} | "
                f"{m['recall_at_10']:.4f} | {m['top1pct_slot_share']:.3f} |"
            )
    (output_dir / f"ablations_{split_name}.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def evaluate_distribution_shift(
    frozen_config: ExperimentConfig,
    snapshots_dir: Path,
    output_dir: Path,
    store: PrecomputedStore | None = None,
    b5_fusion_override: tuple[str, dict[str, float]] | None = None,
    systems: tuple[str, ...] = ALL_TEST_SYSTEMS,
    b7_artifact: B7Artifact | None = None,
) -> dict[str, Any]:
    """Run frozen systems on the post-Nov-2022 shift test window and report per-month trends (Section 9.5)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    processed_dir = frozen_config.paths.processed_dir
    if store is None:
        store = PrecomputedStore.load(processed_dir)

    strict_cfg = replace(
        frozen_config,
        baselines=replace(
            frozen_config.baselines,
            b2_tau_days=frozen_config.quality.tau_days,
            b4_damping=frozen_config.graph.damping,
        ),
    )
    b5_ref = b5_fusion_override or resolve_b5_fusion_reference(frozen_config)
    eval_systems = (*systems, "B7") if (b7_artifact is not None and "B7" not in systems) else systems
    resolved_b7 = (
        replace(b7_artifact, b2_tau_days=frozen_config.baselines.b2_tau_days)
        if (b7_artifact is not None and b7_artifact.b2_tau_days is None)
        else b7_artifact
    )

    if not frozen_config.splits.has_shift_test():
        raise ValueError("test_shift split is not configured (test_shift_start/end is null).")
    assert frozen_config.splits.test_shift_start is not None
    assert frozen_config.splits.test_shift_end is not None
    shift_batches = load_eval_queries_by_month(
        processed_dir / "eval_queries.parquet",
        processed_dir / "labels.parquet",
        store.tag_to_idx,
        frozen_config.splits.test_shift_start,
        frozen_config.splits.test_shift_end,
        require_useful=True,
    )
    question_bm25_texts = (
        load_question_bm25_texts(processed_dir, store)
        if any(s in ("B6_ppr_text", "B6_text_sim", "B6", "B7") for s in eval_systems)
        else None
    )

    ev = evaluate_systems_on_batches(
        shift_batches,
        strict_cfg,
        store,
        processed_dir,
        snapshots_dir,
        systems=eval_systems,
        use_snapshot_cache=True,
        b5_fusion_override=b5_ref,
        question_bm25_texts=question_bm25_texts,
        b7_artifact=resolved_b7,
    )
    hyp_pack = _run_h1_to_h4_holm(ev["per_query"], frozen_config, tag="test_shift")
    seg_meta = build_query_segment_metadata(shift_batches, store, label_mode="useful")
    segments = evaluate_segments(ev["per_query"], seg_meta)
    label_dist = summarize_label_distribution(shift_batches, label_mode="useful")

    report = {
        "split": "test_shift",
        "start_date": frozen_config.splits.test_shift_start,
        "end_date": frozen_config.splits.test_shift_end,
        "b5_fusion_reference": {"method": b5_ref[0], "weights": b5_ref[1]},
        "pool": ev["pool"],
        "label_distribution": label_dist,
        "systems": ev["systems"],
        "hypotheses_holm": hyp_pack["hypotheses_holm"],
        "diagnostics": hyp_pack["diagnostics"],
        "segments": segments,
        "per_month": ev["per_month"],
    }

    (output_dir / "test_shift_evaluation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    _write_systems_csv(output_dir / "test_shift_systems.csv", ev["systems"])
    _write_monthly_trends_csv(output_dir / "test_shift_monthly_trends.csv", ev["per_month"])
    return report


def run_frozen_test_evaluation(
    frozen_config: ExperimentConfig,
    snapshots_dir: Path,
    output_dir: Path,
    store: PrecomputedStore | None = None,
    b5_fusion_override: tuple[str, dict[str, float]] | None = None,
    systems: tuple[str, ...] = ALL_TEST_SYSTEMS,
    run_shift: bool = True,
    run_latency_benchmark: bool = True,
    b7_artifact: B7Artifact | None = None,
) -> dict[str, Any]:
    """Execute single-touch frozen test evaluation on main test (pre-Nov 2022) and shift test (Section 9)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    processed_dir = frozen_config.paths.processed_dir
    if store is None:
        store = PrecomputedStore.load(processed_dir)

    strict_cfg = replace(
        frozen_config,
        baselines=replace(
            frozen_config.baselines,
            b2_tau_days=frozen_config.quality.tau_days,
            b4_damping=frozen_config.graph.damping,
        ),
    )
    b5_ref = b5_fusion_override or resolve_b5_fusion_reference(frozen_config)
    eval_systems = (*systems, "B7") if (b7_artifact is not None and "B7" not in systems) else systems
    resolved_b7 = (
        replace(b7_artifact, b2_tau_days=frozen_config.baselines.b2_tau_days)
        if (b7_artifact is not None and b7_artifact.b2_tau_days is None)
        else b7_artifact
    )

    main_batches = load_eval_queries_by_month(
        processed_dir / "eval_queries.parquet",
        processed_dir / "labels.parquet",
        store.tag_to_idx,
        frozen_config.splits.test_main_start,
        frozen_config.splits.test_main_end,
        require_useful=True,
    )
    question_bm25_texts = (
        load_question_bm25_texts(processed_dir, store)
        if any(s in ("B6_ppr_text", "B6_text_sim", "B6", "B7") for s in eval_systems)
        else None
    )

    main_ev = evaluate_systems_on_batches(
        main_batches,
        strict_cfg,
        store,
        processed_dir,
        snapshots_dir,
        systems=eval_systems,
        use_snapshot_cache=True,
        b5_fusion_override=b5_ref,
        question_bm25_texts=question_bm25_texts,
        b7_artifact=resolved_b7,
    )
    main_hyps = _run_h1_to_h4_holm(main_ev["per_query"], frozen_config, tag="test_main")
    main_seg_meta = build_query_segment_metadata(main_batches, store, label_mode="useful")
    main_segments = evaluate_segments(main_ev["per_query"], main_seg_meta)
    main_label_dist = summarize_label_distribution(main_batches, label_mode="useful")

    latency_report: dict[str, Any] = {}
    if run_latency_benchmark and main_batches and "B6" in eval_systems:
        latency_report = benchmark_online_b6_latency(
            batch=main_batches[-1],
            config=frozen_config,
            store=store,
            processed_dir=processed_dir,
            snapshots_dir=snapshots_dir,
            question_bm25_texts=question_bm25_texts,
        )

    main_section = {
        "split": "test_main",
        "start_date": frozen_config.splits.test_main_start,
        "end_date": frozen_config.splits.test_main_end,
        "pool": main_ev["pool"],
        "label_distribution": main_label_dist,
        "systems": main_ev["systems"],
        "hypotheses_holm": main_hyps["hypotheses_holm"],
        "diagnostics": main_hyps["diagnostics"],
        "segments": main_segments,
        "per_month": main_ev["per_month"],
    }

    shift_section: dict[str, Any] | None = None
    if run_shift and frozen_config.splits.has_shift_test():
        shift_section = evaluate_distribution_shift(
            frozen_config=frozen_config,
            snapshots_dir=snapshots_dir,
            output_dir=output_dir,
            store=store,
            b5_fusion_override=b5_ref,
            systems=eval_systems,
            b7_artifact=resolved_b7,
        )

    report: dict[str, Any] = {
        "config": config_to_dict(frozen_config),
        "b5_fusion_reference": {"method": b5_ref[0], "weights": b5_ref[1]},
        "test_main": main_section,
        "test_shift": shift_section,
        "online_b6_latency_benchmark": latency_report,
    }

    (output_dir / "test_evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_systems_csv(output_dir / "test_main_systems.csv", main_ev["systems"])
    _write_monthly_trends_csv(output_dir / "test_main_monthly_trends.csv", main_ev["per_month"])

    # Export combined H1–H4 Holm table CSV
    hyp_rows: list[dict[str, Any]] = []
    for split_key, sec in (("test_main", main_section), ("test_shift", shift_section)):
        if sec is None:
            continue
        for hid in ("H1", "H2", "H3", "H4"):
            if hid in sec["hypotheses_holm"]:
                h = sec["hypotheses_holm"][hid]
                hyp_rows.append(
                    {
                        "split": split_key,
                        "hypothesis": hid,
                        "system_a": h["system_a"],
                        "system_b": h["system_b"],
                        "mean_a": f"{h['mean_a']:.6f}",
                        "mean_b": f"{h['mean_b']:.6f}",
                        "delta_mean": f"{h['delta_mean']:+.6f}",
                        "ci_low": f"{h['ci_low']:+.6f}",
                        "ci_high": f"{h['ci_high']:+.6f}",
                        "raw_p_value": f"{h['raw_p_value']:.6g}",
                        "holm_p_value": f"{h['holm_p_value']:.6g}",
                        "significant": h["significant"],
                    }
                )
    if hyp_rows:
        with (output_dir / "test_hypotheses_holm.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(hyp_rows[0].keys()))
            writer.writeheader()
            writer.writerows(hyp_rows)

    return report
