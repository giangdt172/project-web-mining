"""Milestone 7: B7 LambdaRank features, months 1-4 selection, and the months 5-6 decision (Section 7).

Protocol: every choice (feature set, starting ranking, tree size, number of trees) is made by
leave-one-month-out cross-validation on validation months 1-4. The chosen model is then trained on
all four months and compared once with linear fusion (B6) on months 5-6.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

from so_expert_rec.config import ExperimentConfig
from so_expert_rec.evaluation.metrics import compute_load_concentration, evaluate_ranked_user_ids
from so_expert_rec.evaluation.significance import compare_systems_paired, paired_bootstrap_ci
from so_expert_rec.evaluation.tuning import (
    MonthlyEvalQueries,
    evaluate_systems_on_batches,
    load_eval_queries_by_month,
)
from so_expert_rec.features.availability import (
    compute_days_since_last_answer,
    compute_hour_of_week_share,
)
from so_expert_rec.features.expertise import build_query_tag_weights
from so_expert_rec.features.snapshot import (
    MonthlySnapshot,
    PrecomputedStore,
    build_decayed_activity_matrix,
    build_or_load_bm25_snapshot,
    build_or_load_graph_snapshot,
    build_or_load_snapshot,
    build_recent_tag_counts,
    build_snapshot_question_user_qtau,
    load_question_bm25_texts,
    month_start_ts,
)
from so_expert_rec.models.baselines import (
    score_b0_recent_tag_activity,
    score_b1_reputation_proxy,
    score_b2_decayed_activity,
    score_b3_quality_expertise,
    score_b4_ppr,
    score_b5_fusion,
    score_b6_fusion,
    score_b6_ppr_with_text,
    score_b6_text_sim,
)
from so_expert_rec.models.candidates import build_shared_candidate_pool
from so_expert_rec.models.fusion import (
    make_tie_break_keys,
    normalize_component_scores,
    rank_candidates_with_tie_break,
)
from so_expert_rec.models.ltr import (
    BASE_PARAMS,
    LTRModel,
    feature_importance,
    predict_b7_scores,
    save_ltr_model,
    train_b7_lambdarank,
)
from so_expert_rec.retrieval.bm25 import retrieve_bm25_batch

COMPONENTS = (
    "b0_recent_activity",
    "b1_reputation",
    "b2_decayed_activity",
    "b3_expertise",
    "b4w_ppr",
    "question_ppr",
    "text_sim",
)
# All feature columns, in matrix order. `z_*` is the Section 7 Step 2 per-query normalization.
FEATURE_NAMES = (
    *(f"z_{c}" for c in COMPONENTS),
    "z_hour_of_week_share",
    "days_since_last_answer",
    *COMPONENTS,
    "hour_of_week_share",
)
AVAILABILITY_FEATURES = frozenset(
    {"z_hour_of_week_share", "days_since_last_answer", "hour_of_week_share"}
)
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "z": FEATURE_NAMES[: len(COMPONENTS) + 2],
    "z+raw": FEATURE_NAMES,
}

# Seed weight of the question-seeded PPR feature when the tuned config has gamma = 0, where the
# feature would just repeat `b4w_ppr`. 0.4 is the spec's starting value (Section 9.4), not tuned.
FALLBACK_SEED_GAMMA = 0.4

# The whole search space; it is searched on months 1-4 only.
GRID: dict[str, tuple[Any, ...]] = {
    "base": ("none", "b6"),
    "feature_set": ("z", "z+raw"),
    "num_leaves": (4, 8, 16),
    "min_data_in_leaf": (500, 100),
}
ITERATIONS = (5, 10, 20, 30, 50, 75, 100, 150, 200)

REFERENCE_SYSTEMS = ("B3", "B5", "B6")
METRICS = ("ndcg@10", "recall@5", "recall@10", "mrr@10")
MAX_MONTH_MATRIX_BYTES = 2 * 1024**3


@dataclass(frozen=True)
class LTRSetting:
    """One LTR configuration. `base="b6"` boosts from the linear-fusion score instead of from 0."""

    base: str
    feature_set: str
    num_leaves: int
    min_data_in_leaf: int
    iterations: int
    availability: bool = True

    def feature_names(self) -> list[str]:
        names = FEATURE_SETS[self.feature_set]
        return [n for n in names if self.availability or n not in AVAILABILITY_FEATURES]

    def params(self) -> dict[str, Any]:
        return {"num_leaves": self.num_leaves, "min_data_in_leaf": self.min_data_in_leaf}

    def complexity(self) -> tuple[Any, ...]:
        """Sort key, simplest first (Section 9.4: prefer the simpler of two tied configurations)."""
        return (
            self.base != "none",
            len(FEATURE_SETS[self.feature_set]),
            self.num_leaves,
            -self.min_data_in_leaf,
            self.iterations,
        )


@dataclass
class MonthFeatures:
    """Features and labels of every (query, pool user) pair in one month."""

    month: str
    question_ids: np.ndarray            # (B,)
    pool_user_ids: np.ndarray           # (P,)
    asker_pos: np.ndarray               # (B,) position in the pool, -1 if not in it
    ground_truth: list[dict[int, int]]  # full ground truth, including out-of-pool answerers
    tie_keys: np.ndarray                # (B, P)
    x: np.ndarray                       # (B, P, F) float32, columns FEATURE_NAMES
    labels: np.ndarray                  # (B, P) int8
    reference_scores: dict[str, np.ndarray]  # B3 / B5 / B6 -> (B, P)
    b6_base: np.ndarray                 # (B, P) B6 score scaled to unit std per query


def retrieve_similar_questions(
    batch: MonthlyEvalQueries,
    snapshot: MonthlySnapshot,
    config: ExperimentConfig,
    store: PrecomputedStore,
    question_texts: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Retrieve past questions for one month's queries: `(indices, scores)` as `retrieve_bm25_batch`.

    The only text-retrieval call in this module. Dense and hybrid variants use Milestone 6's retriever.
    """
    if config.retrieval.variant != "bm25":
        try:
            from so_expert_rec.features.snapshot import build_text_retriever
        except ImportError as exc:
            raise NotImplementedError(
                f"retrieval.variant={config.retrieval.variant!r} needs Milestone 6 retrieval."
            ) from exc
        retriever = build_text_retriever(
            month=batch.month,
            config=config,
            processed_dir=config.paths.processed_dir,
            snapshots_dir=config.paths.snapshots_dir,
            store=store,
            question_bm25_texts=question_texts,
        )
        return retriever.retrieve(batch.bm25_texts, batch.question_ids, config.retrieval.top_k)
    index = build_or_load_bm25_snapshot(
        month=batch.month,
        processed_dir=config.paths.processed_dir,
        snapshots_dir=config.paths.snapshots_dir,
        store=store,
        snapshot=snapshot,
        question_bm25_texts=question_texts,
    )
    return retrieve_bm25_batch(index, batch.bm25_texts, top_k=config.retrieval.top_k)


def load_query_timestamps(eval_queries_parquet: Path, question_ids: np.ndarray) -> np.ndarray:
    """Return each question's creation time in UTC epoch seconds."""
    con = duckdb.connect()
    try:
        rows = con.execute(
            "SELECT question_id::BIGINT, EPOCH(creation_date)::DOUBLE FROM read_parquet(?)",
            [str(eval_queries_parquet)],
        ).fetchall()
    finally:
        con.close()
    by_id = dict(rows)
    return np.asarray([by_id[int(q)] for q in question_ids], dtype=np.float64)


def build_month_features(
    batch: MonthlyEvalQueries,
    config: ExperimentConfig,
    store: PrecomputedStore,
    b5_fusion: tuple[str, dict[str, float]],
    question_texts: list[str] | None = None,
) -> MonthFeatures:
    """Compute all B7 features for one month from snapshot `S_M`."""
    if config.graph.one_hop_only:
        raise ValueError("B7 does not support the one_hop_only ablation.")
    paths = config.paths
    snap = build_or_load_snapshot(
        batch.month, config, paths.processed_dir, paths.snapshots_dir, store=store
    )
    graph = build_or_load_graph_snapshot(
        batch.month, config, paths.processed_dir, paths.snapshots_dir, store=store, snapshot=snap
    )
    pool = build_shared_candidate_pool(
        snap.user_last_answer_day, snap.snapshot_day, config.candidates.activity_window_days
    )
    pool_uids = store.user_ids[pool]
    pos_of = {int(u): p for p, u in enumerate(pool_uids)}
    n_q, n_p = len(batch.question_ids), len(pool)
    n_bytes = n_q * n_p * len(FEATURE_NAMES) * 4
    if n_bytes > MAX_MONTH_MATRIX_BYTES:
        raise MemoryError(
            f"{batch.month}: feature matrix would need {n_bytes / 1024**3:.1f} GiB "
            f"({n_q} queries x {n_p} candidates)."
        )
    tie_keys = make_tie_break_keys(batch.question_ids, n_p, seed=config.fusion.tie_break_seed)
    pi = build_query_tag_weights(
        batch.query_tag_matrix, snap.expertise.tag_idf, uniform=config.graph.uniform_tag_weights
    )
    snap_ts = month_start_ts(batch.month)

    # 1. Component scores
    e_mat = (
        snap.expertise.e_sum
        if config.quality.expertise_variant == "E_sum"
        else snap.expertise.e_prod
    )
    n_tau = build_decayed_activity_matrix(
        store, snap.snapshot_day, snap_ts, tau_days=config.baselines.b2_tau_days
    )
    recent = build_recent_tag_counts(store, snap.snapshot_day, config.baselines.b0_window_days)
    r_idx, r_scores = retrieve_similar_questions(batch, snap, config, store, question_texts)
    qu_qtau, _, _, _ = build_snapshot_question_user_qtau(store, snap)
    ppr_args = {
        "damping": config.graph.damping,
        "tol": config.graph.ppr_tol,
        "max_iter": config.graph.ppr_max_iter,
    }

    def question_ppr(gamma: float) -> np.ndarray:
        return score_b6_ppr_with_text(pi, r_idx, r_scores, graph, pool, gamma=gamma, **ppr_args)

    tuned_gamma = config.retrieval.seed_gamma
    b6_ppr = question_ppr(tuned_gamma)
    components = {
        "b0_recent_activity": score_b0_recent_tag_activity(pi, recent, pool),
        "b1_reputation": score_b1_reputation_proxy(snap.user_reputation_proxy, n_q, pool),
        "b2_decayed_activity": score_b2_decayed_activity(pi, n_tau, pool),
        "b3_expertise": score_b3_quality_expertise(pi, e_mat, pool),
        "b4w_ppr": score_b4_ppr(pi, graph, pool, **ppr_args),
        "question_ppr": b6_ppr if tuned_gamma > 0 else question_ppr(FALLBACK_SEED_GAMMA),
        "text_sim": score_b6_text_sim(r_idx, r_scores, qu_qtau, pool),
    }

    # 2. Reference systems, from the same components
    b3 = components["b3_expertise"]
    fuse_args = {"rrf_k": config.retrieval.rrf_k, "tie_break_keys": tie_keys}
    b6 = score_b6_fusion(
        b3,
        b6_ppr,
        components["text_sim"],
        method=config.fusion.method,
        weights=config.fusion.weights,
        **fuse_args,
    )
    reference_scores = {
        "B3": b3,
        "B5": score_b5_fusion(
            b3, components["b4w_ppr"], method=b5_fusion[0], weights=b5_fusion[1], **fuse_args
        ),
        "B6": b6,
    }
    b6_std = b6.std(axis=1, keepdims=True)

    # 3. Availability (both functions drop answers on or after the first day of M themselves)
    query_ts = load_query_timestamps(paths.processed_dir / "eval_queries.parquet", batch.question_ids)
    n_users = len(store.user_ids)
    ans_ts = store.cum_votes.answer_ts
    hour_share = compute_hour_of_week_share(
        store.answer_user_idx, ans_ts, query_ts, pool, n_users, snap_ts
    )
    days_since = compute_days_since_last_answer(store.answer_user_idx, ans_ts, n_users, snap_ts)

    # 4. Feature matrix and labels
    columns: dict[str, np.ndarray] = {**components, "hour_of_week_share": hour_share}
    x = np.empty((n_q, n_p, len(FEATURE_NAMES)), dtype=np.float32)
    for f, name in enumerate(FEATURE_NAMES):
        if name == "days_since_last_answer":
            x[:, :, f] = days_since[pool]
        elif name.startswith("z_"):
            x[:, :, f] = normalize_component_scores(columns[name[2:]])
        else:
            x[:, :, f] = columns[name]

    labels = np.zeros((n_q, n_p), dtype=np.int8)
    for i, gt in enumerate(batch.useful_ground_truth):
        for uid, rel in gt.items():
            if uid in pos_of:
                labels[i, pos_of[uid]] = rel

    return MonthFeatures(
        month=batch.month,
        question_ids=batch.question_ids,
        pool_user_ids=pool_uids,
        asker_pos=np.asarray(
            [pos_of.get(int(a), -1) if a is not None else -1 for a in batch.asker_ids],
            dtype=np.int64,
        ),
        ground_truth=batch.useful_ground_truth,
        tie_keys=tie_keys,
        x=x,
        labels=labels,
        reference_scores=reference_scores,
        b6_base=b6 / np.where(b6_std > 0, b6_std, 1.0),
    )


def flatten_training_rows(
    months: list[MonthFeatures],
    feature_names: list[str],
    base: str = "none",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Stack months into `(features, labels, group_sizes, init_scores)` for LambdaRank.

    Keeps every pool user except the asker. Queries without a relevant user in their pool are left
    out: LambdaRank learns only from pairs with different labels, so they carry no signal.
    """
    cols = [FEATURE_NAMES.index(n) for n in feature_names]
    xs, ys, sizes, inits = [], [], [], []
    for m in months:
        keep = np.ones(m.labels.shape, dtype=bool)
        has_asker = np.flatnonzero(m.asker_pos >= 0)
        keep[has_asker, m.asker_pos[has_asker]] = False
        keep &= ((m.labels > 0) & keep).any(axis=1, keepdims=True)
        xs.append(m.x[keep][:, cols])
        ys.append(m.labels[keep])
        inits.append(m.b6_base[keep])
        per_query = keep.sum(axis=1)
        sizes.append(per_query[per_query > 0])
    init = np.concatenate(inits) if base == "b6" else None
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(sizes), init


def train_setting(months: list[MonthFeatures], setting: LTRSetting) -> LTRModel:
    names = setting.feature_names()
    x, y, sizes, init = flatten_training_rows(months, names, setting.base)
    return train_b7_lambdarank(
        x, y, sizes, names, setting.params(), num_iterations=setting.iterations, init_scores=init
    )


def score_month(
    model: LTRModel, month: MonthFeatures, base: str, iterations: int | None = None
) -> np.ndarray:
    """Return B7 scores `(B, P)` for the full pool of one month."""
    cols = [FEATURE_NAMES.index(n) for n in model.feature_names]
    rows = month.x[:, :, cols].reshape(-1, len(cols))
    init = month.b6_base.ravel() if base == "b6" else None
    return predict_b7_scores(model, rows, iterations, init).reshape(month.labels.shape)


def evaluate_scores(
    months: list[MonthFeatures], scores: list[np.ndarray]
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Rank each month's full pool; return per-query metrics and the top-5 user ids."""
    per_month, top5 = [], []
    for m, s in zip(months, scores):
        k = min(10, len(m.pool_user_ids))
        ranked = m.pool_user_ids[rank_candidates_with_tie_break(s, m.asker_pos, m.tie_keys, k)]
        per_month.append(evaluate_ranked_user_ids(ranked, m.ground_truth))
        if k >= 5:
            top5.append(ranked[:, :5])
    metrics = {k: np.concatenate([r[k] for r in per_month]) for k in METRICS}
    return metrics, np.vstack(top5) if top5 else np.empty((0, 5), dtype=np.int64)


def summarize(
    months: list[MonthFeatures], metrics: dict[str, np.ndarray], top5: np.ndarray
) -> dict[str, float]:
    mean_pool = round(float(np.mean([len(m.pool_user_ids) for m in months])))
    share, gini = compute_load_concentration(top5, max(1, mean_pool))
    return {
        **{k: float(v.mean()) for k, v in metrics.items()},
        "top1pct_slot_share": share,
        "gini_top5": gini,
    }


def cross_validate(
    months: list[MonthFeatures], settings: list[LTRSetting], iterations: tuple[int, ...]
) -> dict[LTRSetting, np.ndarray]:
    """Leave-one-month-out per-query NDCG@10 for each setting at each iteration count."""
    out: dict[LTRSetting, np.ndarray] = {}
    for s in settings:
        full = LTRSetting(**{**asdict(s), "iterations": max(iterations)})
        models = [train_setting([o for o in months if o is not m], full) for m in months]
        for n in iterations:
            scores = [score_month(model, m, s.base, n) for model, m in zip(models, months)]
            key = LTRSetting(**{**asdict(s), "iterations": n})
            out[key] = evaluate_scores(months, scores)[0]["ndcg@10"]
    return out


def select_setting(
    cv: dict[LTRSetting, np.ndarray], n_bootstrap: int, alpha: float, seed: int
) -> tuple[LTRSetting, list[dict[str, Any]]]:
    """Pick a setting by the Section 9.4 rule and return it with the full CV table.

    Each configuration uses its best iteration count. Among configurations whose paired bootstrap
    CI against the best one does not exclude 0, the simplest wins.
    """
    best_by_config: dict[tuple[Any, ...], LTRSetting] = {}
    for s, ndcg in cv.items():
        key = s.complexity()[:-1]
        cur = best_by_config.get(key)
        if cur is None or ndcg.mean() > cv[cur].mean():
            best_by_config[key] = s
    best = max(best_by_config.values(), key=lambda s: cv[s].mean())
    table, tied = [], []
    for s in sorted(best_by_config.values(), key=lambda s: -cv[s].mean()):
        delta, lo, hi = paired_bootstrap_ci(cv[s], cv[best], n_bootstrap, alpha, seed)
        if hi >= 0.0:
            tied.append(s)
        table.append(
            {
                **asdict(s),
                "cv_ndcg@10": float(cv[s].mean()),
                "delta_vs_best": delta,
                "ci": [lo, hi],
                "tied_with_best": hi >= 0.0,
            }
        )
    return min(tied, key=LTRSetting.complexity), table


def check_reproduction(
    months: list[MonthFeatures],
    batches: list[MonthlyEvalQueries],
    config: ExperimentConfig,
    store: PrecomputedStore,
    b5_fusion: tuple[str, dict[str, float]],
    question_texts: list[str] | None,
) -> dict[str, float]:
    """Largest per-query metric gap between our B3/B5/B6 and `evaluate_systems_on_batches`."""
    ref = evaluate_systems_on_batches(
        batches,
        config,
        store,
        config.paths.processed_dir,
        config.paths.snapshots_dir,
        systems=REFERENCE_SYSTEMS,
        b5_fusion_override=b5_fusion,
        question_bm25_texts=question_texts,
    )
    gaps = {}
    for s in REFERENCE_SYSTEMS:
        ours, _ = evaluate_scores(months, [m.reference_scores[s] for m in months])
        gaps[s] = max(float(np.abs(ours[k] - ref["per_query"][s][k]).max()) for k in METRICS)
    if max(gaps.values()) > 1e-12:
        raise RuntimeError(f"B3/B5/B6 do not match evaluate_systems_on_batches: {gaps}")
    return gaps


def run_milestone7(
    config: ExperimentConfig,
    b5_fusion: tuple[str, dict[str, float]],
    output_dir: Path,
    cv_only: bool = False,
) -> dict[str, Any]:
    """Select B7 on months 1-4 and, unless `cv_only`, decide adopt/reject on months 5-6."""
    splits, ev = config.splits, config.evaluation
    if not splits.val_tune_end < splits.val_check_start <= splits.val_check_end < splits.test_main_start:
        raise ValueError("Expected months 1-4 < months 5-6 < test split.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    processed = config.paths.processed_dir
    store = PrecomputedStore.load(processed)
    texts = load_question_bm25_texts(processed, store)

    def load_split(start: str, end: str) -> tuple[list[MonthFeatures], dict[str, float]]:
        batches = load_eval_queries_by_month(
            processed / "eval_queries.parquet",
            processed / "labels.parquet",
            store.tag_to_idx,
            start,
            end,
        )
        feats = [build_month_features(b, config, store, b5_fusion, texts) for b in batches]
        return feats, check_reproduction(feats, batches, config, store, b5_fusion, texts)

    # Months 1-4: select everything
    tune, tune_gaps = load_split(splits.val_tune_start, splits.val_tune_end)
    settings = [
        LTRSetting(**dict(zip(GRID, values)), iterations=0)
        for values in itertools.product(*GRID.values())
    ]
    cv = cross_validate(tune, settings, ITERATIONS)
    chosen, table = select_setting(cv, ev.bootstrap_samples, ev.alpha, ev.random_seed)
    no_avail = LTRSetting(**{**asdict(chosen), "availability": False})
    cv_no_avail = cross_validate(tune, [no_avail], (chosen.iterations,))[no_avail]

    refs_tune = {
        s: summarize(tune, *evaluate_scores(tune, [m.reference_scores[s] for m in tune]))
        for s in REFERENCE_SYSTEMS
    }
    model = train_setting(tune, chosen)
    train_fit, _ = evaluate_scores(tune, [score_month(model, m, chosen.base) for m in tune])
    result: dict[str, Any] = {
        "months_1_4": {
            "months": [m.month for m in tune],
            "num_queries": sum(len(m.question_ids) for m in tune),
            "pool_sizes": [len(m.pool_user_ids) for m in tune],
            "reference_systems": refs_tune,
            "cv_table": table,
            "cv_ndcg@10": {"B7": float(cv[chosen].mean()), "B7_no_avail": float(cv_no_avail.mean())},
            "in_sample_ndcg@10": float(train_fit["ndcg@10"].mean()),
        },
        "chosen": {**asdict(chosen), "features": chosen.feature_names()},
        "fixed_params": BASE_PARAMS,
        "grid": {**GRID, "iterations": ITERATIONS},
        "b5_fusion": {"method": b5_fusion[0], "weights": b5_fusion[1]},
        "feature_importance": feature_importance(model),
        "reproduction_max_abs_gap": {"months_1_4": tune_gaps},
    }
    if cv_only:
        return result

    # Months 5-6: one comparison
    model_no_avail = train_setting(tune, no_avail)
    check, check_gaps = load_split(splits.val_check_start, splits.val_check_end)
    result["reproduction_max_abs_gap"]["months_5_6"] = check_gaps
    all_scores = {s: [m.reference_scores[s] for m in check] for s in REFERENCE_SYSTEMS}
    all_scores["B7"] = [score_month(model, m, chosen.base) for m in check]
    all_scores["B7_no_avail"] = [score_month(model_no_avail, m, chosen.base) for m in check]
    evals = {s: evaluate_scores(check, sc) for s, sc in all_scores.items()}

    def compare(a: str, b: str) -> dict[str, Any]:
        r = compare_systems_paired(
            f"{a}_vs_{b}",
            a,
            b,
            evals[a][0]["ndcg@10"],
            evals[b][0]["ndcg@10"],
            n_bootstrap=ev.bootstrap_samples,
            n_trials=ev.randomization_trials,
            alpha=ev.alpha,
            seed=ev.random_seed,
        )
        return {
            "delta": r.delta_mean, "ci": [r.ci_low, r.ci_high], "p_value": r.raw_p_value
        }

    primary = compare("B7", "B6")
    result["months_5_6"] = {
        "months": [m.month for m in check],
        "num_queries": sum(len(m.question_ids) for m in check),
        "pool_sizes": [len(m.pool_user_ids) for m in check],
        "systems": {s: summarize(check, *e) for s, e in evals.items()},
        "per_month_ndcg@10": {
            m.month: {
                s: float(evaluate_scores([m], [sc[i]])[0]["ndcg@10"].mean())
                for s, sc in all_scores.items()
            }
            for i, m in enumerate(check)
        },
        "primary_B7_vs_B6": primary,
        "descriptive": {
            f"{a}_vs_{b}": compare(a, b)
            for a, b in (
                ("B7", "B3"),
                ("B7", "B5"),
                ("B7", "B7_no_avail"),
                ("B7_no_avail", "B6"),
            )
        },
    }
    result["decision"] = "adopt" if primary["ci"][0] > 0.0 else "reject"
    save_ltr_model(model, output_dir / "milestone7_b7_model.txt")
    (output_dir / "milestone7_ltr.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
