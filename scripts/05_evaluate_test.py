#!/usr/bin/env python3
"""Milestone 5: Single-touch frozen test evaluation (main pre-Nov-2022 + shift test) and H1–H4 significance tests."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from so_expert_rec.config import load_config
from so_expert_rec.evaluation.analysis import (
    resolve_b5_fusion_reference,
    run_frozen_test_evaluation,
)
from so_expert_rec.features.snapshot import PrecomputedStore
from so_expert_rec.models.ltr import load_b7_artifact


def _print_split_report(sec: dict[str, Any], title: str) -> None:
    pool = sec["pool"]
    ld = sec["label_distribution"]
    print(
        f"\n=== {title} ({sec['start_date']} .. {sec['end_date']}) ===\n"
        f"Queries: {pool['num_queries']} | Mean pool: {pool['mean_pool_size']:.1f} | "
        f"Candidate recall: {pool['candidate_recall']:.2%} | Cold-start share: {pool['cold_start_share']:.2%}\n"
        f"Labeled answerers/query: mean={ld['mean_labeled_answerers']:.2f}, "
        f"1-ans={ld['share_single_answerer']:.1%}, >=2-ans={ld['share_multi_answerer']:.1%}, "
        f"hist={ld['histogram']}"
    )
    print(
        f"{'Sys':<12s} {'NDCG@10':>8s} {'Rec@5':>8s} {'Rec@10':>8s} "
        f"{'MRR@10':>8s} {'Top1%':>8s} {'Gini':>8s} {'Batch_p50':>10s}"
    )
    for sys_name, m in sec["systems"].items():
        lat_p50 = m.get("batch_latency_ms", {}).get("p50_ms", 0.0)
        print(
            f"{sys_name:<12s} {m['ndcg_at_10']:8.4f} {m['recall_at_5']:8.4f} "
            f"{m['recall_at_10']:8.4f} {m['mrr_at_10']:8.4f} "
            f"{m['top1pct_slot_share']:8.3f} {m['gini_top5']:8.3f} {lat_p50:8.1f}ms"
        )

    print("Hypotheses (paired bootstrap 95% CI, paired randomization, Holm-Bonferroni across H1–H4):")
    for hid in ("H1", "H2", "H3", "H4"):
        h = sec["hypotheses_holm"].get(hid)
        if h is None:
            continue
        print(
            f"  {hid} ({h['system_a']} vs {h['system_b']}): "
            f"delta={h['delta_mean']:+.4f} [{h['ci_low']:+.4f}, {h['ci_high']:+.4f}], "
            f"raw_p={h['raw_p_value']:.4g}, holm_p={h['holm_p_value']:.4g} "
            f"({'SIGNIFICANT' if h['significant'] else 'not significant'})"
        )
    for dname, d in sec.get("diagnostics", {}).items():
        print(
            f"  Diagnostic ({dname}): delta={d['delta_mean']:+.4f} "
            f"[{d['ci_low']:+.4f}, {d['ci_high']:+.4f}], p={d['raw_p_value']:.4g}"
        )

    per_month = sec.get("per_month", [])
    if per_month:
        has_b7 = any("B7" in rec["systems"] for rec in per_month)
        if has_b7:
            print("\nPer-month trend (volume, pool, candidate recall, B3/B5/B6/B7 NDCG@10):")
            print(f"  {'Month':<8s} {'Q':>5s} {'Pool':>6s} {'CandRec':>8s} {'B3':>8s} {'B5':>8s} {'B6':>8s} {'B7':>8s}")
        else:
            print("\nPer-month trend (volume, pool, candidate recall, B3/B5/B6 NDCG@10):")
            print(f"  {'Month':<8s} {'Q':>5s} {'Pool':>6s} {'CandRec':>8s} {'B3':>8s} {'B5':>8s} {'B6':>8s}")
        for rec in per_month:
            sm = rec["systems"]
            b3 = sm.get("B3", {}).get("ndcg_at_10", 0.0)
            b5 = sm.get("B5", {}).get("ndcg_at_10", 0.0)
            b6 = sm.get("B6", {}).get("ndcg_at_10", 0.0)
            if has_b7:
                b7 = sm.get("B7", {}).get("ndcg_at_10", 0.0)
                print(
                    f"  {rec['month']:<8s} {rec['num_queries']:5d} {rec['pool_size']:6d} "
                    f"{rec['candidate_recall']:7.2%} {b3:8.4f} {b5:8.4f} {b6:8.4f} {b7:8.4f}"
                )
            else:
                print(
                    f"  {rec['month']:<8s} {rec['num_queries']:5d} {rec['pool_size']:6d} "
                    f"{rec['candidate_recall']:7.2%} {b3:8.4f} {b5:8.4f} {b6:8.4f}"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to frozen tuned config YAML (e.g. tuned_milestone4_config.yaml).",
    )
    parser.add_argument(
        "--b5-config",
        type=Path,
        default=None,
        help="Optional Milestone 3 tuned YAML supplying the frozen 2-way B5 fusion weights.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for JSON/CSV tables (default: <reports_dir>/tables/test).",
    )
    parser.add_argument(
        "--skip-shift",
        action="store_true",
        help="Skip the post-Nov-2022 distribution-shift test split.",
    )
    parser.add_argument(
        "--skip-latency",
        action="store_true",
        help="Skip the online B6 per-query latency benchmark.",
    )
    parser.add_argument(
        "--b7-model",
        type=Path,
        default=None,
        help="Optional Milestone 7 LightGBM model file (e.g. milestone7_b7_model.txt) to also evaluate B7.",
    )
    parser.add_argument(
        "--b7-meta",
        type=Path,
        default=None,
        help="Optional Milestone 7 metadata JSON (default: sibling milestone7_ltr.json next to --b7-model).",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    frozen_cfg = load_config(args.config)
    b5_cfg = load_config(args.b5_config) if args.b5_config is not None else None
    b5_ref = resolve_b5_fusion_reference(frozen_cfg, b5_config=b5_cfg)
    b7_art = load_b7_artifact(args.b7_model, args.b7_meta) if args.b7_model is not None else None
    out_dir = args.output_dir or (frozen_cfg.paths.reports_dir / "tables" / "test")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading PrecomputedStore from {frozen_cfg.paths.processed_dir}...")
    store = PrecomputedStore.load(frozen_cfg.paths.processed_dir)
    print(f"Frozen B5 fusion reference: {b5_ref[0]} {b5_ref[1]}")
    print(f"Frozen B6 fusion config:    {frozen_cfg.fusion.method} {frozen_cfg.fusion.weights}")
    if b7_art is not None:
        print(f"Frozen B7 LTR artifact:     {args.b7_model} (base={b7_art.base}, iters={b7_art.iterations})")

    report = run_frozen_test_evaluation(
        frozen_config=frozen_cfg,
        snapshots_dir=frozen_cfg.paths.snapshots_dir,
        output_dir=out_dir,
        store=store,
        b5_fusion_override=b5_ref,
        run_shift=not args.skip_shift,
        run_latency_benchmark=not args.skip_latency,
        b7_artifact=b7_art,
    )

    _print_split_report(report["test_main"], "MAIN TEST (Pre-Nov-2022, Frozen Single-Touch)")
    if report["test_shift"] is not None:
        _print_split_report(report["test_shift"], "DISTRIBUTION-SHIFT TEST (Post-Nov-2022, Frozen)")

    lat = report.get("online_b6_latency_benchmark") or {}
    if lat:
        lb = lat["online_retrieval_ms"]
        lp = lat["online_ppr_with_qseeds_ms"]
        lt = lat["online_b6_total_ms"]
        print(
            f"\n=== Online B6 Demo Latency ({lat['month']}, N={lat['num_queries']}) ===\n"
            f"  Text retrieval:    p50={lb['p50_ms']:.3f} ms, p95={lb['p95_ms']:.3f} ms/query\n"
            f"  Online PPR+qseeds: p50={lp['p50_ms']:.3f} ms, p95={lp['p95_ms']:.3f} ms/query\n"
            f"  Total online B6:   p50={lt['p50_ms']:.3f} ms, p95={lt['p95_ms']:.3f} ms/query\n"
            f"  Max |online - batched| PPR diff: {lat['max_abs_diff_online_vs_batched_ppr']:.2e}"
        )

    print(f"\nFrozen test evaluation completed in {time.perf_counter() - t0:.2f}s -> {out_dir}")


if __name__ == "__main__":
    main()
