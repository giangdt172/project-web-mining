#!/usr/bin/env python3
"""Milestone 7: train B7 (LambdaRank) on validation months 1-4; adopt or reject it on months 5-6."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from so_expert_rec.config import load_config
from so_expert_rec.evaluation.analysis import resolve_b5_fusion_reference
from so_expert_rec.evaluation.ltr_eval import run_milestone7


def _print_summary(res: dict[str, Any]) -> None:
    tune = res["months_1_4"]
    print(f"\n[Months 1-4] {tune['num_queries']} queries, pools {tune['pool_sizes']}")
    refs = {s: v["ndcg@10"] for s, v in tune["reference_systems"].items()}
    print("  References NDCG@10: " + "  ".join(f"{s} {v:.4f}" for s, v in refs.items()))
    print("  Leave-one-month-out CV ('=' tied with the best):")
    for r in tune["cv_table"]:
        print(
            f"   {'=' if r['tied_with_best'] else ' '} {r['cv_ndcg@10']:.4f}  base={r['base']:<4s} "
            f"features={r['feature_set']:<5s} leaves={r['num_leaves']:<2d} "
            f"min_leaf={r['min_data_in_leaf']:<3d} trees={r['iterations']}"
        )
    c = res["chosen"]
    print(
        f"  Chosen: base={c['base']} features={c['feature_set']} leaves={c['num_leaves']} "
        f"min_leaf={c['min_data_in_leaf']} trees={c['iterations']}"
    )
    print(
        f"  NDCG@10: CV {tune['cv_ndcg@10']['B7']:.4f}, "
        f"CV without availability {tune['cv_ndcg@10']['B7_no_avail']:.4f}, "
        f"in-sample {tune['in_sample_ndcg@10']:.4f}"
    )
    print("  Feature importance (gain share): " + ", ".join(
        f"{n} {v['gain_share']:.1%}" for n, v in list(res["feature_importance"].items())[:8]
    ))
    print(f"  Reproduction gaps vs evaluate_systems_on_batches: {res['reproduction_max_abs_gap']}")

    if "months_5_6" not in res:
        return
    check = res["months_5_6"]
    print(f"\n[Months 5-6] {check['num_queries']} queries")
    print(f"  {'System':<12s} {'NDCG@10':>8s} {'R@5':>7s} {'R@10':>7s} {'MRR@10':>7s} {'Top1%':>6s} {'Gini':>6s}")
    for s, m in check["systems"].items():
        print(
            f"  {s:<12s} {m['ndcg@10']:8.4f} {m['recall@5']:7.4f} {m['recall@10']:7.4f} "
            f"{m['mrr@10']:7.4f} {m['top1pct_slot_share']:6.3f} {m['gini_top5']:6.3f}"
        )
    rows = {"B7_vs_B6 (decision)": check["primary_B7_vs_B6"], **check["descriptive"]}
    for name, r in rows.items():
        print(
            f"  {name:<22s} delta={r['delta']:+.4f}  CI [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}]  "
            f"p={r['p_value']:.4f}"
        )
    print(f"\nDecision: {res['decision'].upper()} B7")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Tuned Milestone 4 or 6 config.")
    parser.add_argument(
        "--b5-config",
        type=Path,
        default=None,
        help="Tuned Milestone 3 config with the B5 weights "
        "(default: tuned_milestone3_config.yaml next to --config).",
    )
    parser.add_argument(
        "--cv-only", action="store_true", help="Stop before months 5-6 and write nothing."
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=256,
        help="Query chunk size for bounded-memory B7 feature construction and scoring.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional parent directory for temporary memmap feature caches (default: <reports_dir>/tables).",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = load_config(args.config)
    b5_path = args.b5_config or args.config.with_name("tuned_milestone3_config.yaml")
    if args.b5_config is None and not b5_path.exists():
        print(f"WARNING: {b5_path} not found; taking the B5 weights from {args.config}.")
        b5_path = None
    b5 = resolve_b5_fusion_reference(cfg, load_config(b5_path) if b5_path else None)
    out = cfg.paths.reports_dir / "tables"
    print(f"Config: {args.config} | B5 fusion: {b5[0]} {b5[1]}")
    _print_summary(
        run_milestone7(
            cfg,
            b5,
            out,
            cv_only=args.cv_only,
            query_chunk_size=args.chunk_size,
            cache_dir=args.cache_dir,
        )
    )
    if not args.cv_only:
        print(f"Wrote {out / 'milestone7_ltr.json'}")
    print(f"Done in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
