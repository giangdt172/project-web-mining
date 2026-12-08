#!/usr/bin/env python3
"""Milestone 5: Run ablations, segment breakdowns, responded-vs-useful, load concentration, and latency."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

from so_expert_rec.config import ExperimentConfig, load_config
from so_expert_rec.evaluation.analysis import (
    build_query_segment_metadata,
    evaluate_segments,
    resolve_b5_fusion_reference,
    run_ablation_suite,
    run_responded_vs_useful_analysis,
)
from so_expert_rec.evaluation.tuning import (
    benchmark_online_b6_latency,
    evaluate_systems_on_batches,
    load_eval_queries_by_month,
)
from so_expert_rec.features.snapshot import PrecomputedStore, load_question_bm25_texts
from so_expert_rec.models.ltr import load_b7_artifact


def _split_bounds(cfg: ExperimentConfig, split: str) -> tuple[str, str]:
    if split == "val_all":
        return cfg.splits.val_tune_start, cfg.splits.val_check_end
    if split == "val_check":
        return cfg.splits.val_check_start, cfg.splits.val_check_end
    if split == "test_shift":
        if not cfg.splits.has_shift_test():
            raise ValueError("test_shift split is not configured (test_shift_start/end is null).")
        assert cfg.splits.test_shift_start is not None and cfg.splits.test_shift_end is not None
        return cfg.splits.test_shift_start, cfg.splits.test_shift_end
    return cfg.splits.test_main_start, cfg.splits.test_main_end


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
        "--ablations",
        type=Path,
        default=Path("configs/ablations.yaml"),
        help="Path to ablations YAML spec.",
    )
    parser.add_argument(
        "--split",
        choices=["val_all", "val_check", "test_main", "test_shift"],
        default="test_main",
        help="Split to run ablations and analyses on (default: test_main).",
    )
    parser.add_argument(
        "--only-ablations",
        type=str,
        default=None,
        help="Optional comma-separated subset of ablation names from configs/ablations.yaml.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for JSON/CSV/MD tables (default: <reports_dir>/tables/analyses_<split>).",
    )
    parser.add_argument("--skip-ablations", action="store_true")
    parser.add_argument("--skip-segments", action="store_true")
    parser.add_argument("--skip-responded", action="store_true")
    parser.add_argument("--skip-latency", action="store_true")
    parser.add_argument(
        "--b7-model",
        type=Path,
        default=None,
        help="Optional Milestone 7 LightGBM model file to include B7 in segment breakdowns.",
    )
    parser.add_argument(
        "--b7-meta",
        type=Path,
        default=None,
        help="Optional Milestone 7 metadata JSON (default: sibling milestone7_ltr.json).",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = load_config(args.config)
    b5_cfg = load_config(args.b5_config) if args.b5_config is not None else None
    b5_ref = resolve_b5_fusion_reference(cfg, b5_config=b5_cfg)
    b7_art = load_b7_artifact(args.b7_model, args.b7_meta) if args.b7_model is not None else None
    start_date, end_date = _split_bounds(cfg, args.split)
    out_dir = args.output_dir or (cfg.paths.reports_dir / "tables" / f"analyses_{args.split}")
    out_dir.mkdir(parents=True, exist_ok=True)

    store = PrecomputedStore.load(cfg.paths.processed_dir)
    processed_dir = cfg.paths.processed_dir

    # 1. Ablation suite
    if not args.skip_ablations:
        abl_subset = (
            [s.strip() for s in args.only_ablations.split(",") if s.strip()]
            if args.only_ablations
            else None
        )
        print(f"[1/4] Running ablation suite on {args.split} ({start_date} .. {end_date})...")
        abl_report = run_ablation_suite(
            tuned_config=cfg,
            ablations_path=args.ablations,
            snapshots_dir=cfg.paths.snapshots_dir,
            output_dir=out_dir,
            store=store,
            b5_fusion_override=b5_ref,
            start_date=start_date,
            end_date=end_date,
            split_name=args.split,
            ablation_names=abl_subset,
        )
        print(
            f"\n{'Ablation':<24s} {'B5 NDCG':>8s} {'ΔB5':>8s} {'B6 NDCG':>8s} {'ΔB6':>8s} {'B6 Top1%':>9s}"
        )
        fb5 = abl_report["full_reference"]["systems"]["B5"]["ndcg_at_10"]
        fb6 = abl_report["full_reference"]["systems"]["B6"]["ndcg_at_10"]
        fb6_top1 = abl_report["full_reference"]["systems"]["B6"]["top1pct_slot_share"]
        print(f"{'full (reference)':<24s} {fb5:8.4f} {'+0.0000':>8s} {fb6:8.4f} {'+0.0000':>8s} {fb6_top1:9.3f}")
        for abl_name, abl_data in abl_report["ablations"].items():
            b5_m = abl_data["systems"]["B5"]["ndcg_at_10"]
            b5_d = abl_data["delta_vs_full_ndcg10"]["B5"]["delta_mean"]
            b6_m = abl_data["systems"]["B6"]["ndcg_at_10"]
            b6_d = abl_data["delta_vs_full_ndcg10"]["B6"]["delta_mean"]
            b6_t = abl_data["systems"]["B6"]["top1pct_slot_share"]
            print(f"{abl_name:<24s} {b5_m:8.4f} {b5_d:+8.4f} {b6_m:8.4f} {b6_d:+8.4f} {b6_t:9.3f}")

    # 2. Segment breakdowns (head/tail tags, answerer history, 1 vs >=2 labeled answerers)
    if not args.skip_segments:
        print(f"\n[2/4] Computing segment breakdowns on {args.split}...")
        batches = load_eval_queries_by_month(
            processed_dir / "eval_queries.parquet",
            processed_dir / "labels.parquet",
            store.tag_to_idx,
            start_date,
            end_date,
            require_useful=True,
        )
        strict_cfg = replace(
            cfg,
            baselines=replace(
                cfg.baselines,
                b2_tau_days=cfg.quality.tau_days,
                b4_damping=cfg.graph.damping,
            ),
        )
        seg_systems: tuple[str, ...] = ("B0", "B2", "B3", "B4", "B4w", "B5", "B6")
        if b7_art is not None:
            seg_systems = (*seg_systems, "B7")
            if b7_art.b2_tau_days is None:
                b7_art = replace(b7_art, b2_tau_days=cfg.baselines.b2_tau_days)
        q_bm25 = load_question_bm25_texts(processed_dir, store)
        ev = evaluate_systems_on_batches(
            batches,
            strict_cfg,
            store,
            processed_dir,
            cfg.paths.snapshots_dir,
            systems=seg_systems,
            use_snapshot_cache=True,
            b5_fusion_override=b5_ref,
            question_bm25_texts=q_bm25,
            b7_artifact=b7_art,
        )
        meta = build_query_segment_metadata(batches, store, label_mode="useful")
        seg_report = evaluate_segments(ev["per_query"], meta)
        (out_dir / f"segments_{args.split}.json").write_text(
            json.dumps(seg_report, indent=2), encoding="utf-8"
        )
        for dim_name, buckets in seg_report["segments"].items():
            print(f"\n  Segment: {dim_name}")
            print(f"    {'Bucket':<18s} {'N':>5s} {'Share':>7s} {'B2':>8s} {'B3':>8s} {'B5':>8s} {'B6':>8s}")
            for bname, bdata in buckets.items():
                sm = bdata["systems"]
                print(
                    f"    {bname:<18s} {bdata['num_queries']:5d} {bdata['share_of_queries']:6.1%} "
                    f"{sm['B2']['ndcg@10']:8.4f} {sm['B3']['ndcg@10']:8.4f} "
                    f"{sm['B5']['ndcg@10']:8.4f} {sm['B6']['ndcg@10']:8.4f}"
                )

    # 3. Responded vs useful H1 contrast
    if not args.skip_responded:
        print(f"\n[3/4] Running responded-vs-useful contrast (H1) on {args.split}...")
        rvu = run_responded_vs_useful_analysis(
            config=cfg,
            snapshots_dir=cfg.paths.snapshots_dir,
            output_dir=out_dir,
            start_date=start_date,
            end_date=end_date,
            split_name=args.split,
            store=store,
        )
        for mode in ("useful", "responded"):
            sec = rvu[mode]
            comp = sec["comparisons"].get("B3_vs_B2", {})
            print(
                f"  {mode:<10s} (N={sec['pool']['num_queries']:>4d}): "
                f"B0={sec['systems']['B0']['ndcg_at_10']:.4f}, "
                f"B2={sec['systems']['B2']['ndcg_at_10']:.4f}, "
                f"B3={sec['systems']['B3']['ndcg_at_10']:.4f} | "
                f"B3-B2={comp.get('delta_mean', 0.0):+.4f} "
                f"[{comp.get('ci_low', 0.0):+.4f}, {comp.get('ci_high', 0.0):+.4f}] "
                f"p={comp.get('raw_p_value', 1.0):.4g}"
            )

    # 4. Online latency benchmark
    if not args.skip_latency:
        print(f"\n[4/4] Benchmarking online B6 latency on last month of {args.split}...")
        batches = load_eval_queries_by_month(
            processed_dir / "eval_queries.parquet",
            processed_dir / "labels.parquet",
            store.tag_to_idx,
            start_date,
            end_date,
            require_useful=True,
        )
        if batches:
            lat = benchmark_online_b6_latency(
                batch=batches[-1],
                config=cfg,
                store=store,
                processed_dir=processed_dir,
                snapshots_dir=cfg.paths.snapshots_dir,
            )
            (out_dir / f"latency_{args.split}.json").write_text(
                json.dumps(lat, indent=2), encoding="utf-8"
            )
            lt = lat["online_b6_total_ms"]
            print(
                f"  Month {lat['month']} (N={lat['num_queries']}): "
                f"online B6 total p50={lt['p50_ms']:.3f} ms, p95={lt['p95_ms']:.3f} ms/query"
            )

    print(f"\nMilestone 5 analyses completed in {time.perf_counter() - t0:.2f}s -> {out_dir}")


if __name__ == "__main__":
    main()
