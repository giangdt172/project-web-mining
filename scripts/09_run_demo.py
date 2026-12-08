#!/usr/bin/env python3
"""Milestone 8: Launch the FastAPI + minimal UI expert recommendation demo."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from so_expert_rec.config import load_config
from so_expert_rec.demo.api import create_app, default_snapshot_month, infer_site_base_url
from so_expert_rec.demo.service import OnlineRecommender


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to tuned or base ExperimentConfig YAML (e.g. tuned_milestone4_config.yaml).",
    )
    parser.add_argument(
        "--month",
        type=str,
        default=None,
        help="Snapshot month YYYY-MM to serve (default: latest configured test/val month).",
    )
    parser.add_argument(
        "--b5-config",
        type=Path,
        default=None,
        help="Optional Milestone 3 tuned YAML supplying the 2-way B5 fusion weights.",
    )
    parser.add_argument(
        "--site-url",
        type=str,
        default=None,
        help="Stack Exchange base URL for CC BY-SA links (default: inferred from --config).",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    args = parser.parse_args()

    try:
        import uvicorn
    except ImportError as exc:
        raise ImportError(
            "Running the demo server requires uvicorn: run `uv sync --extra dev --extra demo`."
        ) from exc

    t0 = time.perf_counter()
    cfg = load_config(args.config)
    month = args.month or default_snapshot_month(cfg)
    site_url = args.site_url or infer_site_base_url(args.config)
    b5_ref = None
    if args.b5_config is not None:
        b5_cfg = load_config(args.b5_config)
        b5_ref = (b5_cfg.fusion.method, dict(b5_cfg.fusion.weights))

    print(f"Loading OnlineRecommender for snapshot {month} from {args.config}...")
    engine = OnlineRecommender.from_config(
        cfg,
        month=month,
        b5_fusion=b5_ref,
        site_base_url=site_url,
    )
    app = create_app(recommender=engine)
    print(
        f"Ready in {time.perf_counter() - t0:.2f}s | snapshot={month} | "
        f"pool={len(engine.pool_indices)} | variant={cfg.retrieval.variant} | "
        f"http://{args.host}:{args.port}"
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
