#!/usr/bin/env python3
"""Generate static publication figures for Graph-Centric Expert Recommendation."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from so_expert_rec.config import load_config
from so_expert_rec.features.quality import compute_snapshot_answer_scores
from so_expert_rec.features.snapshot import (
    PrecomputedStore,
    build_or_load_bm25_snapshot,
    build_or_load_graph_snapshot,
    build_or_load_snapshot,
)
from so_expert_rec.graph.walks import decompose_ppr_paths
from so_expert_rec.retrieval.bm25 import retrieve_bm25_batch

# Strict 2-accent + neutral SIGIR/Tufte palette
INK = "#1F2937"
MUTED = "#6B7280"
MID_GRAY = "#4B5563"
SOFT_GRAY = "#9CA3AF"
LIGHT_GRAY = "#CBD5E1"
GRID = "#E5E7EB"
NAVY = "#1B4965"
RUST = "#B84A27"


def _apply_theme() -> None:
    """Apply clean, restrained publication typography defaults."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.8,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.8,
            "axes.facecolor": "#FFFFFF",
            "figure.facecolor": "#FFFFFF",
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "text.color": INK,
        }
    )


def _style_axis(ax: plt.Axes, grid_axis: str = "y") -> None:
    """Hide top/right spines and enable subtle hairlines."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linestyle="-", linewidth=0.6, alpha=0.85, zorder=0)
    ax.set_axisbelow(True)


def _load_summary_csv(path: Path) -> dict[str, dict[str, float]]:
    """Read `test_main_summary.csv` keyed by CSV system identifier."""
    rows: dict[str, dict[str, float]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            sys_name = row["system"]
            rows[sys_name] = {k: float(v) for k, v in row.items() if k != "system"}
    return rows


def plot_fig2_main_multi_cutoff(summary: dict[str, dict[str, float]], out_path: Path) -> None:
    """Zoomed ×100 grouped bar comparison on the 3 topic-aware methods (no axis break)."""
    methods = [
        ("B2", "Recency-Weighted Tag Activity", "#9CA3AF", "#4B5563"),
        ("B3", "Bayesian User–Tag Quality", "#52606D", "#1F2937"),
        ("M4", "Proposed Method (Graph-Centric H-PPR)", NAVY, "#0F172A"),
    ]
    panels = [
        {
            "title": "A. NDCG (×100)",
            "metrics": [("ndcg_at_10", "@10"), ("ndcg_at_30", "@30"), ("ndcg_at_50", "@50")],
            "ylim": (19.0, 29.2),
            "yticks": [20, 22, 24, 26, 28],
            "step": 0.22,
        },
        {
            "title": "B. MRR (×100)",
            "metrics": [("mrr_at_10", "@10"), ("mrr_at_50", "@50")],
            "ylim": (17.0, 25.0),
            "yticks": [18, 20, 22, 24],
            "step": 0.18,
        },
        {
            "title": "C. Recall (×100)",
            "metrics": [("recall_at_5", "@5"), ("recall_at_10", "@10"), ("recall_at_50", "@50")],
            "ylim": (20.0, 50.0),
            "yticks": [20, 25, 30, 35, 40, 45, 50],
            "step": 0.55,
        },
    ]

    fig = plt.figure(figsize=(14.6, 5.0))
    gs = fig.add_gridspec(
        1,
        3,
        width_ratios=[1.18, 0.88, 1.18],
        wspace=0.20,
        top=0.78,
        bottom=0.16,
    )

    bar_w = 0.24
    offsets = [-0.255, 0.0, 0.255]
    legend_handles = []
    axes_list = []

    for col_idx, spec in enumerate(panels):
        ax = fig.add_subplot(gs[0, col_idx])
        axes_list.append(ax)
        _style_axis(ax, "y")

        x = np.arange(len(spec["metrics"]))
        for (code, label, face, edge), off in zip(methods, offsets):
            vals = [summary[code][k] * 100.0 for k, _ in spec["metrics"]]
            bars = ax.bar(
                x + off,
                vals,
                width=bar_w,
                color=face,
                edgecolor=edge,
                linewidth=0.85 if code == "M4" else 0.55,
                zorder=3,
            )
            if col_idx == 0:
                legend_handles.append((bars, label))

            for xi, v in zip(x, vals):
                is_win = (code == "M4" and not (col_idx == 2 and xi == 2)) or (
                    code == "B3" and col_idx == 2 and xi == 2
                )
                ax.text(
                    xi + off,
                    v + spec["step"],
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.9 if is_win else 7.5,
                    fontweight="bold" if is_win else "normal",
                    color=NAVY if (code == "M4" and is_win) else (INK if is_win else MID_GRAY),
                    zorder=6,
                )

        ax.set_ylim(*spec["ylim"])
        ax.set_yticks(spec["yticks"])
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in spec["metrics"]], fontsize=9.8, fontweight="bold")
        ax.set_xlim(-0.52, len(spec["metrics"]) - 0.48)
        ax.set_title(spec["title"], loc="left", pad=10)
        if col_idx == 0:
            ax.set_ylabel("Score (×100, zoomed scale)")

    axes_list[2].text(
        -0.42,
        48.2,
        "Proposed leads @5 & @10;\ntag smoothing widens @50 tail",
        ha="left",
        va="top",
        fontsize=8.2,
        style="italic",
        color=MUTED,
    )

    l1 = summary["L1"]
    footnote = (
        "Note: Y-axes are zoomed to highlight topic-aware methods. Query-independent Global PageRank lies below this range "
        f"(NDCG@10/30/50 = {l1['ndcg_at_10']*100:.2f} / {l1['ndcg_at_30']*100:.2f} / {l1['ndcg_at_50']*100:.2f}; "
        f"MRR@10/50 = {l1['mrr_at_10']*100:.2f} / {l1['mrr_at_50']*100:.2f}; "
        f"Recall@5/10/50 = {l1['recall_at_5']*100:.2f} / {l1['recall_at_10']*100:.2f} / {l1['recall_at_50']*100:.2f})."
    )
    fig.text(0.5, 0.035, footnote, ha="center", va="bottom", fontsize=8.0, style="italic", color=MUTED)

    fig.legend(
        [h for h, _ in legend_handles],
        [lbl for _, lbl in legend_handles],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.895),
        ncol=3,
        frameon=False,
        fontsize=9.2,
        columnspacing=2.0,
        handletextpad=0.55,
    )
    fig.suptitle(
        "Main Test Performance Across Cutoffs (2022-01–2022-08, N = 9,687 Queries, ×100 Scale)",
        fontsize=12.4,
        fontweight="bold",
        y=0.965,
    )
    fig.savefig(out_path, dpi=240, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def plot_fig5_real_case_study(
    explain_path: Path,
    processed_dir: Path,
    snapshots_dir: Path,
    config_path: Path,
    out_path: Path,
) -> None:
    """Analytical 2-panel case study (Top-5 candidate attribution + Rank #1 evidence trace)."""
    explain = json.loads(explain_path.read_text(encoding="utf-8"))
    worked = explain["worked_path_explainability"]
    pool_size = int(explain["pool_size"])
    qid = int(worked["query_question_id"])
    top1_uid = int(worked["top1_recommended_user_id"])
    decomp = worked["decomposition"]
    tag_items = worked["top_contributing_tags"]
    ret_items = sorted(worked["top_contributing_retrieved_questions"], key=lambda d: int(d["question_id"]), reverse=True)

    cfg = load_config(config_path)
    cfg_eval = replace(
        cfg,
        graph=replace(cfg.graph, kappa_multiplier=1.0, damping=0.5, tag_seed_idf_alpha=0.0, eta=0.0),
        retrieval=replace(cfg.retrieval, top_k=50, seed_gamma=0.1, question_seed_tau_days=None),
    )
    store = PrecomputedStore.load(processed_dir)
    snap = build_or_load_snapshot("2022-01", cfg_eval, processed_dir, snapshots_dir, store=store, use_cache=True)
    graph = build_or_load_graph_snapshot("2022-01", cfg_eval, processed_dir, snapshots_dir, store=store, snapshot=snap, use_cache=True)
    bm25 = build_or_load_bm25_snapshot("2022-01", processed_dir, snapshots_dir, store=store, snapshot=snap, use_cache=True)

    con = duckdb.connect()
    try:
        q_row = con.execute(
            "SELECT asker_id, strftime(creation_date, '%Y-%m-%d'), initial_title, initial_tags, bm25_text FROM read_parquet(?) WHERE question_id = ?",
            [str(processed_dir / "eval_queries.parquet"), qid],
        ).fetchone()
    finally:
        con.close()

    asker_id, q_date, q_title, initial_tags, bm25_text = q_row
    pool_mask = (snap.user_last_answer_day >= (snap.snapshot_day - cfg_eval.candidates.activity_window_days)) & (snap.user_last_answer_day >= 0)
    if asker_id in store.user_to_idx:
        pool_mask[store.user_to_idx[asker_id]] = False
    pool_idx = np.where(pool_mask)[0]
    t_indices = [store.tag_to_idx[t] for t in initial_tags if t in store.tag_to_idx]

    answered_mask = np.asarray(graph.p_question_to_user.getnnz(axis=1) > 0, dtype=bool)
    doc_ids, scores = retrieve_bm25_batch(bm25, [bm25_text], top_k=150)
    q_weights: dict[int, float] = {}
    for qi, sc in zip(doc_ids[0], scores[0]):
        if qi >= 0 and sc > 0 and answered_mask[int(qi)]:
            q_weights[int(qi)] = float(sc)
            if len(q_weights) >= 50:
                break
    t_weights = {int(ti): 1.0 for ti in t_indices}

    dec_tag = decompose_ppr_paths(graph, t_weights, None, gamma=0.0, damping=0.5)
    order_tag = pool_idx[np.argsort(-dec_tag["total"][pool_idx])]
    dec = decompose_ppr_paths(graph, t_weights, q_weights, gamma=0.1, damping=0.5)
    order_m4 = pool_idx[np.argsort(-dec["total"][pool_idx])]

    top5_rows = []
    for r_i, u_i in enumerate(order_m4[:5], 1):
        uid = int(store.user_ids[u_i])
        tag_rk = int(np.where(order_tag == u_i)[0][0]) + 1
        top5_rows.append(
            {
                "rank": r_i,
                "uid": uid,
                "tag_rank": tag_rk,
                "is_gt": uid == top1_uid,
                "tot": float(dec["total"][u_i]),
                "tag2": float(dec["tag_hop2"][u_i]),
                "ret1": float(dec["ret_hop1"][u_i]),
                "h3": float(dec["higher_hop3plus"][u_i]),
            }
        )

    ans_idx, score_m, accepted_m = compute_snapshot_answer_scores(
        cumulative_votes=store.cum_votes,
        snapshot_day=snap.snapshot_day,
        vote_horizon_days=cfg_eval.labels.vote_horizon_days,
        cap_vote_horizon=True,
    )
    ans_days = store.cum_votes.answer_days[ans_idx]
    age_days = snap.snapshot_day - ans_days
    parent_ids = store.cum_votes.parent_ids[ans_idx]
    u_mask = store.cum_votes.owner_user_ids[ans_idx] == top1_uid
    u_total_recent = int((u_mask & (age_days <= 180)).sum())
    u_acc_recent = int((u_mask & (age_days <= 180) & (accepted_m == 1)).sum())

    ans_info: dict[int, tuple[int, int]] = {}
    for item in ret_items:
        rqid = int(item["question_id"])
        i = int(np.where(u_mask & (parent_ids == rqid))[0][0])
        ans_info[rqid] = (int(age_days[i]), int(score_m[i]))

    short_titles = {
        70419275: "Linear algebra: ragged tensor",
        70373342: "TF map_fn output signature",
        69839212: "Pandas & TF sheet iteration",
        69613596: "Slicing with tf.newaxis",
    }

    fig = plt.figure(figsize=(14.0, 5.9))
    fig.subplots_adjust(top=0.77)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.10, 1.0], wspace=0.20, top=0.77, bottom=0.11)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # Panel A: Top-5 Candidates Stacked Attribution Bars
    _style_axis(ax1, "x")
    y_pos = np.arange(len(top5_rows))[::-1]
    tag_vals = np.array([r["tag2"] for r in top5_rows]) * 1000.0
    ret_vals = np.array([r["ret1"] for r in top5_rows]) * 1000.0
    h3_vals = np.array([r["h3"] for r in top5_rows]) * 1000.0
    tot_vals = np.array([r["tot"] for r in top5_rows]) * 1000.0

    ax1.barh(y_pos, tag_vals, height=0.50, color=NAVY, label="Direct Tag (Hop 2)", zorder=3)
    ax1.barh(y_pos, ret_vals, left=tag_vals, height=0.50, color=RUST, label="BM25 Questions (Hop 1)", zorder=3)
    ax1.barh(y_pos, h3_vals, left=tag_vals + ret_vals, height=0.50, color=LIGHT_GRAY, label="Multi-Hop (k ≥ 3)", zorder=3)

    y_labels = []
    for r in top5_rows:
        if r["is_gt"]:
            y_labels.append(f"#1  User #{r['uid']} (Accepted ★)")
        elif r["tag_rank"] != r["rank"]:
            y_labels.append(f"#{r['rank']}  User #{r['uid']} (tag #{r['tag_rank']})")
        else:
            y_labels.append(f"#{r['rank']}  User #{r['uid']}")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(y_labels, fontsize=9.1)
    ax1.get_yticklabels()[0].set_fontweight("bold")
    ax1.get_yticklabels()[0].set_color(NAVY)

    for yi, r, tot_ms in zip(y_pos, top5_rows, tot_vals):
        ax1.text(
            tot_ms + 0.12,
            yi,
            f"{r['tot']:.5f}",
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold" if r["is_gt"] else "normal",
            color=NAVY if r["is_gt"] else INK,
        )

    tag_ratio = dec_tag["total"][order_m4[0]] / dec_tag["total"][order_m4[1]]
    m4_ratio = top5_rows[0]["tot"] / top5_rows[1]["tot"]
    ax1.annotate(
        f"BM25 widens #1 margin: {tag_ratio:.2f}× → {m4_ratio:.2f}×",
        xy=(4.85, 4.26),
        xytext=(3.15, 4.68),
        fontsize=8.1,
        color=INK,
        va="center",
        arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 0.8},
    )
    ax1.annotate(
        "93.1% from BM25\n(lifted from tag rank #58)",
        xy=(top5_rows[2]["tot"] * 1000, 2.0),
        xytext=(3.45, 1.55),
        fontsize=8.1,
        color=RUST,
        va="center",
        arrowprops={"arrowstyle": "->", "color": RUST, "lw": 0.8},
    )

    ax1.set_xlim(0, 7.15)
    ax1.set_ylim(-0.55, 5.05)
    ax1.set_xlabel("Walk Score  (× 10⁻³)")
    ax1.set_title(f"A. Top-5 Ranked Candidates (out of {pool_size:,})", loc="left", pad=26)
    ax1.legend(loc="upper left", bbox_to_anchor=(-0.01, 1.075), frameon=False, ncol=3, fontsize=8.0, columnspacing=1.2, handletextpad=0.4)

    # Panel B: Minimalist Evidence Audit Trace for Rank #1
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 100)
    ax2.axis("off")

    ax2.text(0, 96, f"B. Evidence Audit Trace for Rank #1 (User #{top1_uid})", fontsize=11.0, fontweight="bold", color=INK)
    ax2.text(
        0,
        90.0,
        f"Prior 180d record: {u_total_recent} answers, {u_acc_recent} accepted ({100.0*u_acc_recent/u_total_recent:.1f}%)  ·  Score = {decomp['total']:.5f}",
        fontsize=8.3,
        color=MUTED,
    )
    ax2.plot([0, 100], [86.8, 86.8], color=INK, lw=0.8)

    # Section 1: Tag Hop 2 (Navy 3pt bar)
    ax2.plot([0, 0], [66.5, 82.5], color=NAVY, lw=3.2, solid_capstyle="butt")
    ax2.text(2.5, 80.5, f"Direct Tag Paths (Hop 2)  —  {decomp['pct_tag_hop2']:.1f}%  (+{decomp['tag_hop2']:.5f})", fontsize=9.2, fontweight="bold", color=NAVY)
    ax2.text(2.5, 75.5, "Query Tag", fontsize=8.0, fontweight="bold", color=MUTED)
    ax2.text(36.0, 75.5, "Seed Weight", fontsize=8.0, fontweight="bold", color=MUTED)
    ax2.text(68.0, 75.5, "Unscaled Hop-2 Score", fontsize=8.0, fontweight="bold", color=MUTED)
    for row_i, item in enumerate(tag_items):
        ry = 71.0 - row_i * 4.5
        ax2.text(2.5, ry, f"{item['tag']}", fontsize=8.4, color=INK)
        ax2.text(36.0, ry, f"{float(item['seed_weight']):.2f}", fontsize=8.4, color=INK)
        ax2.text(68.0, ry, f"{float(item['hop2_contribution']):.5f}", fontsize=8.4, color=INK)

    ax2.plot([0, 100], [63.2, 63.2], color=GRID, lw=0.8)

    # Section 2: BM25 Hop 1 (Rust 3pt bar)
    ax2.plot([0, 0], [18.5, 59.5], color=RUST, lw=3.2, solid_capstyle="butt")
    ax2.text(2.5, 57.5, f"Similar BM25 Questions (Hop 1)  —  {decomp['pct_ret_hop1']:.1f}%  (+{decomp['ret_hop1']:.5f})", fontsize=9.2, fontweight="bold", color=RUST)
    ax2.text(2.5, 52.0, "Retrieved Question & Topic", fontsize=8.0, fontweight="bold", color=MUTED)
    ax2.text(59.0, 52.0, "Age", fontsize=8.0, fontweight="bold", color=MUTED)
    ax2.text(68.0, 52.0, "Quality", fontsize=8.0, fontweight="bold", color=MUTED)
    ax2.text(84.5, 52.0, "P_QU", fontsize=8.0, fontweight="bold", color=MUTED)

    for idx, item in enumerate(ret_items):
        rqid = int(item["question_id"])
        p_qu = float(item["p_qu"])
        age_d, vscore = ans_info[rqid]
        ry = 46.0 - idx * 7.2
        ax2.text(2.5, ry, f"#{rqid}  {short_titles[rqid]}", fontsize=8.1, color=INK, va="center")
        ax2.text(59.0, ry, f"{age_d}d", fontsize=8.1, color=MUTED, va="center")
        vtxt = f"Acc., +{vscore}v" if vscore > 0 else "Acc., 0v"
        ax2.text(68.0, ry, vtxt, fontsize=8.1, color=INK, va="center")
        ax2.barh(ry, 10.0 * p_qu, left=84.5, height=2.6, color=RUST, alpha=0.22, zorder=1)
        ax2.text(95.8, ry, f"{p_qu:.2f}", fontsize=8.1, fontweight="bold", color=RUST, ha="left", va="center")
        if idx < 3:
            ax2.plot([2.5, 100], [ry - 3.6, ry - 3.6], color="#F3F4F6", lw=0.6)

    ax2.plot([0, 100], [14.8, 14.8], color=GRID, lw=0.8)

    # Section 3: Multi-Hop (Gray 3pt bar)
    ax2.plot([0, 0], [2.5, 11.5], color=SOFT_GRAY, lw=3.2, solid_capstyle="butt")
    ax2.text(2.5, 9.5, f"Multi-Hop Diffusion (k ≥ 3)  —  {decomp['pct_higher_hop3plus']:.1f}%  (+{decomp['higher_hop3plus']:.5f})", fontsize=9.1, fontweight="bold", color=MID_GRAY)
    ax2.text(2.5, 4.0, "Higher-order co-answer diffusion across related TensorFlow questions.", fontsize=8.1, color=MUTED)

    fig.suptitle(
        f"Worked Example: Path Attribution on Test Query #{qid} ({q_date})",
        fontsize=12.4,
        fontweight="bold",
        y=0.965,
    )
    fig.text(
        0.5,
        0.895,
        f"\"{q_title}\"  ·  Tags: {', '.join(initial_tags)}",
        ha="center",
        fontsize=9.2,
        style="italic",
        color=MUTED,
    )
    fig.savefig(out_path, dpi=240, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the 2 publication figures.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed/so_bq"))
    parser.add_argument("--snapshots-dir", type=Path, default=Path("data/snapshots/so_bq"))
    parser.add_argument("--config", type=Path, default=Path("configs/link_analysis_v4.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()

    _apply_theme()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary = _load_summary_csv(args.results_dir / "test_main_summary.csv")

    plot_fig2_main_multi_cutoff(summary, args.output_dir / "fig2_main_multi_cutoff.png")
    plot_fig5_real_case_study(
        args.results_dir / "online_latency_and_explain.json",
        args.processed_dir,
        args.snapshots_dir,
        args.config,
        args.output_dir / "fig5_real_case_study.png",
    )
    print(f"Generated 2 publication figures in {args.output_dir}")


if __name__ == "__main__":
    main()
