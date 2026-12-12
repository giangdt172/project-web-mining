#!/usr/bin/env python3
"""End-to-end v4 Graph-Centric Link Analysis tuning, evaluation, and online benchmark."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy import sparse

from so_expert_rec.config import ExperimentConfig, config_to_dict, load_config
from so_expert_rec.evaluation.eval_data import (
    MonthlyEvalQueries,
    build_query_segment_metadata,
    evaluate_segments,
    load_eval_queries_by_month,
)
from so_expert_rec.evaluation.metrics import (
    EvaluationSummary,
    compute_load_concentration,
    evaluate_ranked_user_ids,
    summarize_latency_ms,
)
from so_expert_rec.evaluation.significance import (
    HypothesisTestResult,
    apply_holm_correction,
    compare_systems_paired,
)
from so_expert_rec.models.ranking import make_tie_break_keys, rank_candidates_with_tie_break
from so_expert_rec.features.expertise import build_query_tag_weights
from so_expert_rec.features.snapshot import (
    PrecomputedStore,
    build_decayed_activity_matrix,
    build_full_asker_answerer_graph,
    build_or_load_bm25_snapshot,
    build_or_load_graph_snapshot,
    build_or_load_snapshot,
    build_snapshot_question_user_qtau,
    load_asker_by_qid,
    load_question_bm25_texts,
    month_start_ts,
)
from so_expert_rec.graph.builder import HeterogeneousGraph
from so_expert_rec.graph.ppr import (
    build_per_tag_user_ppr_cache,
    compose_online_ppr,
    score_question_ppr_on_pool,
    score_tag_ppr_on_pool,
)
from so_expert_rec.graph.walks import decompose_ppr_paths, global_pagerank, hits_scores
from so_expert_rec.models.candidates import build_shared_candidate_pool, compute_pool_ceilings
from so_expert_rec.retrieval.bm25 import BM25SnapshotIndex, retrieve_bm25_batch

V4_SYSTEMS: tuple[str, ...] = ("B2", "B3", "L1", "L2", "M0", "M1", "M2", "M3", "M4")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _slice_monthly_batch(batch: MonthlyEvalQueries, max_queries: int) -> MonthlyEvalQueries:
    """Slice a MonthlyEvalQueries batch to at most `max_queries` rows for smoke runs."""
    n = min(int(max_queries), len(batch.question_ids))
    return MonthlyEvalQueries(
        month=batch.month,
        question_ids=batch.question_ids[:n],
        asker_ids=batch.asker_ids[:n],
        query_tag_matrix=batch.query_tag_matrix[:n].tocsr(),
        useful_ground_truth=batch.useful_ground_truth[:n],
        responded_ground_truth=batch.responded_ground_truth[:n],
        bm25_texts=batch.bm25_texts[:n],
    )


def _make_v4_cfg(
    base: ExperimentConfig,
    *,
    kappa: float,
    damping: float,
    idf_alpha: float,
    uu_mode: str,
    eta: float,
    tq_temporal: bool = True,
    tq_answered_only: bool = True,
    qu_undecayed: bool = True,
) -> ExperimentConfig:
    """Return an ExperimentConfig copy with updated graph hyperparameters."""
    eff_uu_mode = uu_mode if eta > 0.0 else "none"
    return replace(
        base,
        graph=replace(
            base.graph,
            kappa_multiplier=float(kappa),
            damping=float(damping),
            tag_seed_idf_alpha=float(idf_alpha),
            tq_temporal=tq_temporal,
            tq_answered_only=tq_answered_only,
            qu_undecayed=qu_undecayed,
            uu_mode=eff_uu_mode,
            eta=float(eta),
            uniform_tag_weights=False,
            include_asker_answerer=False,
            one_hop_only=False,
        ),
    )


def _filter_and_normalize_bm25_row(
    row_idx: np.ndarray,
    row_scores: np.ndarray,
    answered_mask: np.ndarray,
    snapshot_day: int,
    question_days: np.ndarray,
    top_k: int,
    tau_r: float | None,
) -> tuple[list[int], list[float]]:
    """Keep the first `top_k` answered positive BM25 hits, apply optional decay, and L1-normalize."""
    kept_idx: list[int] = []
    kept_w: list[float] = []
    n_ans = len(answered_mask)
    for q_i, sc in zip(row_idx, row_scores):
        qi = int(q_i)
        s = float(sc)
        if qi < 0 or qi >= n_ans or s <= 0.0 or not answered_mask[qi]:
            continue
        if tau_r is not None:
            age = max(0.0, float(snapshot_day) - float(question_days[qi]))
            s *= math.exp(-age / float(tau_r))
        if s > 0.0:
            kept_idx.append(qi)
            kept_w.append(s)
            if len(kept_idx) >= top_k:
                break

    total = sum(kept_w)
    if total <= 0.0:
        return [], []
    norm_w = [w / total for w in kept_w]
    return kept_idx, norm_w


def build_answered_bm25_seeds(
    bm25_idx: BM25SnapshotIndex,
    graph: HeterogeneousGraph,
    query_texts: list[str],
    snapshot_day: int,
    question_days: np.ndarray,
    top_k: int = 50,
    tau_r: float | None = None,
) -> tuple[np.ndarray, np.ndarray, sparse.csr_matrix, np.ndarray, list[list[tuple[int, float]]]]:
    """Retrieve BM25 seeds filtered to answered historical questions with optional recency decay.

    Returns `(kept_q_idx, kept_q_scores, q_seed_csr, has_q, raw_top_q_list)`.
    """
    n_queries = len(query_texts)
    n_q_graph = graph.num_questions
    if n_queries == 0 or bm25_idx.num_docs == 0 or top_k <= 0 or n_q_graph == 0:
        return (
            np.full((n_queries, 0), -1, dtype=np.int64),
            np.zeros((n_queries, 0), dtype=np.float64),
            sparse.csr_matrix((n_queries, n_q_graph), dtype=np.float64),
            np.zeros(n_queries, dtype=bool),
            [[] for _ in range(n_queries)],
        )

    fetch_k = min(max(int(top_k) * 2, 100), int(bm25_idx.num_docs))
    raw_idx, raw_scores = retrieve_bm25_batch(bm25_idx, query_texts, top_k=fetch_k)
    answered_mask = np.diff(graph.p_question_to_user.indptr) > 0

    kept_q_idx = np.full((n_queries, int(top_k)), -1, dtype=np.int64)
    kept_q_scores = np.zeros((n_queries, int(top_k)), dtype=np.float64)
    has_q = np.zeros(n_queries, dtype=bool)
    raw_top_q_list: list[list[tuple[int, float]]] = []
    csr_rows: list[int] = []
    csr_cols: list[int] = []
    csr_data: list[float] = []

    for i in range(n_queries):
        q_idxs, q_ws = _filter_and_normalize_bm25_row(
            raw_idx[i],
            raw_scores[i],
            answered_mask,
            snapshot_day=snapshot_day,
            question_days=question_days,
            top_k=int(top_k),
            tau_r=tau_r,
        )
        if q_idxs:
            m = len(q_idxs)
            kept_q_idx[i, :m] = q_idxs
            kept_q_scores[i, :m] = q_ws
            has_q[i] = True
            raw_top_q_list.append(list(zip(q_idxs, q_ws)))
            csr_rows.extend([i] * m)
            csr_cols.extend(q_idxs)
            csr_data.extend(q_ws)
        else:
            raw_top_q_list.append([])

    q_seed_csr = sparse.csr_matrix(
        (csr_data, (csr_rows, csr_cols)),
        shape=(n_queries, n_q_graph),
        dtype=np.float64,
    )
    return kept_q_idx, kept_q_scores, q_seed_csr, has_q, raw_top_q_list


def combine_tag_and_question_scores(
    x_tag: np.ndarray,
    x_ret: np.ndarray,
    has_t: np.ndarray,
    has_q: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Linearly combine tag-seeded and question-seeded PPR scores with exact fallback handling."""
    g = float(gamma)
    has_pos_q = has_q & (g > 0.0)
    tag_scale = np.where(has_pos_q, 1.0 - g, 1.0)
    q_scale = np.where(has_pos_q, np.where(has_t, g, 1.0), 0.0)
    return tag_scale[:, None] * x_tag + q_scale[:, None] * x_ret


def _rank_and_eval_chunk(
    scores: np.ndarray,
    pool_uids: np.ndarray,
    asker_pos: np.ndarray,
    tie_keys: np.ndarray,
    gt_list: list[dict[int, int]],
    k_top: int,
    k_ndcg: int | tuple[int, ...] = 10,
    k_recall: tuple[int, ...] = (5, 10),
    k_mrr: int | tuple[int, ...] = 10,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Rank a query chunk with tie-breaking and evaluate per-query metrics."""
    ranked_pos = rank_candidates_with_tie_break(scores, asker_pos, tie_keys, top_k=k_top)
    ranked_uids = pool_uids[ranked_pos] if k_top > 0 else np.empty((len(gt_list), 0), dtype=np.int64)
    metrics = evaluate_ranked_user_ids(
        ranked_uids,
        gt_list,
        k_ndcg=k_ndcg,
        k_recall=k_recall,
        k_mrr=k_mrr,
    )
    return metrics, ranked_uids


def _eval_tag_ppr_on_batches(
    batches: list[MonthlyEvalQueries],
    cfg: ExperimentConfig,
    store: PrecomputedStore,
    query_chunk_size: int = 256,
) -> tuple[float, np.ndarray]:
    """Evaluate a tag-only v4 PPR configuration across batches and return `(mean_ndcg10, per_query_ndcg10)`."""
    per_query_ndcg: list[np.ndarray] = []
    for batch in batches:
        snap = build_or_load_snapshot(
            month=batch.month,
            config=cfg,
            processed_dir=cfg.paths.processed_dir,
            snapshots_dir=cfg.paths.snapshots_dir,
            store=store,
            use_cache=True,
        )
        graph = build_or_load_graph_snapshot(
            month=batch.month,
            config=cfg,
            processed_dir=cfg.paths.processed_dir,
            snapshots_dir=cfg.paths.snapshots_dir,
            store=store,
            snapshot=snap,
            unweighted=False,
            use_cache=True,
        )
        pool_idx = build_shared_candidate_pool(
            user_last_answer_day=snap.user_last_answer_day,
            snapshot_day=snap.snapshot_day,
            activity_window_days=cfg.candidates.activity_window_days,
        )
        pool_uids = store.user_ids[pool_idx]
        uid_to_pos = {int(uid): pos for pos, uid in enumerate(pool_uids)}
        asker_pos = np.asarray(
            [uid_to_pos.get(int(a), -1) if a is not None else -1 for a in batch.asker_ids],
            dtype=np.int64,
        )
        pi_mat = build_query_tag_weights(
            batch.query_tag_matrix,
            snap.expertise.tag_idf,
            uniform=False,
            idf_alpha=cfg.graph.tag_seed_idf_alpha,
        )
        k_top = min(10, len(pool_idx))
        n_q = len(batch.question_ids)
        for c_start in range(0, n_q, query_chunk_size):
            c_end = min(c_start + query_chunk_size, n_q)
            c_tie = make_tie_break_keys(
                batch.question_ids[c_start:c_end],
                num_pool_users=len(pool_idx),
                seed=cfg.fusion.tie_break_seed,
            )
            scores = score_tag_ppr_on_pool(
                pi_matrix=pi_mat[c_start:c_end],
                graph=graph,
                pool_indices=pool_idx,
                damping=cfg.graph.damping,
                tol=cfg.graph.ppr_tol,
                max_iter=cfg.graph.ppr_max_iter,
            )
            m_dict, _ = _rank_and_eval_chunk(
                scores,
                pool_uids,
                asker_pos[c_start:c_end],
                c_tie,
                batch.useful_ground_truth[c_start:c_end],
                k_top,
            )
            per_query_ndcg.append(m_dict["ndcg@10"])
        del graph
        gc.collect()

    all_ndcg = np.concatenate(per_query_ndcg) if per_query_ndcg else np.empty(0, dtype=np.float64)
    mean_val = float(all_ndcg.mean()) if all_ndcg.size else 0.0
    return mean_val, all_ndcg


def tune_on_val_tune(
    base_cfg: ExperimentConfig,
    v4_cfg: dict[str, Any],
    store: PrecomputedStore,
    val_tune_batches: list[MonthlyEvalQueries],
    get_bm25_texts: Callable[[], list[str]],
    query_chunk_size: int = 256,
) -> dict[str, Any]:
    """Run compact staged tuning (T1: M2, T2: M3, T3: M4) on `val_tune`."""
    kappa_grid = [float(x) for x in v4_cfg.get("kappa_grid", [1.0, 2.0, 4.0])]
    damping_grid = [float(x) for x in v4_cfg.get("damping_grid", [0.5, 0.7, 0.85])]
    idf_alpha_grid = [float(x) for x in v4_cfg.get("idf_alpha_grid", [0.0, 0.5, 1.0])]
    eta_grid = [float(x) for x in v4_cfg.get("eta_grid", [0.05, 0.1, 0.2, 0.3])]
    gamma_grid = [float(x) for x in v4_cfg.get("gamma_grid", [0.1, 0.2, 0.3, 0.4, 0.5])]
    raw_tau_grid = v4_cfg.get("question_seed_tau_grid", [180.0, None])
    tau_grid: list[float | None] = [None if x is None else float(x) for x in raw_tau_grid]
    bm25_top_k = int(v4_cfg.get("bm25_top_k", base_cfg.retrieval.top_k))

    # Stage T1: M2 (eta=0.0) sequential 1D sweeps
    t1_kappa_records: list[dict[str, Any]] = []
    best_kappa = kappa_grid[0]
    best_kappa_score = -1.0
    for kappa in kappa_grid:
        cfg_k = _make_v4_cfg(base_cfg, kappa=kappa, damping=0.7, idf_alpha=0.5, uu_mode="none", eta=0.0)
        mean_ndcg, _ = _eval_tag_ppr_on_batches(val_tune_batches, cfg_k, store, query_chunk_size)
        t1_kappa_records.append({"kappa_multiplier": kappa, "ndcg_at_10": mean_ndcg})
        if mean_ndcg > best_kappa_score:
            best_kappa_score = mean_ndcg
            best_kappa = kappa
        print(f"  [T1 kappa={kappa}] val_tune NDCG@10 = {mean_ndcg:.4f}")

    t1_damping_records: list[dict[str, Any]] = []
    best_damping = damping_grid[0]
    best_damping_score = -1.0
    for damp in damping_grid:
        cfg_d = _make_v4_cfg(
            base_cfg, kappa=best_kappa, damping=damp, idf_alpha=0.5, uu_mode="none", eta=0.0
        )
        mean_ndcg, _ = _eval_tag_ppr_on_batches(val_tune_batches, cfg_d, store, query_chunk_size)
        t1_damping_records.append({"damping": damp, "ndcg_at_10": mean_ndcg})
        if mean_ndcg > best_damping_score:
            best_damping_score = mean_ndcg
            best_damping = damp
        print(f"  [T1 damping={damp}] val_tune NDCG@10 = {mean_ndcg:.4f}")

    t1_alpha_records: list[dict[str, Any]] = []
    best_alpha = idf_alpha_grid[0]
    best_alpha_score = -1.0
    m2_ndcg_arr = np.empty(0, dtype=np.float64)
    for alpha in idf_alpha_grid:
        cfg_a = _make_v4_cfg(
            base_cfg, kappa=best_kappa, damping=best_damping, idf_alpha=alpha, uu_mode="none", eta=0.0
        )
        mean_ndcg, ndcg_arr = _eval_tag_ppr_on_batches(val_tune_batches, cfg_a, store, query_chunk_size)
        t1_alpha_records.append({"tag_seed_idf_alpha": alpha, "ndcg_at_10": mean_ndcg})
        if mean_ndcg > best_alpha_score:
            best_alpha_score = mean_ndcg
            best_alpha = alpha
            m2_ndcg_arr = ndcg_arr
        print(f"  [T1 idf_alpha={alpha}] val_tune NDCG@10 = {mean_ndcg:.4f}")

    # Stage T2: M3 Competition P_UU sweep + parsimony CI test vs M2
    t2_eta_records: list[dict[str, Any]] = []
    best_eta_m3 = eta_grid[0]
    best_eta_score = -1.0
    m3_ndcg_arr = np.empty(0, dtype=np.float64)
    for eta in eta_grid:
        cfg_e = _make_v4_cfg(
            base_cfg,
            kappa=best_kappa,
            damping=best_damping,
            idf_alpha=best_alpha,
            uu_mode="competition",
            eta=eta,
        )
        mean_ndcg, ndcg_arr = _eval_tag_ppr_on_batches(val_tune_batches, cfg_e, store, query_chunk_size)
        t2_eta_records.append({"eta": eta, "ndcg_at_10": mean_ndcg})
        if mean_ndcg > best_eta_score:
            best_eta_score = mean_ndcg
            best_eta_m3 = eta
            m3_ndcg_arr = ndcg_arr
        print(f"  [T2 eta={eta}] val_tune NDCG@10 = {mean_ndcg:.4f}")

    m3_vs_m2 = compare_systems_paired(
        hypothesis_id="val_tune_M3_vs_M2",
        system_a=f"M3(eta={best_eta_m3})",
        system_b="M2",
        scores_a=m3_ndcg_arr,
        scores_b=m2_ndcg_arr,
        n_bootstrap=base_cfg.evaluation.bootstrap_samples,
        n_trials=base_cfg.evaluation.randomization_trials,
        alpha=base_cfg.evaluation.alpha,
        seed=base_cfg.evaluation.random_seed,
    )
    m3_accepted_for_m4 = bool(m3_vs_m2.ci_low > 0.0)
    m4_eta = float(best_eta_m3) if m3_accepted_for_m4 else 0.0
    print(
        f"  [T2 parsimony] M3(eta={best_eta_m3}) vs M2: delta={m3_vs_m2.delta_mean:+.4f}, "
        f"95% CI=[{m3_vs_m2.ci_low:+.4f}, {m3_vs_m2.ci_high:+.4f}] -> "
        f"accepted={m3_accepted_for_m4} (m4_eta={m4_eta})"
    )

    # Stage T3: M4 BM25 question-seed sweep (compute x_tag once and x_ret once per tau_r)
    cfg_m4_base = _make_v4_cfg(
        base_cfg,
        kappa=best_kappa,
        damping=best_damping,
        idf_alpha=best_alpha,
        uu_mode="competition" if m4_eta > 0.0 else "none",
        eta=m4_eta,
    )
    t3_scores_by_pair: dict[tuple[float | None, float], list[np.ndarray]] = {
        (tau_r, gamma): [] for tau_r in tau_grid for gamma in gamma_grid
    }
    for batch in val_tune_batches:
        snap = build_or_load_snapshot(
            month=batch.month,
            config=cfg_m4_base,
            processed_dir=base_cfg.paths.processed_dir,
            snapshots_dir=base_cfg.paths.snapshots_dir,
            store=store,
            use_cache=True,
        )
        graph = build_or_load_graph_snapshot(
            month=batch.month,
            config=cfg_m4_base,
            processed_dir=base_cfg.paths.processed_dir,
            snapshots_dir=base_cfg.paths.snapshots_dir,
            store=store,
            snapshot=snap,
            unweighted=False,
            use_cache=True,
        )
        bm25_dir = Path(base_cfg.paths.snapshots_dir) / batch.month / "bm25_index"
        q_texts = None if (bm25_dir / "bm25_meta.json").exists() else get_bm25_texts()
        bm25_idx = build_or_load_bm25_snapshot(
            month=batch.month,
            processed_dir=base_cfg.paths.processed_dir,
            snapshots_dir=base_cfg.paths.snapshots_dir,
            store=store,
            snapshot=snap,
            question_bm25_texts=q_texts,
            use_cache=True,
        )
        pool_idx = build_shared_candidate_pool(
            user_last_answer_day=snap.user_last_answer_day,
            snapshot_day=snap.snapshot_day,
            activity_window_days=base_cfg.candidates.activity_window_days,
        )
        pool_uids = store.user_ids[pool_idx]
        uid_to_pos = {int(uid): pos for pos, uid in enumerate(pool_uids)}
        asker_pos = np.asarray(
            [uid_to_pos.get(int(a), -1) if a is not None else -1 for a in batch.asker_ids],
            dtype=np.int64,
        )
        pi_mat = build_query_tag_weights(
            batch.query_tag_matrix,
            snap.expertise.tag_idf,
            uniform=False,
            idf_alpha=best_alpha,
        )
        seeds_by_tau: dict[float | None, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for tau_r in tau_grid:
            k_q_idx, k_q_sc, _, has_q_all, _ = build_answered_bm25_seeds(
                bm25_idx=bm25_idx,
                graph=graph,
                query_texts=batch.bm25_texts,
                snapshot_day=snap.snapshot_day,
                question_days=store.question_days,
                top_k=bm25_top_k,
                tau_r=tau_r,
            )
            seeds_by_tau[tau_r] = (k_q_idx, k_q_sc, has_q_all)

        k_top = min(10, len(pool_idx))
        n_q = len(batch.question_ids)
        for c_start in range(0, n_q, query_chunk_size):
            c_end = min(c_start + query_chunk_size, n_q)
            c_pi = pi_mat[c_start:c_end]
            has_t_c = np.asarray(c_pi.sum(axis=1)).ravel() > 0.0
            c_asker = asker_pos[c_start:c_end]
            c_gt = batch.useful_ground_truth[c_start:c_end]
            c_tie = make_tie_break_keys(
                batch.question_ids[c_start:c_end],
                num_pool_users=len(pool_idx),
                seed=base_cfg.fusion.tie_break_seed,
            )
            x_tag_c = score_tag_ppr_on_pool(
                pi_matrix=c_pi,
                graph=graph,
                pool_indices=pool_idx,
                damping=best_damping,
                tol=base_cfg.graph.ppr_tol,
                max_iter=base_cfg.graph.ppr_max_iter,
            )
            for tau_r in tau_grid:
                k_q_idx, k_q_sc, has_q_all = seeds_by_tau[tau_r]
                x_ret_c, has_q_c = score_question_ppr_on_pool(
                    retrieved_q_indices=k_q_idx[c_start:c_end],
                    retrieved_q_scores=k_q_sc[c_start:c_end],
                    graph=graph,
                    pool_indices=pool_idx,
                    damping=best_damping,
                    tol=base_cfg.graph.ppr_tol,
                    max_iter=base_cfg.graph.ppr_max_iter,
                )
                for gamma in gamma_grid:
                    scores = combine_tag_and_question_scores(
                        x_tag_c, x_ret_c, has_t_c, has_q_c, gamma=gamma
                    )
                    m_dict, _ = _rank_and_eval_chunk(
                        scores, pool_uids, c_asker, c_tie, c_gt, k_top
                    )
                    t3_scores_by_pair[(tau_r, gamma)].append(m_dict["ndcg@10"])
        del graph, bm25_idx, seeds_by_tau
        gc.collect()

    t3_records: list[dict[str, Any]] = []
    best_tau_r: float | None = tau_grid[0]
    best_gamma: float = gamma_grid[0]
    best_m4_score = -1.0
    for tau_r in tau_grid:
        for gamma in gamma_grid:
            arr = (
                np.concatenate(t3_scores_by_pair[(tau_r, gamma)])
                if t3_scores_by_pair[(tau_r, gamma)]
                else np.empty(0, dtype=np.float64)
            )
            mean_ndcg = float(arr.mean()) if arr.size else 0.0
            t3_records.append(
                {
                    "question_seed_tau_days": tau_r,
                    "seed_gamma": gamma,
                    "ndcg_at_10": mean_ndcg,
                }
            )
            if mean_ndcg > best_m4_score:
                best_m4_score = mean_ndcg
                best_tau_r = tau_r
                best_gamma = gamma
            print(f"  [T3 tau_r={tau_r}, gamma={gamma}] val_tune NDCG@10 = {mean_ndcg:.4f}")

    return {
        "skipped_tuning": False,
        "val_tune_months": [b.month for b in val_tune_batches],
        "num_queries": int(sum(len(b.question_ids) for b in val_tune_batches)),
        "selected": {
            "kappa_multiplier": float(best_kappa),
            "damping": float(best_damping),
            "tag_seed_idf_alpha": float(best_alpha),
            "best_eta_m3": float(best_eta_m3),
            "m3_accepted_for_m4": m3_accepted_for_m4,
            "m4_eta": float(m4_eta),
            "question_seed_tau_days": best_tau_r,
            "seed_gamma": float(best_gamma),
            "bm25_top_k": bm25_top_k,
        },
        "stage_t1_kappa": t1_kappa_records,
        "stage_t1_damping": t1_damping_records,
        "stage_t1_idf_alpha": t1_alpha_records,
        "stage_t2_eta": t2_eta_records,
        "stage_t2_m3_vs_m2": asdict(m3_vs_m2),
        "stage_t3_bm25_seed": t3_records,
    }


def evaluate_v4_systems_on_batches(
    batches: list[MonthlyEvalQueries],
    base_cfg: ExperimentConfig,
    store: PrecomputedStore,
    asker_by_qid: dict[int, int],
    get_bm25_texts: Callable[[], list[str]],
    selected: dict[str, Any],
    l1_damping: float = 0.85,
    query_chunk_size: int = 256,
    include_raw_hits: bool = False,
) -> dict[str, Any]:
    """Evaluate B2, B3, L1, L2, and M0..M4 over monthly batches with bounded RAM."""
    best_kappa = float(selected["kappa_multiplier"])
    best_damping = float(selected["damping"])
    best_alpha = float(selected["tag_seed_idf_alpha"])
    best_eta_m3 = float(selected["best_eta_m3"])
    m4_eta = float(selected["m4_eta"])
    best_tau_r = selected["question_seed_tau_days"]
    best_gamma = float(selected["seed_gamma"])
    bm25_top_k = int(selected["bm25_top_k"])

    cfg_m0 = _make_v4_cfg(
        base_cfg,
        kappa=base_cfg.graph.kappa_multiplier,
        damping=base_cfg.baselines.b4_damping,
        idf_alpha=1.0,
        uu_mode="none",
        eta=0.0,
        tq_temporal=False,
        tq_answered_only=False,
        qu_undecayed=False,
    )
    cfg_m1 = _make_v4_cfg(
        base_cfg,
        kappa=base_cfg.graph.kappa_multiplier,
        damping=base_cfg.baselines.b4_damping,
        idf_alpha=1.0,
        uu_mode="none",
        eta=0.0,
        tq_temporal=True,
        tq_answered_only=True,
        qu_undecayed=False,
    )
    cfg_m2 = _make_v4_cfg(
        base_cfg,
        kappa=best_kappa,
        damping=best_damping,
        idf_alpha=best_alpha,
        uu_mode="none",
        eta=0.0,
    )
    cfg_m3 = _make_v4_cfg(
        base_cfg,
        kappa=best_kappa,
        damping=best_damping,
        idf_alpha=best_alpha,
        uu_mode="competition" if best_eta_m3 > 0.0 else "none",
        eta=best_eta_m3,
    )
    cfg_m4 = _make_v4_cfg(
        base_cfg,
        kappa=best_kappa,
        damping=best_damping,
        idf_alpha=best_alpha,
        uu_mode="competition" if m4_eta > 0.0 else "none",
        eta=m4_eta,
    )

    per_sys_ndcg10: dict[str, list[np.ndarray]] = {s: [] for s in V4_SYSTEMS}
    per_sys_ndcg30: dict[str, list[np.ndarray]] = {s: [] for s in V4_SYSTEMS}
    per_sys_ndcg50: dict[str, list[np.ndarray]] = {s: [] for s in V4_SYSTEMS}
    per_sys_rec5: dict[str, list[np.ndarray]] = {s: [] for s in V4_SYSTEMS}
    per_sys_rec10: dict[str, list[np.ndarray]] = {s: [] for s in V4_SYSTEMS}
    per_sys_rec50: dict[str, list[np.ndarray]] = {s: [] for s in V4_SYSTEMS}
    per_sys_mrr10: dict[str, list[np.ndarray]] = {s: [] for s in V4_SYSTEMS}
    per_sys_mrr50: dict[str, list[np.ndarray]] = {s: [] for s in V4_SYSTEMS}
    per_sys_top5_uids: dict[str, list[np.ndarray]] = {s: [] for s in V4_SYSTEMS}
    per_sys_batch_lat_ms: dict[str, list[float]] = {s: [] for s in V4_SYSTEMS}
    per_sys_query_lat_ms: dict[str, list[float]] = {s: [] for s in V4_SYSTEMS}
    per_month_records: list[dict[str, Any]] = []

    raw_hits_ndcg10: list[np.ndarray] = []
    raw_hits_month_stats: list[dict[str, Any]] = []

    pool_sizes: list[int] = []
    total_q = 0
    covered_q = 0
    total_pos = 0
    cold_pos = 0

    for batch in batches:
        snap = build_or_load_snapshot(
            month=batch.month,
            config=cfg_m2,
            processed_dir=base_cfg.paths.processed_dir,
            snapshots_dir=base_cfg.paths.snapshots_dir,
            store=store,
            use_cache=True,
        )
        pool_idx = build_shared_candidate_pool(
            user_last_answer_day=snap.user_last_answer_day,
            snapshot_day=snap.snapshot_day,
            activity_window_days=base_cfg.candidates.activity_window_days,
        )
        pool_uids = store.user_ids[pool_idx]
        uid_to_pos = {int(uid): pos for pos, uid in enumerate(pool_uids)}
        asker_pos = np.asarray(
            [uid_to_pos.get(int(a), -1) if a is not None else -1 for a in batch.asker_ids],
            dtype=np.int64,
        )
        gt_list = batch.useful_ground_truth
        hist_uids = {int(u) for u in store.user_ids[snap.user_last_answer_day >= 0]}
        diag = compute_pool_ceilings(
            pool_user_ids=pool_uids,
            historical_user_ids=hist_uids,
            query_positive_user_ids=[set(gt.keys()) for gt in gt_list],
            query_asker_ids=batch.asker_ids,
        )
        pool_sizes.append(diag.pool_size)
        total_q += diag.num_queries
        covered_q += round(diag.candidate_recall * diag.num_queries)
        total_pos += diag.total_positive_pairs
        cold_pos += diag.cold_start_positive_pairs

        # B2 & B3 sparse matrices restricted to pool
        if base_cfg.baselines.b2_tau_days == base_cfg.quality.tau_days:
            n_tau_mat = snap.expertise.n_tau
        else:
            n_tau_mat = build_decayed_activity_matrix(
                store,
                snap.snapshot_day,
                month_start_ts(batch.month),
                tau_days=base_cfg.baselines.b2_tau_days,
            )
        n_tau_sub = n_tau_mat.tocsc()[:, pool_idx].tocsr() if len(pool_idx) > 0 else None
        exp_mat = (
            snap.expertise.e_sum
            if base_cfg.quality.expertise_variant == "E_sum"
            else snap.expertise.e_prod
        )
        exp_sub = exp_mat.tocsc()[:, pool_idx].tocsr() if len(pool_idx) > 0 else None

        pi_1 = build_query_tag_weights(
            batch.query_tag_matrix, snap.expertise.tag_idf, uniform=False, idf_alpha=1.0
        )
        pi_alpha = build_query_tag_weights(
            batch.query_tag_matrix, snap.expertise.tag_idf, uniform=False, idf_alpha=best_alpha
        )

        # L1 & L2 on full Asker -> Answerer graph
        t_l_graph = time.perf_counter()
        _, ans_q_idx, ans_u_idx, ans_q_tau = build_snapshot_question_user_qtau(
            store, snap, unweighted=False
        )
        adj_full, _, _ = build_full_asker_answerer_graph(
            base_cfg.paths.processed_dir,
            store,
            snap,
            ans_q_idx,
            ans_u_idx,
            ans_q_tau,
            asker_by_qid=asker_by_qid,
        )
        l_graph_ms = (time.perf_counter() - t_l_graph) * 1000.0

        t_l1 = time.perf_counter()
        r_l1 = global_pagerank(adj_full, damping=l1_damping)
        l1_pool = r_l1[pool_idx] if len(pool_idx) > 0 else np.empty(0, dtype=np.float64)
        l1_solve_ms = l_graph_ms + (time.perf_counter() - t_l1) * 1000.0

        t_l2 = time.perf_counter()
        a_l2, _ = hits_scores(adj_full, normalized=True, log_damp=True)
        l2_pool = a_l2[pool_idx] if len(pool_idx) > 0 else np.empty(0, dtype=np.float64)
        l2_solve_ms = l_graph_ms + (time.perf_counter() - t_l2) * 1000.0

        raw_hits_pool: np.ndarray | None = None
        if include_raw_hits:
            a_raw, _ = hits_scores(adj_full, normalized=False, log_damp=False)
            raw_hits_pool = a_raw[pool_idx] if len(pool_idx) > 0 else np.empty(0, dtype=np.float64)
            a2_all = a_raw * a_raw
            tot_all = float(a2_all.sum())
            top10_all = float(np.sort(a2_all)[-10:].sum() / tot_all) if tot_all > 0.0 else 0.0
            p2 = raw_hits_pool * raw_hits_pool
            tot_pool = float(p2.sum())
            top10_pool = float(np.sort(p2)[-10:].sum() / tot_pool) if tot_pool > 0.0 else 0.0
            frac_lt_1e6 = float(np.mean(raw_hits_pool < 1e-6)) if raw_hits_pool.size else 0.0
            raw_hits_month_stats.append(
                {
                    "month": batch.month,
                    "top10_l2_sq_share_all": top10_all,
                    "top10_l2_sq_share_pool": top10_pool,
                    "frac_pool_lt_1e6": frac_lt_1e6,
                }
            )
            del a_raw, a2_all, p2

        del adj_full, r_l1, a_l2

        # Graph snapshots for M0..M4
        g_m0 = build_or_load_graph_snapshot(
            batch.month,
            cfg_m0,
            base_cfg.paths.processed_dir,
            base_cfg.paths.snapshots_dir,
            store=store,
            snapshot=snap,
            unweighted=True,
            use_cache=True,
        )
        g_m1 = build_or_load_graph_snapshot(
            batch.month,
            cfg_m1,
            base_cfg.paths.processed_dir,
            base_cfg.paths.snapshots_dir,
            store=store,
            snapshot=snap,
            unweighted=True,
            use_cache=True,
        )
        g_m2 = build_or_load_graph_snapshot(
            batch.month,
            cfg_m2,
            base_cfg.paths.processed_dir,
            base_cfg.paths.snapshots_dir,
            store=store,
            snapshot=snap,
            unweighted=False,
            use_cache=True,
        )
        g_m3 = (
            g_m2
            if best_eta_m3 == 0.0
            else build_or_load_graph_snapshot(
                batch.month,
                cfg_m3,
                base_cfg.paths.processed_dir,
                base_cfg.paths.snapshots_dir,
                store=store,
                snapshot=snap,
                unweighted=False,
                use_cache=True,
            )
        )
        if m4_eta == best_eta_m3:
            g_m4 = g_m3
        elif m4_eta == 0.0:
            g_m4 = g_m2
        else:
            g_m4 = build_or_load_graph_snapshot(
                batch.month,
                cfg_m4,
                base_cfg.paths.processed_dir,
                base_cfg.paths.snapshots_dir,
                store=store,
                snapshot=snap,
                unweighted=False,
                use_cache=True,
            )

        bm25_dir = Path(base_cfg.paths.snapshots_dir) / batch.month / "bm25_index"
        q_texts = None if (bm25_dir / "bm25_meta.json").exists() else get_bm25_texts()
        bm25_idx = build_or_load_bm25_snapshot(
            month=batch.month,
            processed_dir=base_cfg.paths.processed_dir,
            snapshots_dir=base_cfg.paths.snapshots_dir,
            store=store,
            snapshot=snap,
            question_bm25_texts=q_texts,
            use_cache=True,
        )
        t_bm25 = time.perf_counter()
        kept_q_idx, kept_q_scores, _, _, _ = build_answered_bm25_seeds(
            bm25_idx=bm25_idx,
            graph=g_m4,
            query_texts=batch.bm25_texts,
            snapshot_day=snap.snapshot_day,
            question_days=store.question_days,
            top_k=bm25_top_k,
            tau_r=best_tau_r,
        )
        bm25_ms_month = (time.perf_counter() - t_bm25) * 1000.0

        m_ndcg10: dict[str, list[np.ndarray]] = {s: [] for s in V4_SYSTEMS}
        m_ndcg30: dict[str, list[np.ndarray]] = {s: [] for s in V4_SYSTEMS}
        m_ndcg50: dict[str, list[np.ndarray]] = {s: [] for s in V4_SYSTEMS}
        m_rec5: dict[str, list[np.ndarray]] = {s: [] for s in V4_SYSTEMS}
        m_rec10: dict[str, list[np.ndarray]] = {s: [] for s in V4_SYSTEMS}
        m_rec50: dict[str, list[np.ndarray]] = {s: [] for s in V4_SYSTEMS}
        m_mrr10: dict[str, list[np.ndarray]] = {s: [] for s in V4_SYSTEMS}
        m_mrr50: dict[str, list[np.ndarray]] = {s: [] for s in V4_SYSTEMS}
        m_top5: dict[str, list[np.ndarray]] = {s: [] for s in V4_SYSTEMS}
        m_elapsed_ms: dict[str, float] = {s: 0.0 for s in V4_SYSTEMS}
        m_elapsed_ms["L1"] += l1_solve_ms
        m_elapsed_ms["L2"] += l2_solve_ms
        m_elapsed_ms["M4"] += bm25_ms_month

        k_top = min(50, len(pool_idx))
        eval_cutoffs = {"k_ndcg": (10, 30, 50), "k_recall": (5, 10, 50), "k_mrr": (10, 50)}
        n_q = len(batch.question_ids)
        n_batch_q = max(1, n_q)

        for c_start in range(0, n_q, query_chunk_size):
            c_end = min(c_start + query_chunk_size, n_q)
            c_n = c_end - c_start
            c_pi_1 = pi_1[c_start:c_end]
            c_pi_alpha = pi_alpha[c_start:c_end]
            has_t_c = np.asarray(c_pi_alpha.sum(axis=1)).ravel() > 0.0
            c_asker = asker_pos[c_start:c_end]
            c_gt = gt_list[c_start:c_end]
            c_tie = make_tie_break_keys(
                batch.question_ids[c_start:c_end],
                num_pool_users=len(pool_idx),
                seed=base_cfg.fusion.tie_break_seed,
            )

            # B2
            t0 = time.perf_counter()
            s_b2 = (
                np.asarray((c_pi_1 @ n_tau_sub).toarray(), dtype=np.float64)
                if n_tau_sub is not None
                else np.empty((c_n, 0), dtype=np.float64)
            )
            m_b2, top_b2 = _rank_and_eval_chunk(s_b2, pool_uids, c_asker, c_tie, c_gt, k_top, **eval_cutoffs)
            m_elapsed_ms["B2"] += (time.perf_counter() - t0) * 1000.0

            # B3
            t0 = time.perf_counter()
            s_b3 = (
                np.asarray((c_pi_1 @ exp_sub).toarray(), dtype=np.float64)
                if exp_sub is not None
                else np.empty((c_n, 0), dtype=np.float64)
            )
            m_b3, top_b3 = _rank_and_eval_chunk(s_b3, pool_uids, c_asker, c_tie, c_gt, k_top, **eval_cutoffs)
            m_elapsed_ms["B3"] += (time.perf_counter() - t0) * 1000.0

            # L1
            t0 = time.perf_counter()
            s_l1 = np.broadcast_to(l1_pool[None, :], (c_n, len(pool_idx)))
            m_l1, top_l1 = _rank_and_eval_chunk(s_l1, pool_uids, c_asker, c_tie, c_gt, k_top, **eval_cutoffs)
            m_elapsed_ms["L1"] += (time.perf_counter() - t0) * 1000.0

            # L2
            t0 = time.perf_counter()
            s_l2 = np.broadcast_to(l2_pool[None, :], (c_n, len(pool_idx)))
            m_l2, top_l2 = _rank_and_eval_chunk(s_l2, pool_uids, c_asker, c_tie, c_gt, k_top, **eval_cutoffs)
            m_elapsed_ms["L2"] += (time.perf_counter() - t0) * 1000.0

            if include_raw_hits and raw_hits_pool is not None:
                s_raw = np.broadcast_to(raw_hits_pool[None, :], (c_n, len(pool_idx)))
                m_raw, _ = _rank_and_eval_chunk(s_raw, pool_uids, c_asker, c_tie, c_gt, min(10, k_top))
                raw_hits_ndcg10.append(m_raw["ndcg@10"])

            # M0
            t0 = time.perf_counter()
            s_m0 = score_tag_ppr_on_pool(
                c_pi_1,
                g_m0,
                pool_idx,
                damping=cfg_m0.graph.damping,
                tol=cfg_m0.graph.ppr_tol,
                max_iter=cfg_m0.graph.ppr_max_iter,
            )
            m_m0, top_m0 = _rank_and_eval_chunk(s_m0, pool_uids, c_asker, c_tie, c_gt, k_top, **eval_cutoffs)
            m_elapsed_ms["M0"] += (time.perf_counter() - t0) * 1000.0

            # M1
            t0 = time.perf_counter()
            s_m1 = score_tag_ppr_on_pool(
                c_pi_1,
                g_m1,
                pool_idx,
                damping=cfg_m1.graph.damping,
                tol=cfg_m1.graph.ppr_tol,
                max_iter=cfg_m1.graph.ppr_max_iter,
            )
            m_m1, top_m1 = _rank_and_eval_chunk(s_m1, pool_uids, c_asker, c_tie, c_gt, k_top, **eval_cutoffs)
            m_elapsed_ms["M1"] += (time.perf_counter() - t0) * 1000.0

            # M2
            t0 = time.perf_counter()
            s_m2 = score_tag_ppr_on_pool(
                c_pi_alpha,
                g_m2,
                pool_idx,
                damping=best_damping,
                tol=cfg_m2.graph.ppr_tol,
                max_iter=cfg_m2.graph.ppr_max_iter,
            )
            m2_solve_ms = (time.perf_counter() - t0) * 1000.0
            t_r = time.perf_counter()
            m_m2, top_m2 = _rank_and_eval_chunk(s_m2, pool_uids, c_asker, c_tie, c_gt, k_top, **eval_cutoffs)
            m_elapsed_ms["M2"] += m2_solve_ms + (time.perf_counter() - t_r) * 1000.0

            # M3
            if best_eta_m3 == 0.0:
                s_m3 = s_m2
                m3_solve_ms = m2_solve_ms
                m_m3, top_m3 = m_m2, top_m2
            else:
                t0 = time.perf_counter()
                s_m3 = score_tag_ppr_on_pool(
                    c_pi_alpha,
                    g_m3,
                    pool_idx,
                    damping=best_damping,
                    tol=cfg_m3.graph.ppr_tol,
                    max_iter=cfg_m3.graph.ppr_max_iter,
                )
                m3_solve_ms = (time.perf_counter() - t0) * 1000.0
                t_r = time.perf_counter()
                m_m3, top_m3 = _rank_and_eval_chunk(s_m3, pool_uids, c_asker, c_tie, c_gt, k_top, **eval_cutoffs)
                m_elapsed_ms["M3"] += m3_solve_ms + (time.perf_counter() - t_r) * 1000.0
            if best_eta_m3 == 0.0:
                m_elapsed_ms["M3"] += m2_solve_ms

            # M4
            if m4_eta == best_eta_m3:
                x_tag_m4 = s_m3
                m4_tag_ms = m3_solve_ms
            elif m4_eta == 0.0:
                x_tag_m4 = s_m2
                m4_tag_ms = m2_solve_ms
            else:
                t0 = time.perf_counter()
                x_tag_m4 = score_tag_ppr_on_pool(
                    c_pi_alpha,
                    g_m4,
                    pool_idx,
                    damping=best_damping,
                    tol=cfg_m4.graph.ppr_tol,
                    max_iter=cfg_m4.graph.ppr_max_iter,
                )
                m4_tag_ms = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            x_ret_m4, has_q_c = score_question_ppr_on_pool(
                retrieved_q_indices=kept_q_idx[c_start:c_end],
                retrieved_q_scores=kept_q_scores[c_start:c_end],
                graph=g_m4,
                pool_indices=pool_idx,
                damping=best_damping,
                tol=cfg_m4.graph.ppr_tol,
                max_iter=cfg_m4.graph.ppr_max_iter,
            )
            s_m4 = combine_tag_and_question_scores(
                x_tag_m4, x_ret_m4, has_t_c, has_q_c, gamma=best_gamma
            )
            m_m4, top_m4 = _rank_and_eval_chunk(s_m4, pool_uids, c_asker, c_tie, c_gt, k_top, **eval_cutoffs)
            m_elapsed_ms["M4"] += m4_tag_ms + (time.perf_counter() - t0) * 1000.0

            chunk_map = {
                "B2": (m_b2, top_b2),
                "B3": (m_b3, top_b3),
                "L1": (m_l1, top_l1),
                "L2": (m_l2, top_l2),
                "M0": (m_m0, top_m0),
                "M1": (m_m1, top_m1),
                "M2": (m_m2, top_m2),
                "M3": (m_m3, top_m3),
                "M4": (m_m4, top_m4),
            }
            for s_name, (m_d, top_uids) in chunk_map.items():
                m_ndcg10[s_name].append(m_d["ndcg@10"])
                m_ndcg30[s_name].append(m_d["ndcg@30"])
                m_ndcg50[s_name].append(m_d["ndcg@50"])
                m_rec5[s_name].append(m_d["recall@5"])
                m_rec10[s_name].append(m_d["recall@10"])
                m_rec50[s_name].append(m_d["recall@50"])
                m_mrr10[s_name].append(m_d["mrr@10"])
                m_mrr50[s_name].append(m_d["mrr@50"])
                if k_top >= 5:
                    m_top5[s_name].append(top_uids[:, :5])

        month_sys_summary: dict[str, dict[str, float]] = {}
        for s_name in V4_SYSTEMS:
            ndcg_m = np.concatenate(m_ndcg10[s_name]) if m_ndcg10[s_name] else np.empty(0)
            ndcg30_m = np.concatenate(m_ndcg30[s_name]) if m_ndcg30[s_name] else np.empty(0)
            ndcg50_m = np.concatenate(m_ndcg50[s_name]) if m_ndcg50[s_name] else np.empty(0)
            rec5_m = np.concatenate(m_rec5[s_name]) if m_rec5[s_name] else np.empty(0)
            rec10_m = np.concatenate(m_rec10[s_name]) if m_rec10[s_name] else np.empty(0)
            rec50_m = np.concatenate(m_rec50[s_name]) if m_rec50[s_name] else np.empty(0)
            mrr10_m = np.concatenate(m_mrr10[s_name]) if m_mrr10[s_name] else np.empty(0)
            mrr50_m = np.concatenate(m_mrr50[s_name]) if m_mrr50[s_name] else np.empty(0)
            per_sys_batch_lat_ms[s_name].append(m_elapsed_ms[s_name])
            per_sys_query_lat_ms[s_name].append(m_elapsed_ms[s_name] / n_batch_q)
            per_sys_ndcg10[s_name].append(ndcg_m)
            per_sys_ndcg30[s_name].append(ndcg30_m)
            per_sys_ndcg50[s_name].append(ndcg50_m)
            per_sys_rec5[s_name].append(rec5_m)
            per_sys_rec10[s_name].append(rec10_m)
            per_sys_rec50[s_name].append(rec50_m)
            per_sys_mrr10[s_name].append(mrr10_m)
            per_sys_mrr50[s_name].append(mrr50_m)
            if m_top5[s_name]:
                per_sys_top5_uids[s_name].append(np.vstack(m_top5[s_name]))
            month_sys_summary[s_name] = {
                "ndcg_at_10": float(ndcg_m.mean()) if ndcg_m.size else 0.0,
                "ndcg_at_30": float(ndcg30_m.mean()) if ndcg30_m.size else 0.0,
                "ndcg_at_50": float(ndcg50_m.mean()) if ndcg50_m.size else 0.0,
                "recall_at_5": float(rec5_m.mean()) if rec5_m.size else 0.0,
                "recall_at_10": float(rec10_m.mean()) if rec10_m.size else 0.0,
                "recall_at_50": float(rec50_m.mean()) if rec50_m.size else 0.0,
                "mrr_at_10": float(mrr10_m.mean()) if mrr10_m.size else 0.0,
                "mrr_at_50": float(mrr50_m.mean()) if mrr50_m.size else 0.0,
                "batch_latency_ms": float(m_elapsed_ms[s_name]),
            }

        per_month_records.append(
            {
                "month": batch.month,
                "num_queries": int(diag.num_queries),
                "pool_size": int(diag.pool_size),
                "candidate_recall": float(diag.candidate_recall),
                "cold_start_share": float(diag.cold_start_share),
                "systems": month_sys_summary,
            }
        )
        del g_m0, g_m1, g_m2, g_m3, g_m4, bm25_idx
        gc.collect()

    results: dict[str, Any] = {
        "label_mode": "useful",
        "pool": {
            "activity_window_days": base_cfg.candidates.activity_window_days,
            "num_queries": total_q,
            "mean_pool_size": float(np.mean(pool_sizes)) if pool_sizes else 0.0,
            "candidate_recall": (covered_q / total_q) if total_q > 0 else 0.0,
            "cold_start_share": (cold_pos / total_pos) if total_pos > 0 else 0.0,
        },
        "systems": {},
        "per_query": {},
        "per_month": per_month_records,
    }

    mean_pool_n = round(results["pool"]["mean_pool_size"])
    for s_name in V4_SYSTEMS:
        ndcg10 = np.concatenate(per_sys_ndcg10[s_name]) if per_sys_ndcg10[s_name] else np.empty(0)
        ndcg30 = np.concatenate(per_sys_ndcg30[s_name]) if per_sys_ndcg30[s_name] else np.empty(0)
        ndcg50 = np.concatenate(per_sys_ndcg50[s_name]) if per_sys_ndcg50[s_name] else np.empty(0)
        rec5 = np.concatenate(per_sys_rec5[s_name]) if per_sys_rec5[s_name] else np.empty(0)
        rec10 = np.concatenate(per_sys_rec10[s_name]) if per_sys_rec10[s_name] else np.empty(0)
        rec50 = np.concatenate(per_sys_rec50[s_name]) if per_sys_rec50[s_name] else np.empty(0)
        mrr10 = np.concatenate(per_sys_mrr10[s_name]) if per_sys_mrr10[s_name] else np.empty(0)
        mrr50 = np.concatenate(per_sys_mrr50[s_name]) if per_sys_mrr50[s_name] else np.empty(0)
        top5 = (
            np.vstack(per_sys_top5_uids[s_name])
            if per_sys_top5_uids[s_name]
            else np.empty((0, 5), dtype=np.int64)
        )
        top1_share, gini = compute_load_concentration(top5, num_pool_users=max(1, mean_pool_n))
        summary = EvaluationSummary(
            num_queries=int(ndcg10.size),
            ndcg_at_10=float(ndcg10.mean()) if ndcg10.size else 0.0,
            recall_at_5=float(rec5.mean()) if rec5.size else 0.0,
            recall_at_10=float(rec10.mean()) if rec10.size else 0.0,
            mrr_at_10=float(mrr10.mean()) if mrr10.size else 0.0,
            top1pct_slot_share=top1_share,
            gini_top5=gini,
            ndcg_at_30=float(ndcg30.mean()) if ndcg30.size else 0.0,
            ndcg_at_50=float(ndcg50.mean()) if ndcg50.size else 0.0,
            recall_at_50=float(rec50.mean()) if rec50.size else 0.0,
            mrr_at_50=float(mrr50.mean()) if mrr50.size else 0.0,
        )
        results["systems"][s_name] = {
            **asdict(summary),
            "batch_latency_ms": summarize_latency_ms(np.asarray(per_sys_batch_lat_ms[s_name])),
            "per_query_batch_latency_ms": summarize_latency_ms(np.asarray(per_sys_query_lat_ms[s_name])),
        }
        results["per_query"][s_name] = {
            "ndcg@10": ndcg10,
            "ndcg@30": ndcg30,
            "ndcg@50": ndcg50,
            "recall@5": rec5,
            "recall@10": rec10,
            "recall@50": rec50,
            "mrr@10": mrr10,
            "mrr@50": mrr50,
        }

    if include_raw_hits:
        raw_arr = np.concatenate(raw_hits_ndcg10) if raw_hits_ndcg10 else np.empty(0)
        results["raw_hits_diagnostic"] = {
            "num_queries": int(raw_arr.size),
            "ndcg_at_10": float(raw_arr.mean()) if raw_arr.size else 0.0,
            "mean_top10_l2_sq_share_all": (
                float(np.mean([r["top10_l2_sq_share_all"] for r in raw_hits_month_stats]))
                if raw_hits_month_stats
                else 0.0
            ),
            "mean_top10_l2_sq_share_pool": (
                float(np.mean([r["top10_l2_sq_share_pool"] for r in raw_hits_month_stats]))
                if raw_hits_month_stats
                else 0.0
            ),
            "mean_frac_pool_lt_1e6": (
                float(np.mean([r["frac_pool_lt_1e6"] for r in raw_hits_month_stats]))
                if raw_hits_month_stats
                else 0.0
            ),
            "per_month": raw_hits_month_stats,
        }

    return results


def _run_family_tests(
    pairs: list[tuple[str, str, str]],
    per_query: dict[str, dict[str, np.ndarray]],
    cfg: ExperimentConfig,
) -> list[HypothesisTestResult]:
    """Run paired bootstrap/randomization tests with Holm-Bonferroni correction across a family."""
    raw_results: list[HypothesisTestResult] = []
    p_map: dict[str, float] = {}
    for hyp_id, sys_a, sys_b in pairs:
        res = compare_systems_paired(
            hypothesis_id=hyp_id,
            system_a=sys_a,
            system_b=sys_b,
            scores_a=per_query[sys_a]["ndcg@10"],
            scores_b=per_query[sys_b]["ndcg@10"],
            n_bootstrap=cfg.evaluation.bootstrap_samples,
            n_trials=cfg.evaluation.randomization_trials,
            alpha=cfg.evaluation.alpha,
            seed=cfg.evaluation.random_seed,
        )
        raw_results.append(res)
        p_map[hyp_id] = res.raw_p_value

    holm = apply_holm_correction(p_map, alpha=cfg.evaluation.alpha)
    out: list[HypothesisTestResult] = []
    for res in raw_results:
        adj_p, is_sig = holm[res.hypothesis_id]
        out.append(replace(res, holm_p_value=adj_p, significant=is_sig))
    return out


def run_statistical_tests(
    per_query: dict[str, dict[str, np.ndarray]],
    cfg: ExperimentConfig,
    best_eta_m3: float,
    m4_eta: float,
) -> dict[str, list[dict[str, Any]]]:
    """Compute Holm-corrected H1-H4 and core baseline comparisons on test_main."""
    primary = _run_family_tests(
        [
            ("H1", "M1", "M0"),
            ("H2", "M2", "M1"),
            ("H3", "M3", "M2"),
            ("H4", "M4", "M3"),
        ],
        per_query,
        cfg,
    )
    baselines = _run_family_tests(
        [
            ("M4_vs_B3", "M4", "B3"),
            ("M4_vs_B2", "M4", "B2"),
            ("M4_vs_L1", "M4", "L1"),
            ("M4_vs_L2", "M4", "L2"),
            ("M4_vs_M0", "M4", "M0"),
        ],
        per_query,
        cfg,
    )
    diagnostics: list[HypothesisTestResult] = []
    if m4_eta == 0.0 and best_eta_m3 > 0.0:
        diagnostics = _run_family_tests([("H4_vs_M2", "M4", "M2")], per_query, cfg)

    return {
        "primary_h1_h4": [asdict(r) for r in primary],
        "core_baselines": [asdict(r) for r in baselines],
        "diagnostic_parsimony": [asdict(r) for r in diagnostics],
    }


def run_online_benchmark_and_explain(
    jan_batch: MonthlyEvalQueries,
    base_cfg: ExperimentConfig,
    store: PrecomputedStore,
    get_bm25_texts: Callable[[], list[str]],
    selected: dict[str, Any],
    online_benchmark_queries: int = 100,
) -> dict[str, Any]:
    """Measure single-query online M4 latency vs batched M4 and extract a worked 4-term path explanation."""
    best_kappa = float(selected["kappa_multiplier"])
    best_damping = float(selected["damping"])
    best_alpha = float(selected["tag_seed_idf_alpha"])
    m4_eta = float(selected["m4_eta"])
    best_tau_r = selected["question_seed_tau_days"]
    best_gamma = float(selected["seed_gamma"])
    bm25_top_k = int(selected["bm25_top_k"])

    cfg_m4 = _make_v4_cfg(
        base_cfg,
        kappa=best_kappa,
        damping=best_damping,
        idf_alpha=best_alpha,
        uu_mode="competition" if m4_eta > 0.0 else "none",
        eta=m4_eta,
    )
    snap = build_or_load_snapshot(
        month=jan_batch.month,
        config=cfg_m4,
        processed_dir=base_cfg.paths.processed_dir,
        snapshots_dir=base_cfg.paths.snapshots_dir,
        store=store,
        use_cache=True,
    )
    graph = build_or_load_graph_snapshot(
        month=jan_batch.month,
        config=cfg_m4,
        processed_dir=base_cfg.paths.processed_dir,
        snapshots_dir=base_cfg.paths.snapshots_dir,
        store=store,
        snapshot=snap,
        unweighted=False,
        use_cache=True,
    )
    bm25_dir = Path(base_cfg.paths.snapshots_dir) / jan_batch.month / "bm25_index"
    q_texts = None if (bm25_dir / "bm25_meta.json").exists() else get_bm25_texts()
    bm25_idx = build_or_load_bm25_snapshot(
        month=jan_batch.month,
        processed_dir=base_cfg.paths.processed_dir,
        snapshots_dir=base_cfg.paths.snapshots_dir,
        store=store,
        snapshot=snap,
        question_bm25_texts=q_texts,
        use_cache=True,
    )
    pool_idx = build_shared_candidate_pool(
        user_last_answer_day=snap.user_last_answer_day,
        snapshot_day=snap.snapshot_day,
        activity_window_days=base_cfg.candidates.activity_window_days,
    )
    pool_uids = store.user_ids[pool_idx]
    uid_to_pos = {int(uid): pos for pos, uid in enumerate(pool_uids)}
    user_to_pool_pos = np.full(graph.num_users, -1, dtype=np.int64)
    user_to_pool_pos[pool_idx] = np.arange(len(pool_idx), dtype=np.int64)

    n_queries = min(int(online_benchmark_queries), len(jan_batch.question_ids))
    sample_texts = jan_batch.bm25_texts[:n_queries]
    sample_qids = jan_batch.question_ids[:n_queries]
    sample_askers = jan_batch.asker_ids[:n_queries]
    sample_gt = jan_batch.useful_ground_truth[:n_queries]
    pi_alpha = build_query_tag_weights(
        jan_batch.query_tag_matrix[:n_queries],
        snap.expertise.tag_idf,
        uniform=False,
        idf_alpha=best_alpha,
    )

    t_cache0 = time.perf_counter()
    per_tag_cache = build_per_tag_user_ppr_cache(
        p_transpose=graph.p_transpose,
        tag_slice=graph.tag_slice,
        user_slice=graph.user_slice,
        damping=best_damping,
        tol=cfg_m4.graph.ppr_tol,
        max_iter=cfg_m4.graph.ppr_max_iter,
        pool_indices=pool_idx,
        graph=graph,
    )
    cache_build_s = time.perf_counter() - t_cache0

    # Batched reference
    kept_q_idx, kept_q_scores, _, has_q_b, _ = build_answered_bm25_seeds(
        bm25_idx=bm25_idx,
        graph=graph,
        query_texts=sample_texts,
        snapshot_day=snap.snapshot_day,
        question_days=store.question_days,
        top_k=bm25_top_k,
        tau_r=best_tau_r,
    )
    has_t_b = np.asarray(pi_alpha.sum(axis=1)).ravel() > 0.0
    x_tag_b = score_tag_ppr_on_pool(
        pi_matrix=pi_alpha,
        graph=graph,
        pool_indices=pool_idx,
        damping=best_damping,
        tol=cfg_m4.graph.ppr_tol,
        max_iter=cfg_m4.graph.ppr_max_iter,
    )
    x_ret_b, has_q_b2 = score_question_ppr_on_pool(
        retrieved_q_indices=kept_q_idx,
        retrieved_q_scores=kept_q_scores,
        graph=graph,
        pool_indices=pool_idx,
        damping=best_damping,
        tol=cfg_m4.graph.ppr_tol,
        max_iter=cfg_m4.graph.ppr_max_iter,
    )
    batched_m4 = combine_tag_and_question_scores(
        x_tag_b, x_ret_b, has_t_b, has_q_b2, gamma=best_gamma
    )

    # Single-query online benchmark
    answered_mask = np.diff(graph.p_question_to_user.indptr) > 0
    fetch_k = (
        min(max(bm25_top_k * 2, 100), int(bm25_idx.num_docs))
        if bm25_idx.num_docs > 0
        else 0
    )
    retrieval_ms = np.empty(n_queries, dtype=np.float64)
    ppr_ms = np.empty(n_queries, dtype=np.float64)
    total_ms = np.empty(n_queries, dtype=np.float64)
    online_scores = np.empty((n_queries, len(pool_idx)), dtype=np.float64)

    for i in range(n_queries):
        t0 = time.perf_counter()
        if fetch_k > 0:
            raw_i, raw_s = retrieve_bm25_batch(bm25_idx, [sample_texts[i]], top_k=fetch_k)
            q_idxs, q_ws = _filter_and_normalize_bm25_row(
                raw_i[0],
                raw_s[0],
                answered_mask,
                snapshot_day=snap.snapshot_day,
                question_days=store.question_days,
                top_k=bm25_top_k,
                tau_r=best_tau_r,
            )
        else:
            q_idxs, q_ws = [], []
        t1 = time.perf_counter()

        row = pi_alpha.getrow(i)
        has_t = row.nnz > 0 and float(row.data.sum()) > 0.0
        has_pos_q = bool(q_idxs) and (best_gamma > 0.0)
        t_scale = (1.0 - best_gamma) if has_pos_q else 1.0
        q_scale = (best_gamma if has_t else 1.0) if has_pos_q else 0.0

        tag_w = (
            {int(c): float(v) * t_scale for c, v in zip(row.indices, row.data)}
            if t_scale > 0.0
            else {}
        )
        q_w = (
            {int(qi): float(qw) * q_scale for qi, qw in zip(q_idxs, q_ws)}
            if has_pos_q
            else None
        )
        online_scores[i] = compose_online_ppr(
            tag_weights=tag_w,
            question_weights=q_w,
            per_tag_user_ppr=per_tag_cache,
            p_question_to_user=graph.p_question_to_user,
            p_user_to_tag=graph.p_user_to_tag,
            damping=best_damping,
            pool_indices=pool_idx,
            user_to_pool_pos=user_to_pool_pos,
            p_user_to_user=graph.p_user_to_user,
        )
        t2 = time.perf_counter()
        retrieval_ms[i] = (t1 - t0) * 1000.0
        ppr_ms[i] = (t2 - t1) * 1000.0
        total_ms[i] = (t2 - t0) * 1000.0

    del per_tag_cache
    gc.collect()

    max_abs_diff = float(np.max(np.abs(online_scores - batched_m4))) if n_queries > 0 else 0.0

    # Pick a worked example query (prefer Top-1 hit, then Top-3 hit, else query 0)
    explain_payload: dict[str, Any] = {}
    if n_queries > 0 and len(pool_idx) > 0:
        asker_pos = np.asarray(
            [uid_to_pos.get(int(a), -1) if a is not None else -1 for a in sample_askers],
            dtype=np.int64,
        )
        tie_keys = make_tie_break_keys(
            sample_qids, num_pool_users=len(pool_idx), seed=base_cfg.fusion.tie_break_seed
        )
        ranked_pos = rank_candidates_with_tie_break(
            batched_m4, asker_pos, tie_keys, top_k=min(10, len(pool_idx))
        )
        chosen_i = 0
        chosen_hit_rank: int | None = None
        for rank_target in (1, 3):
            for i in range(n_queries):
                gt = sample_gt[i]
                top_uids = pool_uids[ranked_pos[i, :rank_target]]
                if any(int(u) in gt for u in top_uids):
                    chosen_i = i
                    chosen_hit_rank = next(
                        r + 1 for r, u in enumerate(top_uids) if int(u) in gt
                    )
                    break
            if chosen_hit_rank is not None:
                break

        row_c = pi_alpha.getrow(chosen_i)
        raw_tag_w = {int(c): float(v) for c, v in zip(row_c.indices, row_c.data)}
        raw_q_w: dict[int, float] = {}
        for qi, qw in zip(kept_q_idx[chosen_i], kept_q_scores[chosen_i]):
            if int(qi) >= 0 and float(qw) > 0.0:
                raw_q_w[int(qi)] = float(qw)

        decomp = decompose_ppr_paths(
            graph=graph,
            tag_weights=raw_tag_w,
            question_weights=raw_q_w if raw_q_w else None,
            gamma=best_gamma,
            damping=best_damping,
            tol=1e-10,
            max_iter=cfg_m4.graph.ppr_max_iter,
        )
        top1_pool_pos = int(ranked_pos[chosen_i, 0])
        top1_u_idx = int(pool_idx[top1_pool_pos])
        top1_uid = int(store.user_ids[top1_u_idx])

        tot_u = float(decomp["total"][top1_u_idx])
        ret1_u = float(decomp["ret_hop1"][top1_u_idx])
        tag2_u = float(decomp["tag_hop2"][top1_u_idx])
        uu2_u = float(decomp["ret_hop2_uu"][top1_u_idx])
        high_u = float(decomp["higher_hop3plus"][top1_u_idx])

        def _pct(val: float) -> float:
            return (100.0 * val / tot_u) if tot_u > 0.0 else 0.0

        # Identify top contributing retrieved questions and query tags for top1_u_idx
        pqu_col = graph.p_question_to_user[:, top1_u_idx].toarray().ravel()
        top_q_contrib = []
        for qi, qw in raw_q_w.items():
            c_val = best_damping * (1.0 - best_damping) * best_gamma * qw * float(pqu_col[qi])
            if c_val > 0.0:
                top_q_contrib.append(
                    {
                        "question_id": int(store.question_ids[qi]),
                        "seed_weight": float(qw),
                        "p_qu": float(pqu_col[qi]),
                        "hop1_contribution": float(c_val),
                    }
                )
        top_q_contrib.sort(key=lambda x: x["hop1_contribution"], reverse=True)

        p_tqu_u = (graph.p_tag_to_question @ pqu_col)
        top_tag_contrib = []
        for t_i, tw in raw_tag_w.items():
            c_val = best_damping * best_damping * (1.0 - best_gamma if raw_q_w else 1.0) * tw * float(p_tqu_u[t_i])
            top_tag_contrib.append(
                {
                    "tag": store.tags[t_i],
                    "seed_weight": float(tw),
                    "hop2_contribution": float(c_val),
                }
            )
        top_tag_contrib.sort(key=lambda x: x["hop2_contribution"], reverse=True)

        explain_payload = {
            "month": jan_batch.month,
            "query_question_id": int(sample_qids[chosen_i]),
            "query_tags": [store.tags[int(c)] for c in row_c.indices],
            "hit_rank_in_top10": chosen_hit_rank,
            "top1_recommended_user_id": top1_uid,
            "top1_is_ground_truth": top1_uid in sample_gt[chosen_i],
            "top1_ground_truth_relevance": int(sample_gt[chosen_i].get(top1_uid, 0)),
            "batched_m4_score": float(batched_m4[chosen_i, top1_pool_pos]),
            "decomposition": {
                "total": tot_u,
                "ret_hop1": ret1_u,
                "tag_hop2": tag2_u,
                "ret_hop2_uu": uu2_u,
                "higher_hop3plus": high_u,
                "pct_ret_hop1": _pct(ret1_u),
                "pct_tag_hop2": _pct(tag2_u),
                "pct_ret_hop2_uu": _pct(uu2_u),
                "pct_higher_hop3plus": _pct(high_u),
            },
            "top_contributing_tags": top_tag_contrib[:5],
            "top_contributing_retrieved_questions": top_q_contrib[:5],
        }

    del graph, bm25_idx
    gc.collect()

    return {
        "month": jan_batch.month,
        "num_queries": int(n_queries),
        "pool_size": int(len(pool_idx)),
        "per_tag_cache_build_s": float(cache_build_s),
        "online_retrieval_ms": summarize_latency_ms(retrieval_ms),
        "online_ppr_ms": summarize_latency_ms(ppr_ms),
        "online_total_ms": summarize_latency_ms(total_ms),
        "max_abs_diff_online_vs_batched": max_abs_diff,
        "worked_path_explainability": explain_payload,
    }


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_test_csv_exports(
    output_dir: Path,
    test_res: dict[str, Any],
    hypotheses: dict[str, list[dict[str, Any]]],
    segments_res: dict[str, Any],
) -> None:
    """Write summary, hypotheses, segments, and monthly CSV tables for `test_main`."""
    summary_rows = []
    for sys_name in V4_SYSTEMS:
        s = test_res["systems"][sys_name]
        summary_rows.append(
            {
                "system": sys_name,
                "num_queries": s["num_queries"],
                "ndcg_at_10": s["ndcg_at_10"],
                "ndcg_at_30": s["ndcg_at_30"],
                "ndcg_at_50": s["ndcg_at_50"],
                "recall_at_5": s["recall_at_5"],
                "recall_at_10": s["recall_at_10"],
                "recall_at_50": s["recall_at_50"],
                "mrr_at_10": s["mrr_at_10"],
                "mrr_at_50": s["mrr_at_50"],
                "top1pct_slot_share": s["top1pct_slot_share"],
                "gini_top5": s["gini_top5"],
                "batch_latency_mean_ms": s["batch_latency_ms"]["mean_ms"],
                "per_query_latency_mean_ms": s["per_query_batch_latency_ms"]["mean_ms"],
            }
        )
    _write_csv(
        output_dir / "test_main_summary.csv",
        list(summary_rows[0].keys()) if summary_rows else ["system"],
        summary_rows,
    )

    hyp_rows = []
    for family, items in hypotheses.items():
        for item in items:
            hyp_rows.append({"family": family, **item})
    _write_csv(
        output_dir / "test_main_hypotheses.csv",
        [
            "family",
            "hypothesis_id",
            "system_a",
            "system_b",
            "mean_a",
            "mean_b",
            "delta_mean",
            "ci_low",
            "ci_high",
            "raw_p_value",
            "holm_p_value",
            "significant",
        ],
        hyp_rows,
    )

    seg_rows = []
    for field, buckets in segments_res.get("segments", {}).items():
        for bucket, payload in buckets.items():
            for sys_name in V4_SYSTEMS:
                if sys_name not in payload["systems"]:
                    continue
                m = payload["systems"][sys_name]
                seg_rows.append(
                    {
                        "segment_field": field,
                        "bucket": bucket,
                        "num_queries": payload["num_queries"],
                        "share_of_queries": payload["share_of_queries"],
                        "system": sys_name,
                        "ndcg_at_10": m["ndcg@10"],
                        "ndcg_at_30": m["ndcg@30"],
                        "ndcg_at_50": m["ndcg@50"],
                        "recall_at_5": m["recall@5"],
                        "recall_at_10": m["recall@10"],
                        "recall_at_50": m["recall@50"],
                        "mrr_at_10": m["mrr@10"],
                        "mrr_at_50": m["mrr@50"],
                    }
                )
    _write_csv(
        output_dir / "test_main_segments.csv",
        [
            "segment_field",
            "bucket",
            "num_queries",
            "share_of_queries",
            "system",
            "ndcg_at_10",
            "ndcg_at_30",
            "ndcg_at_50",
            "recall_at_5",
            "recall_at_10",
            "recall_at_50",
            "mrr_at_10",
            "mrr_at_50",
        ],
        seg_rows,
    )

    monthly_rows = []
    for rec in test_res["per_month"]:
        for sys_name in V4_SYSTEMS:
            m = rec["systems"][sys_name]
            monthly_rows.append(
                {
                    "month": rec["month"],
                    "num_queries": rec["num_queries"],
                    "pool_size": rec["pool_size"],
                    "candidate_recall": rec["candidate_recall"],
                    "cold_start_share": rec["cold_start_share"],
                    "system": sys_name,
                    "ndcg_at_10": m["ndcg_at_10"],
                    "ndcg_at_30": m["ndcg_at_30"],
                    "ndcg_at_50": m["ndcg_at_50"],
                    "recall_at_5": m["recall@5"] if "recall@5" in m else m["recall_at_5"],
                    "recall_at_10": m["recall_at_10"],
                    "recall_at_50": m["recall_at_50"],
                    "mrr_at_10": m["mrr_at_10"],
                    "mrr_at_50": m["mrr_at_50"],
                    "batch_latency_ms": m["batch_latency_ms"],
                }
            )
    _write_csv(
        output_dir / "test_main_monthly.csv",
        [
            "month",
            "num_queries",
            "pool_size",
            "candidate_recall",
            "cold_start_share",
            "system",
            "ndcg_at_10",
            "ndcg_at_30",
            "ndcg_at_50",
            "recall_at_5",
            "recall_at_10",
            "recall_at_50",
            "mrr_at_10",
            "mrr_at_50",
            "batch_latency_ms",
        ],
        monthly_rows,
    )


def _strip_per_query(res: dict[str, Any]) -> dict[str, Any]:
    """Return a JSON-serializable copy of evaluation results without large per-query arrays."""
    return {k: v for k, v in res.items() if k != "per_query"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run v4 Graph-Centric Link Analysis tuning, evaluation, and online benchmark."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/link_analysis_v4.yaml"),
        help="Path to v4 experiment YAML configuration.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Directory to write JSON/CSV benchmark outputs.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run fast smoke verification (1 month per split, max 64 queries per month).",
    )
    parser.add_argument(
        "--skip-tuning",
        action="store_true",
        help="Skip val_tune hyperparameter sweep and use defaults from YAML.",
    )
    parser.add_argument(
        "--reuse-tuning",
        type=Path,
        default=None,
        help="Reuse previously tuned hyperparameters from a tuning_val_tune.json file.",
    )
    parser.add_argument(
        "--skip-val-check",
        action="store_true",
        help="Skip evaluation on val_check split.",
    )
    parser.add_argument(
        "--skip-online-benchmark",
        action="store_true",
        help="Skip 2022-01 online latency benchmark and path explainability output.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    t_start = time.perf_counter()

    cfg = load_config(args.config)
    v4_cfg = dict(cfg.raw.get("v4", {}) or {})
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading PrecomputedStore from {cfg.paths.processed_dir}...")
    store = PrecomputedStore.load(cfg.paths.processed_dir)
    asker_by_qid = load_asker_by_qid(cfg.paths.processed_dir)

    eval_q_pq = cfg.paths.processed_dir / "eval_queries.parquet"
    labels_pq = cfg.paths.processed_dir / "labels.parquet"

    val_tune_batches = load_eval_queries_by_month(
        eval_q_pq,
        labels_pq,
        store.tag_to_idx,
        cfg.splits.val_tune_start,
        cfg.splits.val_tune_end,
        require_useful=True,
    )
    val_check_batches = load_eval_queries_by_month(
        eval_q_pq,
        labels_pq,
        store.tag_to_idx,
        cfg.splits.val_check_start,
        cfg.splits.val_check_end,
        require_useful=True,
    )
    test_batches = load_eval_queries_by_month(
        eval_q_pq,
        labels_pq,
        store.tag_to_idx,
        cfg.splits.test_main_start,
        cfg.splits.test_main_end,
        require_useful=True,
    )

    if args.smoke:
        smoke_q = 64
        val_tune_batches = [_slice_monthly_batch(val_tune_batches[0], smoke_q)] if val_tune_batches else []
        val_check_batches = [_slice_monthly_batch(val_check_batches[0], smoke_q)] if val_check_batches else []
        test_batches = [_slice_monthly_batch(test_batches[0], smoke_q)] if test_batches else []
        print("[SMOKE MODE] Sliced each split to 1 month and <= 64 queries.")

    bm25_texts_cache: list[str] | None = None

    def get_bm25_texts() -> list[str]:
        nonlocal bm25_texts_cache
        if bm25_texts_cache is None:
            bm25_texts_cache = load_question_bm25_texts(cfg.paths.processed_dir, store)
        return bm25_texts_cache

    if args.reuse_tuning is not None:
        tuning_report = json.loads(Path(args.reuse_tuning).read_text(encoding="utf-8"))
        selected = dict(tuning_report["selected"])
        print(f"Reusing tuned hyperparameters from {args.reuse_tuning}")
    elif args.skip_tuning:
        selected = {
            "kappa_multiplier": float(cfg.graph.kappa_multiplier),
            "damping": float(cfg.graph.damping),
            "tag_seed_idf_alpha": float(cfg.graph.tag_seed_idf_alpha),
            "best_eta_m3": float(cfg.graph.eta),
            "m3_accepted_for_m4": bool(cfg.graph.eta > 0.0),
            "m4_eta": float(cfg.graph.eta),
            "question_seed_tau_days": cfg.retrieval.question_seed_tau_days,
            "seed_gamma": float(cfg.retrieval.seed_gamma),
            "bm25_top_k": int(v4_cfg.get("bm25_top_k", cfg.retrieval.top_k)),
        }
        tuning_report = {
            "skipped_tuning": True,
            "config": config_to_dict(cfg),
            "selected": selected,
        }
    else:
        print("Running staged tuning on val_tune...")
        tuning_report = tune_on_val_tune(
            base_cfg=cfg,
            v4_cfg=v4_cfg,
            store=store,
            val_tune_batches=val_tune_batches,
            get_bm25_texts=get_bm25_texts,
        )
        tuning_report["config"] = config_to_dict(cfg)
        selected = tuning_report["selected"]

    tuning_out_path = output_dir / "tuning_val_tune.json"
    if args.reuse_tuning is None or Path(args.reuse_tuning).resolve() != tuning_out_path.resolve():
        tuning_out_path.write_text(
            json.dumps(tuning_report, indent=2, default=_json_default), encoding="utf-8"
        )
        print(f"Wrote {tuning_out_path}")

    l1_damping = float(v4_cfg.get("l1_damping", 0.85))
    online_n = int(v4_cfg.get("online_benchmark_queries", 100))
    if args.smoke:
        online_n = min(online_n, 32)

    if not args.skip_val_check:
        print("Evaluating 9 systems on val_check...")
        val_check_res = evaluate_v4_systems_on_batches(
            batches=val_check_batches,
            base_cfg=cfg,
            store=store,
            asker_by_qid=asker_by_qid,
            get_bm25_texts=get_bm25_texts,
            selected=selected,
            l1_damping=l1_damping,
            include_raw_hits=False,
        )
        val_check_payload = {
            "split": "val_check",
            "selected": selected,
            **_strip_per_query(val_check_res),
        }
        (output_dir / "val_check_metrics.json").write_text(
            json.dumps(val_check_payload, indent=2, default=_json_default), encoding="utf-8"
        )
        print(f"Wrote {output_dir / 'val_check_metrics.json'}")

    print("Evaluating 9 systems + raw HITS diagnostic on test_main...")
    test_res = evaluate_v4_systems_on_batches(
        batches=test_batches,
        base_cfg=cfg,
        store=store,
        asker_by_qid=asker_by_qid,
        get_bm25_texts=get_bm25_texts,
        selected=selected,
        l1_damping=l1_damping,
        include_raw_hits=True,
    )
    hypotheses = run_statistical_tests(
        per_query=test_res["per_query"],
        cfg=cfg,
        best_eta_m3=float(selected["best_eta_m3"]),
        m4_eta=float(selected["m4_eta"]),
    )
    query_metadata = build_query_segment_metadata(test_batches, store, label_mode="useful")
    segments_res = evaluate_segments(
        per_query_metrics=test_res["per_query"],
        query_metadata=query_metadata,
        segment_fields=("answerer_history_bucket", "tag_frequency_bucket", "answerer_count_bucket"),
    )

    test_payload = {
        "split": "test_main",
        "evaluation_protocol": "second_touch_post_redesign",
        "selected": selected,
        **_strip_per_query(test_res),
        "hypotheses": hypotheses,
        "segments": segments_res,
    }
    (output_dir / "test_main_metrics.json").write_text(
        json.dumps(test_payload, indent=2, default=_json_default), encoding="utf-8"
    )
    _write_test_csv_exports(output_dir, test_res, hypotheses, segments_res)
    print(f"Wrote test_main JSON and CSV outputs to {output_dir}")

    if not args.skip_online_benchmark:
        print("Running online serving latency benchmark & worked path-explainability on 2022-01...")
        online_payload = (
            run_online_benchmark_and_explain(
                jan_batch=test_batches[0],
                base_cfg=cfg,
                store=store,
                get_bm25_texts=get_bm25_texts,
                selected=selected,
                online_benchmark_queries=online_n,
            )
            if test_batches
            else {}
        )
        (output_dir / "online_latency_and_explain.json").write_text(
            json.dumps(online_payload, indent=2, default=_json_default), encoding="utf-8"
        )
        print(f"Wrote {output_dir / 'online_latency_and_explain.json'}")
    print(f"Done in {time.perf_counter() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
