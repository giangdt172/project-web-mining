"""Ranking systems B0–B6 (Section 9.2)."""

from __future__ import annotations

import numpy as np
from scipy import sparse

from so_expert_rec.graph.builder import HeterogeneousGraph
from so_expert_rec.graph.ppr import (
    ppr_batch,
    ppr_one_hop_diagnostic,
    score_question_ppr_on_pool,
    score_tag_ppr_on_pool,
)
from so_expert_rec.models.fusion import fuse_linear, fuse_rrf, normalize_component_scores
from so_expert_rec.retrieval.hybrid import (
    build_restart_matrix_with_text_seeds,
    compute_text_sim_scores,
)


def _sparse_score_on_pool(
    pi_matrix: sparse.csr_matrix,
    tag_user_matrix: sparse.csr_matrix,
    pool_indices: np.ndarray,
) -> np.ndarray:
    """Compute dense `(B, |pool|)` scores from `Pi (B x |T|) @ M (|T| x |pool|)`."""
    if len(pool_indices) == 0:
        return np.empty((pi_matrix.shape[0], 0), dtype=np.float64)
    sub = tag_user_matrix.tocsc()[:, pool_indices].tocsr()
    scores = (pi_matrix @ sub).toarray()
    return np.asarray(scores, dtype=np.float64)


def score_b0_recent_tag_activity(
    pi_matrix: sparse.csr_matrix,
    recent_tag_counts: sparse.csr_matrix,
    pool_indices: np.ndarray,
) -> np.ndarray:
    """B0: Cluster answers in the query's tags in the last window_days (default 90), weighted by pi_t."""
    return _sparse_score_on_pool(pi_matrix, recent_tag_counts, pool_indices)


def score_b1_reputation_proxy(
    user_reputation_proxy: np.ndarray,
    num_queries: int,
    pool_indices: np.ndarray,
) -> np.ndarray:
    """B1: Point-in-time vote-based reputation proxy as of M (cluster posts only)."""
    if len(pool_indices) == 0:
        return np.empty((num_queries, 0), dtype=np.float64)
    pool_rep = np.asarray(user_reputation_proxy[pool_indices], dtype=np.float64)
    return np.broadcast_to(pool_rep[None, :], (num_queries, len(pool_indices))).copy()


def score_b2_decayed_activity(
    pi_matrix: sparse.csr_matrix,
    n_tau_matrix: sparse.csr_matrix,
    pool_indices: np.ndarray,
) -> np.ndarray:
    """B2: sum_t pi_t * n_tau(u, t) — decayed activity without quality (H1 comparator)."""
    return _sparse_score_on_pool(pi_matrix, n_tau_matrix, pool_indices)


def score_b3_quality_expertise(
    pi_matrix: sparse.csr_matrix,
    expertise_matrix: sparse.csr_matrix,
    pool_indices: np.ndarray,
) -> np.ndarray:
    """B3: sum_t pi_t * E(u, t) using E_sum or E_prod (H1, H2 comparator)."""
    return _sparse_score_on_pool(pi_matrix, expertise_matrix, pool_indices)


def score_b4_ppr(
    pi_matrix: sparse.csr_matrix,
    graph: HeterogeneousGraph,
    pool_indices: np.ndarray,
    damping: float = 0.5,
    tol: float = 1e-7,
    max_iter: int = 100,
    batch_size: int | None = 64,
) -> np.ndarray:
    """B4 / B4w: Absorbing batched PPR with tag restart `pi_t` over the shared candidate pool."""
    return score_tag_ppr_on_pool(
        pi_matrix=pi_matrix,
        graph=graph,
        pool_indices=pool_indices,
        damping=damping,
        tol=tol,
        max_iter=max_iter,
        batch_size=batch_size,
    )


def score_b4_one_hop(
    pi_matrix: sparse.csr_matrix,
    graph: HeterogeneousGraph,
    pool_indices: np.ndarray,
) -> np.ndarray:
    """One-hop diagnostic `PPR_1(u) = sum_t pi_t sum_q P(t, q) P(q, u)` on the shared candidate pool."""
    if len(pool_indices) == 0:
        return np.empty((pi_matrix.shape[0], 0), dtype=np.float64)
    full = ppr_one_hop_diagnostic(pi_matrix, graph.p_tag_to_question, graph.p_question_to_user)
    return np.asarray(full.tocsc()[:, pool_indices].toarray(), dtype=np.float64)


def score_b5_fusion(
    b3_scores: np.ndarray,
    b4w_scores: np.ndarray,
    method: str = "linear",
    weights: dict[str, float] | None = None,
    rrf_k: int = 60,
    tie_break_keys: np.ndarray | None = None,
) -> np.ndarray:
    """B5: Fusion of B3 (expertise table) + B4w (quality-weighted PPR) (H2, H4 comparator)."""
    if method == "rrf":
        return fuse_rrf(
            {"expertise": b3_scores, "ppr": b4w_scores},
            rrf_k=rrf_k,
            tie_break_keys=tie_break_keys,
        )
    if method == "linear":
        w = weights or {"expertise": 0.5, "ppr": 0.5}
        w_exp = float(w.get("expertise", 0.5))
        w_ppr = float(w.get("ppr", 0.5))
        denom = w_exp + w_ppr
        if denom > 0.0:
            w_exp, w_ppr = w_exp / denom, w_ppr / denom
        norm_exp = normalize_component_scores(b3_scores)
        norm_ppr = normalize_component_scores(b4w_scores)
        return fuse_linear(
            {"expertise": norm_exp, "ppr": norm_ppr},
            {"expertise": w_exp, "ppr": w_ppr},
        )
    raise ValueError(f"Unsupported B5 fusion method: {method!r} (expected 'rrf' or 'linear')")


def score_b6_ppr_with_text(
    pi_matrix: sparse.csr_matrix,
    retrieved_q_indices: np.ndarray,
    retrieved_q_scores: np.ndarray,
    graph: HeterogeneousGraph,
    pool_indices: np.ndarray,
    gamma: float = 0.4,
    damping: float = 0.5,
    tol: float = 1e-7,
    max_iter: int = 100,
    batch_size: int | None = 64,
) -> np.ndarray:
    """Absorbing batched PPR with mixed `(1 - gamma) * tags + gamma * retrieved_questions` seeds."""
    if not (0.0 <= gamma <= 1.0):
        raise ValueError(f"gamma must be in [0, 1], got {gamma}")

    n_queries = pi_matrix.shape[0]
    if n_queries == 0 or len(pool_indices) == 0:
        return np.empty((n_queries, len(pool_indices)), dtype=np.float64)

    if gamma == 0.0:
        return score_tag_ppr_on_pool(
            pi_matrix=pi_matrix,
            graph=graph,
            pool_indices=pool_indices,
            damping=damping,
            tol=tol,
            max_iter=max_iter,
            batch_size=batch_size,
        )

    if graph.p_user_to_user is None:
        # Exact linearity on 3-partite T->Q->U->T graph: x((1-g)*s_T + g*s_Q) = (1-g)*x(s_T) + g*x(s_Q)
        x_q, has_q = score_question_ppr_on_pool(
            retrieved_q_indices=retrieved_q_indices,
            retrieved_q_scores=retrieved_q_scores,
            graph=graph,
            pool_indices=pool_indices,
            damping=damping,
            tol=tol,
            max_iter=max_iter,
            batch_size=batch_size,
        )
        pi_row_sums = np.asarray(pi_matrix.sum(axis=1)).ravel()
        has_t = pi_row_sums > 0.0
        tag_scale = np.where(has_q, 1.0 - float(gamma), 1.0)
        q_scale = np.where(has_q, np.where(has_t, float(gamma), 1.0), 0.0)
        if np.any(has_t & (tag_scale > 0.0)):
            x_tag = score_tag_ppr_on_pool(
                pi_matrix=pi_matrix,
                graph=graph,
                pool_indices=pool_indices,
                damping=damping,
                tol=tol,
                max_iter=max_iter,
                batch_size=batch_size,
            )
            return np.ascontiguousarray(
                tag_scale[:, None] * x_tag + q_scale[:, None] * x_q, dtype=np.float64
            )
        return np.ascontiguousarray(q_scale[:, None] * x_q, dtype=np.float64)

    restart = build_restart_matrix_with_text_seeds(
        pi_matrix=pi_matrix,
        retrieved_q_indices=retrieved_q_indices,
        retrieved_q_scores=retrieved_q_scores,
        tag_offset=graph.tag_offset,
        question_offset=graph.question_offset,
        num_nodes=graph.num_nodes,
        gamma=gamma,
    )
    pool_nodes = graph.user_offset + np.asarray(pool_indices, dtype=np.int64)
    x_pool = ppr_batch(
        p_transpose=graph.p_transpose,
        restart_matrix=restart,
        damping=damping,
        tol=tol,
        max_iter=max_iter,
        batch_size=batch_size,
        row_indices=pool_nodes,
    )
    return np.ascontiguousarray(x_pool.T, dtype=np.float64)


def score_b6_one_hop_with_text(
    pi_matrix: sparse.csr_matrix,
    retrieved_q_indices: np.ndarray,
    retrieved_q_scores: np.ndarray,
    graph: HeterogeneousGraph,
    pool_indices: np.ndarray,
    gamma: float = 0.4,
) -> np.ndarray:
    """One-hop diagnostic counterpart of question-seeded PPR for the `one_hop_ppr` ablation.

    Combines `(1 - gamma) * (Pi @ P_TQ @ P_QU) + gamma * (Q_seed @ P_QU)` with the same
    mass-preserving zero-tag / zero-retrieval fallbacks as `build_restart_matrix_with_text_seeds`.
    """
    n_queries = pi_matrix.shape[0]
    if n_queries == 0 or len(pool_indices) == 0:
        return np.empty((n_queries, len(pool_indices)), dtype=np.float64)

    gamma_f = float(gamma)
    p_qu_pool = graph.p_question_to_user.tocsc()[:, pool_indices].tocsr()
    tag_1hop = np.asarray((pi_matrix @ graph.p_tag_to_question @ p_qu_pool).toarray(), dtype=np.float64)

    r_idx = np.asarray(retrieved_q_indices, dtype=np.int64)
    r_sc = np.asarray(retrieved_q_scores, dtype=np.float64)
    n_q = graph.num_questions

    q_rows: list[int] = []
    q_cols: list[int] = []
    q_vals: list[float] = []
    has_q = np.zeros(n_queries, dtype=bool)
    for i in range(n_queries):
        mask = (r_idx[i] >= 0) & (r_idx[i] < n_q) & (r_sc[i] > 0.0)
        if np.any(mask) and gamma_f > 0.0:
            vals = r_sc[i, mask]
            total = float(vals.sum())
            if total > 0.0:
                has_q[i] = True
                for col, v in zip(r_idx[i, mask], vals / total):
                    q_rows.append(i)
                    q_cols.append(int(col))
                    q_vals.append(float(v))

    q_seed_mat = sparse.csr_matrix(
        (np.asarray(q_vals, dtype=np.float64), (q_rows, q_cols)),
        shape=(n_queries, n_q),
    )
    q_1hop = np.asarray((q_seed_mat @ p_qu_pool).toarray(), dtype=np.float64)

    tag_sums = np.asarray(pi_matrix.sum(axis=1)).ravel()
    has_t = tag_sums > 0.0

    t_scale = np.where(has_q, 1.0 - gamma_f, 1.0)[:, None]
    q_scale = np.where(has_q, np.where(has_t, gamma_f, 1.0), 0.0)[:, None]
    return np.ascontiguousarray(t_scale * tag_1hop + q_scale * q_1hop, dtype=np.float64)


def score_b6_text_sim(
    retrieved_q_indices: np.ndarray,
    retrieved_q_scores: np.ndarray,
    question_user_qtau: sparse.csr_matrix,
    pool_indices: np.ndarray,
) -> np.ndarray:
    """Compute dense `(B, |pool|)` TextSim scores for retrieved historical questions (Section 6)."""
    n_queries = retrieved_q_indices.shape[0]
    if n_queries == 0 or len(pool_indices) == 0:
        return np.empty((n_queries, len(pool_indices)), dtype=np.float64)
    full = compute_text_sim_scores(retrieved_q_indices, retrieved_q_scores, question_user_qtau)
    return np.asarray(full.tocsc()[:, pool_indices].toarray(), dtype=np.float64)


def score_b6_fusion(
    b3_scores: np.ndarray,
    ppr_text_scores: np.ndarray,
    text_sim_scores: np.ndarray,
    method: str = "linear",
    weights: dict[str, float] | None = None,
    rrf_k: int = 60,
    tie_break_keys: np.ndarray | None = None,
) -> np.ndarray:
    """B6: Fusion of B3 (expertise) + question-seeded PPR + TextSim (H4)."""
    if method == "rrf":
        return fuse_rrf(
            {"expertise": b3_scores, "ppr": ppr_text_scores, "text_sim": text_sim_scores},
            rrf_k=rrf_k,
            tie_break_keys=tie_break_keys,
        )
    if method == "linear":
        w = weights or {"expertise": 0.5, "ppr": 0.3, "text_sim": 0.2}
        w_exp = float(w.get("expertise", 0.5))
        w_ppr = float(w.get("ppr", 0.3))
        w_txt = float(w.get("text_sim", 0.2))
        denom = w_exp + w_ppr + w_txt
        if denom > 0.0:
            w_exp, w_ppr, w_txt = w_exp / denom, w_ppr / denom, w_txt / denom
        return fuse_linear(
            {
                "expertise": normalize_component_scores(b3_scores),
                "ppr": normalize_component_scores(ppr_text_scores),
                "text_sim": normalize_component_scores(text_sim_scores),
            },
            {"expertise": w_exp, "ppr": w_ppr, "text_sim": w_txt},
        )
    raise ValueError(f"Unsupported B6 fusion method: {method!r} (expected 'rrf' or 'linear')")
