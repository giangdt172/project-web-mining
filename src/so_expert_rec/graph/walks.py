"""Graph walk baselines and path diagnostics: Global PageRank, HITS, HKPR, K-hop, and PPR path decomposition."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import sparse

from so_expert_rec.graph.builder import HeterogeneousGraph
from so_expert_rec.graph.ppr import _block_transposes, _default_ppr_workers


def _nonneg_square_csr(adj_uu: sparse.csr_matrix) -> sparse.csr_matrix:
    """Validate square adjacency matrix and return a non-negative float64 CSR copy."""
    if adj_uu.ndim != 2 or adj_uu.shape[0] != adj_uu.shape[1]:
        raise ValueError(f"adj_uu must be square 2D matrix, got shape {adj_uu.shape}")
    mat = adj_uu.tocsr().astype(np.float64, copy=True)
    mat.sum_duplicates()
    if mat.nnz > 0:
        np.maximum(mat.data, 0.0, out=mat.data)
        mat.eliminate_zeros()
    return mat


def global_pagerank(
    adj_uu: sparse.csr_matrix,
    damping: float = 0.85,
    tol: float = 1e-9,
    max_iter: int = 200,
) -> np.ndarray:
    """Compute query-independent Global PageRank over a user-user interaction graph.

    Row-normalizes positive `adj_uu` to transition matrix `P` and redistributes dangling-node
    mass uniformly so the stationary vector `r` sums to 1.0.
    """
    if not (0.0 <= damping < 1.0):
        raise ValueError(f"damping must be in [0, 1), got {damping}")

    mat = _nonneg_square_csr(adj_uu)
    n = mat.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)

    row_sums = np.asarray(mat.sum(axis=1)).ravel()
    dangling = row_sums == 0.0
    inv_sums = np.zeros(n, dtype=np.float64)
    pos = ~dangling
    inv_sums[pos] = 1.0 / row_sums[pos]
    p_t = (sparse.diags(inv_sums) @ mat).T.tocsr()

    r = np.full(n, 1.0 / n, dtype=np.float64)
    for _ in range(max_iter):
        dangling_mass = float(r[dangling].sum())
        r_next = ((1.0 - damping) + damping * dangling_mass) / n + damping * (p_t @ r)
        diff = float(np.abs(r_next - r).sum())
        r = r_next
        if diff < tol:
            break
    return r


def hits_scores(
    adj_uu: sparse.csr_matrix,
    normalized: bool = True,
    log_damp: bool = True,
    tol: float = 1e-9,
    max_iter: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute HITS `(authority, hub)` vectors on a user-user interaction graph.

    Optionally applies `log1p` edge-weight damping and symmetric degree normalization
    `D_out^{-1/2} A D_in^{-1/2}` before L2-normalized power iteration.
    """
    a_mat = _nonneg_square_csr(adj_uu)
    n = a_mat.shape[0]
    if n == 0 or a_mat.nnz == 0:
        return np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)

    if log_damp:
        a_mat.data = np.log1p(a_mat.data)

    if normalized:
        d_out = np.asarray(a_mat.sum(axis=1)).ravel()
        d_in = np.asarray(a_mat.sum(axis=0)).ravel()
        inv_out = np.zeros(n, dtype=np.float64)
        inv_in = np.zeros(n, dtype=np.float64)
        pos_out = d_out > 0.0
        pos_in = d_in > 0.0
        inv_out[pos_out] = 1.0 / np.sqrt(d_out[pos_out])
        inv_in[pos_in] = 1.0 / np.sqrt(d_in[pos_in])
        a_mat = (sparse.diags(inv_out) @ a_mat @ sparse.diags(inv_in)).tocsr()

    a_t = a_mat.T.tocsr()
    h = np.full(n, 1.0 / np.sqrt(n), dtype=np.float64)
    a_prev = np.zeros(n, dtype=np.float64)
    a = np.zeros(n, dtype=np.float64)

    for _ in range(max_iter):
        a = a_t @ h
        a_norm = float(np.linalg.norm(a))
        if a_norm <= 0.0:
            a.fill(0.0)
            h.fill(0.0)
            break
        a /= a_norm

        h = a_mat @ a
        h_norm = float(np.linalg.norm(h))
        if h_norm <= 0.0:
            h.fill(0.0)
            break
        h /= h_norm

        if float(np.linalg.norm(a - a_prev)) < tol:
            break
        a_prev = a

    return a, h


def _prepare_block_seeds(
    graph: HeterogeneousGraph,
    tag_seed: sparse.csr_matrix | None,
    question_seed: sparse.csr_matrix | None,
) -> tuple[int, sparse.csc_matrix | None, sparse.csc_matrix | None]:
    """Validate optional tag/question seed matrices and return `(n_queries, tag_csc, q_csc)`."""
    if tag_seed is None and question_seed is None:
        raise ValueError("At least one of tag_seed or question_seed must be provided")

    n_queries: int | None = None
    tag_csc: sparse.csc_matrix | None = None
    q_csc: sparse.csc_matrix | None = None

    if tag_seed is not None:
        if tag_seed.shape[1] != graph.num_tags:
            raise ValueError(
                f"tag_seed has {tag_seed.shape[1]} columns, expected num_tags={graph.num_tags}"
            )
        n_queries = tag_seed.shape[0]
        tag_csc = tag_seed.T.tocsc()

    if question_seed is not None:
        if question_seed.shape[1] != graph.num_questions:
            raise ValueError(
                f"question_seed has {question_seed.shape[1]} columns, expected num_questions={graph.num_questions}"
            )
        if n_queries is not None and question_seed.shape[0] != n_queries:
            raise ValueError(
                f"Batch size mismatch: tag_seed has {n_queries} rows, question_seed has {question_seed.shape[0]}"
            )
        n_queries = question_seed.shape[0]
        q_csc = question_seed.T.tocsc()

    assert n_queries is not None
    return n_queries, tag_csc, q_csc


def _step_block(
    ptq_t: sparse.csr_matrix,
    pqu_t: sparse.csr_matrix,
    put_t: sparse.csr_matrix,
    puu_t: sparse.csr_matrix | None,
    t_vec: np.ndarray | None,
    q_vec: np.ndarray | None,
    u_vec: np.ndarray | None,
    scale: float = 1.0,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Advance block state `(t_vec, q_vec, u_vec)` by one step of `scale * P^T`."""
    next_q = ptq_t @ t_vec if t_vec is not None else None
    next_u_q = pqu_t @ q_vec if q_vec is not None else None
    next_u_u = puu_t @ u_vec if (puu_t is not None and u_vec is not None) else None
    if next_u_q is not None and next_u_u is not None:
        next_u: np.ndarray | None = next_u_q + next_u_u
    elif next_u_q is not None:
        next_u = next_u_q
    else:
        next_u = next_u_u
    next_t = put_t @ u_vec if u_vec is not None else None

    if scale != 1.0:
        if next_t is not None:
            next_t *= scale
        if next_q is not None:
            next_q *= scale
        if next_u is not None:
            next_u *= scale

    return next_t, next_q, next_u


def hkpr_on_pool(
    graph: HeterogeneousGraph,
    tag_seed: sparse.csr_matrix | None,
    question_seed: sparse.csr_matrix | None,
    pool_indices: np.ndarray,
    heat_t: float = 2.5,
    tol: float = 1e-7,
    max_iter: int = 40,
    batch_size: int = 64,
    num_workers: int | None = None,
) -> np.ndarray:
    """Compute exact block-iterative Heat-Kernel PageRank on candidate user `pool_indices`.

    Evaluates `x = exp(-t) * sum_{k=0}^K (t^k / k!) * (P^T)^k s`, supporting tag seeds,
    question seeds, or both, with or without `p_user_to_user`.
    """
    if heat_t < 0.0:
        raise ValueError(f"heat_t must be >= 0, got {heat_t}")

    n_queries, tag_csc, q_csc = _prepare_block_seeds(graph, tag_seed, question_seed)
    pool_arr = np.asarray(pool_indices, dtype=np.int64)
    if n_queries == 0 or len(pool_arr) == 0:
        return np.empty((n_queries, len(pool_arr)), dtype=np.float64)
    if heat_t == 0.0 or max_iter <= 0:
        return np.zeros((n_queries, len(pool_arr)), dtype=np.float64)

    ptq_t, pqu_t, put_t, puu_t = _block_transposes(graph)
    chunk = n_queries if (batch_size is None or batch_size <= 0) else min(int(batch_size), n_queries)
    ranges = [(start, min(start + chunk, n_queries)) for start in range(0, n_queries, chunk)]
    workers = _default_ppr_workers() if num_workers is None else max(1, int(num_workers))
    out = np.empty((n_queries, len(pool_arr)), dtype=np.float64)

    def _run_chunk(rng: tuple[int, int]) -> tuple[int, int, np.ndarray]:
        start, end = rng
        width = end - start
        t_vec = (
            tag_csc[:, start:end].toarray().astype(np.float64, copy=False)
            if tag_csc is not None
            else None
        )
        q_vec = (
            q_csc[:, start:end].toarray().astype(np.float64, copy=False)
            if q_csc is not None
            else None
        )
        u_vec: np.ndarray | None = None

        x_u = np.zeros((len(pool_arr), width), dtype=np.float64)
        weight = math.exp(-heat_t)
        cum_weight = weight

        for k in range(1, max_iter + 1):
            weight *= heat_t / float(k)
            cum_weight += weight
            next_t, next_q, next_u = _step_block(
                ptq_t, pqu_t, put_t, puu_t, t_vec, q_vec, u_vec, scale=1.0
            )
            if next_u is not None:
                x_u += weight * next_u[pool_arr, :]
            active_mass = sum(
                float(np.abs(v).sum()) for v in (next_t, next_q, next_u) if v is not None
            )
            if (1.0 - cum_weight) < tol or active_mass == 0.0:
                break
            t_vec, q_vec, u_vec = next_t, next_q, next_u
        return start, end, x_u.T

    if workers > 1 and len(ranges) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(ranges))) as ex:
            for start, end, sub in ex.map(_run_chunk, ranges):
                out[start:end] = sub
    else:
        for rng in ranges:
            start, end, sub = _run_chunk(rng)
            out[start:end] = sub
    return out


def khop_on_pool(
    graph: HeterogeneousGraph,
    tag_seed: sparse.csr_matrix | None,
    question_seed: sparse.csr_matrix | None,
    pool_indices: np.ndarray,
    max_hops: int = 4,
    damping: float = 0.7,
    batch_size: int = 64,
    num_workers: int | None = None,
) -> dict[int, np.ndarray]:
    """Compute cumulative truncated K-hop walks `sum_{j=1}^k d^j (P^T)^j s` for `k=1..max_hops`."""
    if max_hops < 1:
        raise ValueError(f"max_hops must be >= 1, got {max_hops}")
    if not (0.0 <= damping <= 1.0):
        raise ValueError(f"damping must be in [0, 1], got {damping}")

    n_queries, tag_csc, q_csc = _prepare_block_seeds(graph, tag_seed, question_seed)
    pool_arr = np.asarray(pool_indices, dtype=np.int64)
    if n_queries == 0 or len(pool_arr) == 0:
        return {k: np.empty((n_queries, len(pool_arr)), dtype=np.float64) for k in range(1, max_hops + 1)}

    ptq_t, pqu_t, put_t, puu_t = _block_transposes(graph)
    chunk = n_queries if (batch_size is None or batch_size <= 0) else min(int(batch_size), n_queries)
    ranges = [(start, min(start + chunk, n_queries)) for start in range(0, n_queries, chunk)]
    workers = _default_ppr_workers() if num_workers is None else max(1, int(num_workers))
    out = {k: np.empty((n_queries, len(pool_arr)), dtype=np.float64) for k in range(1, max_hops + 1)}

    def _run_chunk(rng: tuple[int, int]) -> tuple[int, int, dict[int, np.ndarray]]:
        start, end = rng
        width = end - start
        t_vec = (
            tag_csc[:, start:end].toarray().astype(np.float64, copy=False)
            if tag_csc is not None
            else None
        )
        q_vec = (
            q_csc[:, start:end].toarray().astype(np.float64, copy=False)
            if q_csc is not None
            else None
        )
        u_vec: np.ndarray | None = None

        cum_u = np.zeros((len(pool_arr), width), dtype=np.float64)
        chunk_res: dict[int, np.ndarray] = {}
        for k in range(1, max_hops + 1):
            next_t, next_q, next_u = _step_block(
                ptq_t, pqu_t, put_t, puu_t, t_vec, q_vec, u_vec, scale=damping
            )
            if next_u is not None:
                cum_u += next_u[pool_arr, :]
            chunk_res[k] = cum_u.T.copy()
            t_vec, q_vec, u_vec = next_t, next_q, next_u
        return start, end, chunk_res

    if workers > 1 and len(ranges) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(ranges))) as ex:
            for start, end, sub in ex.map(_run_chunk, ranges):
                for k in range(1, max_hops + 1):
                    out[k][start:end] = sub[k]
    else:
        for rng in ranges:
            start, end, sub = _run_chunk(rng)
            for k in range(1, max_hops + 1):
                out[k][start:end] = sub[k]
    return out


def decompose_ppr_paths(
    graph: HeterogeneousGraph,
    tag_weights: dict[int, float],
    question_weights: dict[int, float] | None,
    gamma: float,
    damping: float = 0.7,
    tol: float = 1e-9,
    max_iter: int = 100,
) -> dict[str, np.ndarray]:
    """Decompose single-query absorbing PPR into exact 4-term path contributions over all users.

    Returns a dict with keys `"total"`, `"ret_hop1"` (`Q_ret -> U`), `"tag_hop2"` (`T -> Q -> U`),
    `"ret_hop2_uu"` (`Q_ret -> U -> U`), and `"higher_hop3plus"` (`k >= 3`).
    """
    if not (0.0 <= gamma <= 1.0):
        raise ValueError(f"gamma must be in [0, 1], got {gamma}")
    if not (0.0 <= damping < 1.0):
        raise ValueError(f"damping must be in [0, 1), got {damping}")

    t_norm = np.zeros(graph.num_tags, dtype=np.float64)
    for t_idx, w in tag_weights.items():
        idx = int(t_idx)
        if 0 <= idx < graph.num_tags and w > 0.0:
            t_norm[idx] += float(w)
    sum_t = float(t_norm.sum())
    if sum_t > 0.0:
        t_norm /= sum_t

    q_norm = np.zeros(graph.num_questions, dtype=np.float64)
    if question_weights:
        for q_idx, w in question_weights.items():
            idx = int(q_idx)
            if 0 <= idx < graph.num_questions and w > 0.0:
                q_norm[idx] += float(w)
    sum_q = float(q_norm.sum())
    if sum_q > 0.0:
        q_norm /= sum_q

    has_t = sum_t > 0.0
    has_q = (sum_q > 0.0) and (gamma > 0.0)
    tag_scale = (1.0 - float(gamma)) if has_q else 1.0
    q_scale = float(gamma) if (has_q and has_t) else (1.0 if has_q else 0.0)

    t_0 = (1.0 - damping) * tag_scale * t_norm
    q_0 = (1.0 - damping) * q_scale * q_norm

    ret_hop1 = np.zeros(graph.num_users, dtype=np.float64)
    tag_hop2 = np.zeros(graph.num_users, dtype=np.float64)
    ret_hop2_uu = np.zeros(graph.num_users, dtype=np.float64)
    higher_hop3plus = np.zeros(graph.num_users, dtype=np.float64)

    if damping > 0.0 and max_iter >= 1 and (has_t or has_q):
        ptq_t, pqu_t, put_t, puu_t = _block_transposes(graph)

        # Step 1 (k = 1)
        q_1 = damping * (ptq_t @ t_0)
        u_1 = damping * (pqu_t @ q_0)
        ret_hop1 = u_1

        if max_iter >= 2:
            # Step 2 (k = 2)
            tag_hop2 = damping * (pqu_t @ q_1)
            if puu_t is not None:
                ret_hop2_uu = damping * (puu_t @ u_1)

            t_state: np.ndarray | None = damping * (put_t @ u_1)
            q_state: np.ndarray | None = None
            u_state: np.ndarray | None = tag_hop2 + ret_hop2_uu

            for _ in range(3, max_iter + 1):
                total_l1 = sum(
                    float(np.abs(v).sum()) for v in (t_state, q_state, u_state) if v is not None
                )
                if total_l1 < tol:
                    break
                next_t, next_q, next_u = _step_block(
                    ptq_t, pqu_t, put_t, puu_t, t_state, q_state, u_state, scale=damping
                )
                if next_u is not None:
                    higher_hop3plus += next_u
                t_state, q_state, u_state = next_t, next_q, next_u

    total = ret_hop1 + tag_hop2 + ret_hop2_uu + higher_hop3plus
    return {
        "total": total,
        "ret_hop1": ret_hop1,
        "tag_hop2": tag_hop2,
        "ret_hop2_uu": ret_hop2_uu,
        "higher_hop3plus": higher_hop3plus,
    }
