"""Absorbing batched Personalized PageRank, one-hop diagnostic, and online tag cache (Section 5.2)."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import sparse

from so_expert_rec.graph.builder import HeterogeneousGraph


def _default_ppr_workers() -> int:
    """Choose thread count for GIL-releasing SciPy CSR SpMM PPR chunks."""
    cpu = os.cpu_count() or 1
    env = os.environ.get("SO_PPR_WORKERS") or os.environ.get("OMP_NUM_THREADS")
    if env is not None:
        try:
            val = int(env)
            if val >= 1:
                return min(val, cpu)
        except ValueError:
            pass
    return min(4, cpu)


def _ppr_batch_chunk(
    p_transpose: sparse.csr_matrix,
    s_chunk: np.ndarray,
    damping: float,
    tol: float,
    max_iter: int,
    inplace_s: bool = False,
) -> np.ndarray:
    """Run Neumann-series absorbing PPR on one dense chunk `s_chunk` of shape `(N, B_c)`."""
    if inplace_s:
        s_chunk *= 1.0 - damping
        term = s_chunk
    else:
        term = (1.0 - damping) * s_chunk
    x = term.copy()
    if term.size == 0 or damping <= 0.0:
        return x
    for _ in range(max_iter):
        term = p_transpose @ term
        term *= damping
        x += term
        max_mass = float(term.sum(axis=0).max()) if term.ndim == 2 else float(term.sum())
        if max_mass < tol:
            break
    return x


def ppr_batch(
    p_transpose: sparse.csr_matrix,
    restart_matrix: np.ndarray | sparse.spmatrix,
    damping: float = 0.5,
    tol: float = 1e-7,
    max_iter: int = 100,
    batch_size: int | None = 64,
    row_indices: np.ndarray | None = None,
    num_workers: int | None = None,
) -> np.ndarray:
    """Solve absorbing PPR `x = (1 - d) * sum_k (d * P^T)^k s` for a batch of restart columns `S`.

    Args:
        p_transpose: CSR transpose of sub-stochastic transition matrix `P`, shape `(N, N)`.
        restart_matrix: Restart matrix `S` of shape `(N, B)` or vector `(N,)`; each column sums to 1.
        damping: Damping factor `d` (default `0.5` for 3-cycle `T->Q->U->T` graph).
        tol: L1 stopping tolerance on the largest column mass in the current Neumann term.
        max_iter: Maximum power-iteration steps.
        batch_size: Optional max columns processed simultaneously to keep peak memory bounded.
        row_indices: Optional 1D node indices to extract per chunk, avoiding materializing `(N, B)`.
        num_workers: Optional thread count for parallelizing chunks (SciPy CSR SpMM releases the GIL).

    Returns:
        Dense matrix `X` of shape `(N, B)` (or `(len(row_indices), B)` if `row_indices` is set,
        or `(N,)` / `(len(row_indices),)` if 1D input) with absorbing PPR scores.
    """
    if not (0.0 <= damping < 1.0):
        raise ValueError(f"damping must be in [0, 1), got {damping}")

    rows_arr = None if row_indices is None else np.asarray(row_indices, dtype=np.int64)
    workers = _default_ppr_workers() if num_workers is None else max(1, int(num_workers))

    if sparse.issparse(restart_matrix):
        n_nodes, n_cols = restart_matrix.shape
        out_rows = n_nodes if rows_arr is None else len(rows_arr)
        if n_cols == 0 or out_rows == 0:
            return np.empty((out_rows, n_cols), dtype=np.float64)
        s_csc = restart_matrix.tocsc()
        chunk = n_cols if (batch_size is None or batch_size <= 0) else min(int(batch_size), n_cols)
        ranges = [(start, min(start + chunk, n_cols)) for start in range(0, n_cols, chunk)]
        out = np.empty((out_rows, n_cols), dtype=np.float64)

        def _run_sparse_chunk(rng: tuple[int, int]) -> tuple[int, int, np.ndarray]:
            start, end = rng
            s_dense = s_csc[:, start:end].toarray().astype(np.float64, copy=False)
            x_chunk = _ppr_batch_chunk(
                p_transpose, s_dense, damping, tol, max_iter, inplace_s=True
            )
            return start, end, (x_chunk if rows_arr is None else x_chunk[rows_arr, :])

        if workers > 1 and len(ranges) > 1:
            with ThreadPoolExecutor(max_workers=min(workers, len(ranges))) as ex:
                for start, end, sub in ex.map(_run_sparse_chunk, ranges):
                    out[:, start:end] = sub
        else:
            for rng in ranges:
                start, end, sub = _run_sparse_chunk(rng)
                out[:, start:end] = sub
        return out

    s_arr = np.asarray(restart_matrix, dtype=np.float64)
    if s_arr.ndim == 1:
        x_vec = _ppr_batch_chunk(p_transpose, s_arr, damping, tol, max_iter)
        return x_vec if rows_arr is None else x_vec[rows_arr]
    if s_arr.ndim != 2:
        raise ValueError(f"restart_matrix must be 1D or 2D, got shape {s_arr.shape}")

    n_nodes, n_cols = s_arr.shape
    out_rows = n_nodes if rows_arr is None else len(rows_arr)
    if n_cols == 0 or out_rows == 0:
        return np.empty((out_rows, n_cols), dtype=np.float64)
    if batch_size is None or batch_size <= 0 or n_cols <= batch_size:
        x_full = _ppr_batch_chunk(p_transpose, s_arr, damping, tol, max_iter)
        return x_full if rows_arr is None else x_full[rows_arr, :]

    chunk = int(batch_size)
    ranges = [(start, min(start + chunk, n_cols)) for start in range(0, n_cols, chunk)]
    out = np.empty((out_rows, n_cols), dtype=np.float64)

    def _run_dense_chunk(rng: tuple[int, int]) -> tuple[int, int, np.ndarray]:
        start, end = rng
        x_chunk = _ppr_batch_chunk(p_transpose, s_arr[:, start:end], damping, tol, max_iter)
        return start, end, (x_chunk if rows_arr is None else x_chunk[rows_arr, :])

    if workers > 1 and len(ranges) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(ranges))) as ex:
            for start, end, sub in ex.map(_run_dense_chunk, ranges):
                out[:, start:end] = sub
    else:
        for rng in ranges:
            start, end, sub = _run_dense_chunk(rng)
            out[:, start:end] = sub
    return out


def _ppr_3partite_block_chunk(
    ptq_t: sparse.csr_matrix,
    pqu_t: sparse.csr_matrix,
    put_t: sparse.csr_matrix,
    seed_dense: np.ndarray,
    start_block: str,
    pool_indices: np.ndarray | None,
    damping: float,
    tol: float,
    max_iter: int,
) -> np.ndarray:
    """Exact 3-partite block Neumann PPR on `T -> Q -> U -> T` (no `U -> U` edges).

    Skips the 2 zero blocks per iteration and accumulates only user rows (`pool_indices` or all users),
    cutting FLOPs by ~3x and DRAM traffic by ~4x while matching full-graph `_ppr_batch_chunk` exactly.
    """
    n_users = pqu_t.shape[0]
    out_rows = n_users if pool_indices is None else len(pool_indices)
    width = seed_dense.shape[1]
    x_u = np.zeros((out_rows, width), dtype=np.float64)
    if seed_dense.size == 0 or out_rows == 0 or damping <= 0.0:
        return x_u

    seed_dense *= 1.0 - damping
    step = 0
    if start_block == "tag":
        t_vec = seed_dense
        while step < max_iter:
            q_vec = ptq_t @ t_vec
            q_vec *= damping
            step += 1
            if float(q_vec.sum(axis=0).max()) < tol or step >= max_iter:
                break
            u_vec = pqu_t @ q_vec
            u_vec *= damping
            x_u += u_vec if pool_indices is None else u_vec[pool_indices, :]
            step += 1
            if float(u_vec.sum(axis=0).max()) < tol or step >= max_iter:
                break
            t_vec = put_t @ u_vec
            t_vec *= damping
            step += 1
            if float(t_vec.sum(axis=0).max()) < tol:
                break
        return x_u

    if start_block == "question":
        q_vec = seed_dense
        while step < max_iter:
            u_vec = pqu_t @ q_vec
            u_vec *= damping
            x_u += u_vec if pool_indices is None else u_vec[pool_indices, :]
            step += 1
            if float(u_vec.sum(axis=0).max()) < tol or step >= max_iter:
                break
            t_vec = put_t @ u_vec
            t_vec *= damping
            step += 1
            if float(t_vec.sum(axis=0).max()) < tol or step >= max_iter:
                break
            q_vec = ptq_t @ t_vec
            q_vec *= damping
            step += 1
            if float(q_vec.sum(axis=0).max()) < tol:
                break
        return x_u

    raise ValueError(f"Unsupported start_block={start_block!r} (expected 'tag' or 'question')")


def _ppr_hetero_block_chunk(
    ptq_t: sparse.csr_matrix,
    pqu_t: sparse.csr_matrix,
    put_t: sparse.csr_matrix,
    puu_t: sparse.csr_matrix | None,
    seed_dense: np.ndarray,
    start_block: str,
    pool_indices: np.ndarray | None,
    damping: float,
    tol: float,
    max_iter: int,
) -> np.ndarray:
    """Exact block-iterative absorbing PPR supporting optional `U -> U` transitions.

    Avoids touching zero blocks in full `N x N` `P^T` while matching full-graph `_ppr_batch_chunk`
    exactly when `puu_t is not None` (or `None`).
    """
    n_users = pqu_t.shape[0]
    out_rows = n_users if pool_indices is None else len(pool_indices)
    width = seed_dense.shape[1]
    x_u = np.zeros((out_rows, width), dtype=np.float64)
    if seed_dense.size == 0 or out_rows == 0 or damping <= 0.0:
        return x_u

    seed_scaled = (1.0 - damping) * seed_dense
    if start_block == "tag":
        t_vec: np.ndarray | None = seed_scaled
        q_vec: np.ndarray | None = None
        u_vec: np.ndarray | None = None
    elif start_block == "question":
        t_vec = None
        q_vec = seed_scaled
        u_vec = None
    else:
        raise ValueError(f"Unsupported start_block={start_block!r} (expected 'tag' or 'question')")

    for _ in range(max_iter):
        next_q = (ptq_t @ t_vec) * damping if t_vec is not None else None
        next_u_q = (pqu_t @ q_vec) * damping if q_vec is not None else None
        next_u_u = (puu_t @ u_vec) * damping if (puu_t is not None and u_vec is not None) else None
        if next_u_q is not None and next_u_u is not None:
            next_u: np.ndarray | None = next_u_q + next_u_u
        elif next_u_q is not None:
            next_u = next_u_q
        else:
            next_u = next_u_u
        next_t = (put_t @ u_vec) * damping if u_vec is not None else None
        if next_u is not None:
            x_u += next_u if pool_indices is None else next_u[pool_indices, :]
        active = [v.sum(axis=0) for v in (next_t, next_q, next_u) if v is not None]
        if not active:
            break
        tot = active[0].copy()
        for v in active[1:]:
            tot += v
        if float(tot.max()) < tol:
            break
        t_vec, q_vec, u_vec = next_t, next_q, next_u
    return x_u


def _block_transposes(
    graph: HeterogeneousGraph,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix | None]:
    """Extract transposed CSR block transition matrices `(ptq_t, pqu_t, put_t, puu_t)`."""
    return (
        graph.p_tag_to_question.T.tocsr(),
        graph.p_question_to_user.T.tocsr(),
        graph.p_user_to_tag.T.tocsr(),
        graph.p_user_to_user.T.tocsr() if graph.p_user_to_user is not None else None,
    )


def ppr_one_hop_diagnostic(
    pi_matrix: sparse.csr_matrix,
    p_tag_to_question: sparse.csr_matrix,
    p_question_to_user: sparse.csr_matrix,
) -> sparse.csr_matrix:
    """Compute one-hop diagnostic `PPR_1(u) = sum_t pi_t sum_q P(t, q) P(q, u)` (Section 5.2)."""
    if pi_matrix.shape[0] == 0:
        return sparse.csr_matrix((0, p_question_to_user.shape[1]), dtype=np.float64)
    # Multiply along the smaller leading dimension first
    if pi_matrix.shape[0] <= p_tag_to_question.shape[0]:
        res = (pi_matrix @ p_tag_to_question) @ p_question_to_user
    else:
        res = pi_matrix @ (p_tag_to_question @ p_question_to_user)
    return res.tocsr().astype(np.float64, copy=False)


def build_per_tag_user_ppr_cache(
    p_transpose: sparse.csr_matrix,
    tag_slice: slice,
    user_slice: slice,
    damping: float = 0.5,
    tol: float = 1e-7,
    max_iter: int = 100,
    batch_size: int = 64,
    pool_indices: np.ndarray | None = None,
    graph: HeterogeneousGraph | None = None,
    num_workers: int | None = None,
) -> np.ndarray:
    """Precompute user entries of per-tag PPR vectors `x_t` for exact online composition (Section 5.2).

    When `pool_indices` is provided, only columns for users in `pool_indices` are retained,
    returning shape `(|T|, |pool|)` instead of `(|T|, |U|)` to keep memory bounded on large graphs.
    When `graph` is provided, uses exact block iteration (`_ppr_3partite_block_chunk` when
    `p_user_to_user is None`, `_ppr_hetero_block_chunk` otherwise).

    Returns:
        Dense matrix of shape `(|T|, |U|)` (or `(|T|, |pool|)`) where row `t` is `x_t[users]`.
    """
    if not (0.0 <= damping < 1.0):
        raise ValueError(f"damping must be in [0, 1), got {damping}")

    n_nodes = p_transpose.shape[0]
    t_start, t_stop, _ = tag_slice.indices(n_nodes)
    u_start, u_stop, _ = user_slice.indices(n_nodes)
    num_tags = t_stop - t_start
    num_users = u_stop - u_start
    pool_arr = None if pool_indices is None else np.asarray(pool_indices, dtype=np.int64)
    out_width = num_users if pool_arr is None else len(pool_arr)
    if num_tags == 0 or out_width == 0:
        return np.zeros((num_tags, out_width), dtype=np.float64)

    cache = np.zeros((num_tags, out_width), dtype=np.float64)
    # Tags with zero outgoing transitions in P (zero column nnz in P^T) have 0 PPR mass on users.
    col_nnz = np.bincount(p_transpose.indices, minlength=n_nodes)
    active_tags = np.flatnonzero(col_nnz[t_start:t_stop] > 0)
    if active_tags.size == 0:
        return cache

    chunk = max(1, int(batch_size))
    batches = [active_tags[start : start + chunk] for start in range(0, len(active_tags), chunk)]
    workers = _default_ppr_workers() if num_workers is None else max(1, int(num_workers))

    if graph is not None:
        ptq_t, pqu_t, put_t, puu_t = _block_transposes(graph)

        def _run_block(batch_tags: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            width = len(batch_tags)
            t_seed = np.zeros((num_tags, width), dtype=np.float64)
            t_seed[batch_tags, np.arange(width)] = 1.0
            if puu_t is None:
                x_u = _ppr_3partite_block_chunk(
                    ptq_t, pqu_t, put_t, t_seed, "tag", pool_arr, damping, tol, max_iter
                )
            else:
                x_u = _ppr_hetero_block_chunk(
                    ptq_t, pqu_t, put_t, puu_t, t_seed, "tag", pool_arr, damping, tol, max_iter
                )
            return batch_tags, x_u.T

        if workers > 1 and len(batches) > 1:
            with ThreadPoolExecutor(max_workers=min(workers, len(batches))) as ex:
                for b_tags, sub in ex.map(_run_block, batches):
                    cache[b_tags] = sub
        else:
            for b_tags in batches:
                _, sub = _run_block(b_tags)
                cache[b_tags] = sub
        return cache

    out_rows = None if pool_arr is None else (u_start + pool_arr)

    def _run_full(batch_tags: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        width = len(batch_tags)
        s_chunk = np.zeros((n_nodes, width), dtype=np.float64)
        s_chunk[t_start + batch_tags, np.arange(width)] = 1.0
        x_chunk = _ppr_batch_chunk(
            p_transpose, s_chunk, damping, tol, max_iter, inplace_s=True
        )
        sub = x_chunk[user_slice, :].T if out_rows is None else x_chunk[out_rows, :].T
        return batch_tags, sub

    if workers > 1 and len(batches) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(batches))) as ex:
            for b_tags, sub in ex.map(_run_full, batches):
                cache[b_tags] = sub
    else:
        for b_tags in batches:
            _, sub = _run_full(b_tags)
            cache[b_tags] = sub
    return cache


def compose_online_ppr(
    tag_weights: dict[int, float],
    question_weights: dict[int, float] | None,
    per_tag_user_ppr: np.ndarray,
    p_question_to_user: sparse.csr_matrix,
    p_user_to_tag: sparse.csr_matrix,
    damping: float = 0.5,
    pool_indices: np.ndarray | None = None,
    user_to_pool_pos: np.ndarray | None = None,
    p_user_to_user: sparse.csr_matrix | None = None,
    uu_tol: float = 1e-12,
    uu_max_iter: int = 50,
) -> np.ndarray:
    """Compose exact query user PPR scores from cached per-tag vectors via linearity (Section 5.2).

    Uses the exact 3-cycle identities for user entries (where `e_q[U] = 0`):
        x_tags[U] = sum_t pi_t * x_t[U]
        x_u[U]    = (1 - d) * e_u[U] + d * sum_t P(u, t) * x_t[U]
        x_q[U]    = d * sum_u P(q, u) * x_u[U]
                  = d * (1 - d) * P(q, .) + d^2 * (P(q, .) @ P_UT) @ per_tag_user_ppr

    When `p_user_to_user` is provided, propagates `u_mass` through `sum_{m>=0} (d * P_UU)^m`
    before applying the direct user and return-to-tag terms (`p_user_to_tag` and
    `p_user_to_user` already encode per-user normalization).

    When `pool_indices` is provided, `per_tag_user_ppr` must have shape `(|T|, |pool|)` (as built
    with `build_per_tag_user_ppr_cache(..., pool_indices=pool_indices)`), and scores are returned
    directly over `pool_indices`.
    """
    num_tags, out_width = per_tag_user_ppr.shape
    scores = np.zeros(out_width, dtype=np.float64)

    # 1. Tag restart contribution: sum_t alpha_t * x_t[U]
    if tag_weights:
        t_indices: list[int] = []
        t_vals: list[float] = []
        for t_idx, w in tag_weights.items():
            if 0 <= int(t_idx) < num_tags and w != 0.0:
                t_indices.append(int(t_idx))
                t_vals.append(float(w))
        if t_indices:
            w_vec = np.asarray(t_vals, dtype=np.float64)
            scores += w_vec @ per_tag_user_ppr[t_indices]

    # 2. Optional question-seed contribution: sum_q beta_q * x_q[U]
    if question_weights and damping > 0.0:
        num_questions = p_question_to_user.shape[0]
        q_indices: list[int] = []
        q_vals: list[float] = []
        for q_idx, w in question_weights.items():
            if 0 <= int(q_idx) < num_questions and w != 0.0:
                q_indices.append(int(q_idx))
                q_vals.append(float(w))
        if q_indices:
            q_vec = sparse.csr_matrix(
                (
                    np.asarray(q_vals, dtype=np.float64),
                    (np.zeros(len(q_indices), dtype=np.int64), np.asarray(q_indices, dtype=np.int64)),
                ),
                shape=(1, num_questions),
            )
            # 1-step user mass from question seeds: (1, |U|) sparse
            u_mass = (q_vec @ p_question_to_user).tocsr()
            if u_mass.nnz > 0:
                if p_user_to_user is not None and p_user_to_user.nnz > 0:
                    u_eff = u_mass.copy()
                    term = u_mass
                    for _ in range(uu_max_iter):
                        term = (term @ p_user_to_user).tocsr()
                        if term.nnz == 0:
                            break
                        term.data *= damping
                        u_eff = (u_eff + term).tocsr()
                        if float(term.data.sum()) < uu_tol:
                            break
                else:
                    u_eff = u_mass
                # Direct user term: d * (1 - d) * u_eff
                direct_scale = damping * (1.0 - damping)
                if pool_indices is None:
                    scores[u_eff.indices] += direct_scale * u_eff.data
                else:
                    if user_to_pool_pos is None:
                        num_total_users = p_question_to_user.shape[1]
                        user_to_pool_pos = np.full(num_total_users, -1, dtype=np.int64)
                        user_to_pool_pos[np.asarray(pool_indices, dtype=np.int64)] = np.arange(
                            len(pool_indices), dtype=np.int64
                        )
                    mapped = user_to_pool_pos[u_eff.indices]
                    in_pool = mapped >= 0
                    if np.any(in_pool):
                        scores[mapped[in_pool]] += direct_scale * u_eff.data[in_pool]
                # Return-to-tag term: d^2 * (u_eff @ P_UT) @ per_tag_user_ppr
                t_mass = (u_eff @ p_user_to_tag).tocsr()
                if t_mass.nnz > 0:
                    scores += (damping * damping) * (t_mass.data @ per_tag_user_ppr[t_mass.indices])

    return scores


def build_tag_restart_matrix(
    pi_matrix: sparse.csr_matrix,
    graph: HeterogeneousGraph,
) -> sparse.csc_matrix:
    """Build sparse `(N, B)` restart matrix placing query tag weights `pi_t` in the tag block."""
    n_queries = pi_matrix.shape[0]
    if n_queries == 0:
        return sparse.csc_matrix((graph.num_nodes, 0), dtype=np.float64)

    pi_coo = pi_matrix.tocoo()
    rows = pi_coo.col.astype(np.int64) + graph.tag_offset
    cols = pi_coo.row.astype(np.int64)
    return sparse.csc_matrix(
        (pi_coo.data.astype(np.float64, copy=False), (rows, cols)),
        shape=(graph.num_nodes, n_queries),
    )


def score_tag_ppr_on_pool(
    pi_matrix: sparse.csr_matrix,
    graph: HeterogeneousGraph,
    pool_indices: np.ndarray,
    damping: float = 0.5,
    tol: float = 1e-7,
    max_iter: int = 100,
    batch_size: int | None = 64,
    num_workers: int | None = None,
) -> np.ndarray:
    """Run batched absorbing PPR with tag restarts `pi_t` and extract `(B, |pool|)` user scores."""
    if not (0.0 <= damping < 1.0):
        raise ValueError(f"damping must be in [0, 1), got {damping}")

    n_queries = pi_matrix.shape[0]
    pool_arr = np.asarray(pool_indices, dtype=np.int64)
    if n_queries == 0 or len(pool_arr) == 0:
        return np.empty((n_queries, len(pool_arr)), dtype=np.float64)

    ptq_t, pqu_t, put_t, puu_t = _block_transposes(graph)
    pi_csc = pi_matrix.T.tocsc()
    chunk = n_queries if (batch_size is None or batch_size <= 0) else min(int(batch_size), n_queries)
    ranges = [(start, min(start + chunk, n_queries)) for start in range(0, n_queries, chunk)]
    workers = _default_ppr_workers() if num_workers is None else max(1, int(num_workers))
    out = np.empty((n_queries, len(pool_arr)), dtype=np.float64)

    def _run_chunk(rng: tuple[int, int]) -> tuple[int, int, np.ndarray]:
        start, end = rng
        t_seed = pi_csc[:, start:end].toarray().astype(np.float64, copy=False)
        if puu_t is None:
            x_u = _ppr_3partite_block_chunk(
                ptq_t, pqu_t, put_t, t_seed, "tag", pool_arr, damping, tol, max_iter
            )
        else:
            x_u = _ppr_hetero_block_chunk(
                ptq_t, pqu_t, put_t, puu_t, t_seed, "tag", pool_arr, damping, tol, max_iter
            )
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


def score_question_ppr_on_pool(
    retrieved_q_indices: np.ndarray,
    retrieved_q_scores: np.ndarray,
    graph: HeterogeneousGraph,
    pool_indices: np.ndarray,
    damping: float = 0.5,
    tol: float = 1e-7,
    max_iter: int = 100,
    batch_size: int | None = 64,
    num_workers: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run batched absorbing PPR with normalized retrieved-question seeds on `(B, |pool|)`.

    Returns:
        `(scores, has_question_seeds)` where `scores` has shape `(B, |pool|)` (zero rows where
        no positive retrieved questions exist) and `has_question_seeds` is a boolean mask `(B,)`.
    """
    if not (0.0 <= damping < 1.0):
        raise ValueError(f"damping must be in [0, 1), got {damping}")

    q_idx = np.asarray(retrieved_q_indices, dtype=np.int64)
    q_scores = np.maximum(0.0, np.asarray(retrieved_q_scores, dtype=np.float64))
    n_queries = q_idx.shape[0]
    pool_arr = np.asarray(pool_indices, dtype=np.int64)
    if n_queries == 0 or len(pool_arr) == 0:
        return (
            np.empty((n_queries, len(pool_arr)), dtype=np.float64),
            np.zeros(n_queries, dtype=bool),
        )

    valid_q = (q_idx >= 0) & (q_scores > 0.0)
    masked = np.where(valid_q, q_scores, 0.0)
    q_row_sums = masked.sum(axis=1) if masked.size else np.zeros(n_queries, dtype=np.float64)
    has_q = q_row_sums > 0.0
    if not np.any(has_q):
        return np.zeros((n_queries, len(pool_arr)), dtype=np.float64), has_q

    nz_query, nz_pos = np.nonzero(valid_q)
    q_rows = q_idx[nz_query, nz_pos]
    q_cols = nz_query.astype(np.int64)
    q_data = masked[nz_query, nz_pos] / q_row_sums[nz_query]
    q_seed_csc = sparse.csc_matrix(
        (q_data, (q_rows, q_cols)), shape=(graph.num_questions, n_queries)
    )
    q_seed_csc.sum_duplicates()

    ptq_t, pqu_t, put_t, puu_t = _block_transposes(graph)
    chunk = n_queries if (batch_size is None or batch_size <= 0) else min(int(batch_size), n_queries)
    ranges = [(start, min(start + chunk, n_queries)) for start in range(0, n_queries, chunk)]
    workers = _default_ppr_workers() if num_workers is None else max(1, int(num_workers))
    out = np.empty((n_queries, len(pool_arr)), dtype=np.float64)

    def _run_chunk(rng: tuple[int, int]) -> tuple[int, int, np.ndarray]:
        start, end = rng
        q_seed = q_seed_csc[:, start:end].toarray().astype(np.float64, copy=False)
        if puu_t is None:
            x_u = _ppr_3partite_block_chunk(
                ptq_t, pqu_t, put_t, q_seed, "question", pool_arr, damping, tol, max_iter
            )
        else:
            x_u = _ppr_hetero_block_chunk(
                ptq_t, pqu_t, put_t, puu_t, q_seed, "question", pool_arr, damping, tol, max_iter
            )
        return start, end, x_u.T

    if workers > 1 and len(ranges) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(ranges))) as ex:
            for start, end, sub in ex.map(_run_chunk, ranges):
                out[start:end] = sub
    else:
        for rng in ranges:
            start, end, sub = _run_chunk(rng)
            out[start:end] = sub
    return out, has_q



def build_restart_matrix_with_text_seeds(
    pi_matrix: sparse.csr_matrix,
    retrieved_q_indices: np.ndarray,
    retrieved_q_scores: np.ndarray,
    tag_offset: int,
    question_offset: int,
    num_nodes: int,
    gamma: float = 0.4,
) -> sparse.csc_matrix:
    """Build sparse `(N, B)` PPR restart matrix combining tag and retrieved-question seeds.

    For each query `i`:
        `s_i = (1 - gamma) * sum_t pi_t e_t + gamma * sum_{q in N_K} sim_hat(q) e_q`
    where `sim_hat` normalizes positive retrieved scores to sum to 1.
    """
    if not (0.0 <= gamma <= 1.0):
        raise ValueError(f"gamma must be in [0, 1], got {gamma}")

    n_queries = pi_matrix.shape[0]
    if n_queries == 0:
        return sparse.csc_matrix((num_nodes, 0), dtype=np.float64)

    q_idx = np.asarray(retrieved_q_indices, dtype=np.int64)
    q_scores = np.maximum(0.0, np.asarray(retrieved_q_scores, dtype=np.float64))
    if q_idx.shape[0] != n_queries or q_scores.shape != q_idx.shape:
        raise ValueError(
            f"Retrieved shapes {q_idx.shape}/{q_scores.shape} incompatible with {n_queries} queries"
        )

    valid_q = (q_idx >= 0) & (q_scores > 0.0)
    masked_scores = np.where(valid_q, q_scores, 0.0)
    q_row_sums = masked_scores.sum(axis=1) if masked_scores.size else np.zeros(n_queries, dtype=np.float64)
    pi_row_sums = np.asarray(pi_matrix.sum(axis=1)).ravel()

    has_q = (q_row_sums > 0.0) & (gamma > 0.0)
    has_t = pi_row_sums > 0.0

    tag_scale = np.where(has_q, 1.0 - float(gamma), 1.0)
    q_scale = np.where(has_q, np.where(has_t, float(gamma), 1.0), 0.0)

    pi_coo = pi_matrix.tocoo()
    tag_rows = pi_coo.col.astype(np.int64) + int(tag_offset)
    tag_cols = pi_coo.row.astype(np.int64)
    tag_data = pi_coo.data.astype(np.float64) * tag_scale[tag_cols]

    nz_q_query, nz_q_pos = np.nonzero(valid_q & (q_scale[:, None] > 0.0))
    if nz_q_query.size > 0:
        q_rows = q_idx[nz_q_query, nz_q_pos] + int(question_offset)
        q_cols = nz_q_query.astype(np.int64)
        q_data = (
            masked_scores[nz_q_query, nz_q_pos] / q_row_sums[nz_q_query]
        ) * q_scale[nz_q_query]
        all_rows = np.concatenate([tag_rows, q_rows])
        all_cols = np.concatenate([tag_cols, q_cols])
        all_data = np.concatenate([tag_data, q_data])
    else:
        all_rows, all_cols, all_data = tag_rows, tag_cols, tag_data

    mat = sparse.csc_matrix((all_data, (all_rows, all_cols)), shape=(num_nodes, n_queries))
    mat.sum_duplicates()
    mat.eliminate_zeros()
    return mat
