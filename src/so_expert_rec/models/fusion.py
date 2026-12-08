"""Component normalization, RRF/linear fusion, deterministic tie-breaking, and ranking (Sections 7, 9.2)."""

from __future__ import annotations

import numpy as np
from scipy import sparse


def normalize_component_scores(scores: np.ndarray) -> np.ndarray:
    """Per-query normalization within the candidate pool (Section 7 Step 2).

    `z = standardize(log1p(x / median_nonzero(x)))` per query row.
    Handles tiny PPR values cleanly without losing magnitude information, and guards
    against all-zero or constant score rows.
    """
    x = np.asarray(scores, dtype=np.float64)
    if x.ndim == 1:
        return _normalize_row(x)
    out = np.zeros_like(x, dtype=np.float64)
    for i in range(x.shape[0]):
        out[i] = _normalize_row(x[i])
    return out


def _normalize_row(row: np.ndarray) -> np.ndarray:
    nonneg = np.maximum(0.0, row)
    pos = nonneg[nonneg > 0.0]
    if pos.size == 0:
        return np.zeros_like(nonneg, dtype=np.float64)
    med = float(np.median(pos))
    scaled = np.log1p(nonneg / med)
    mean = float(scaled.mean())
    std = float(scaled.std())
    if std <= 1e-12:
        return np.zeros_like(scaled, dtype=np.float64)
    return (scaled - mean) / std


def make_tie_break_keys(
    question_ids: np.ndarray,
    num_pool_users: int,
    seed: int = 42,
) -> np.ndarray:
    """Generate deterministic per-question random tie-break keys identical across all systems.

    Uses a per-question `SeedSequence([seed, int(qid)])` so results do not depend on
    batch ordering or which systems are evaluated.
    """
    qids = np.asarray(question_ids, dtype=np.int64)
    keys = np.empty((len(qids), num_pool_users), dtype=np.float64)
    for i, qid in enumerate(qids):
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(qid)]))
        keys[i] = rng.random(num_pool_users)
    return keys


def fuse_rrf(
    component_scores: dict[str, np.ndarray],
    rrf_k: int = 60,
    tie_break_keys: np.ndarray | None = None,
) -> np.ndarray:
    """Parameter-free Reciprocal Rank Fusion: S(u) = sum_c 1 / (rrf_k + rank_c(u)) (1-indexed ranks)."""
    if not component_scores:
        raise ValueError("component_scores must be non-empty.")
    first = next(iter(component_scores.values()))
    n_queries, n_pool = first.shape
    fused = np.zeros((n_queries, n_pool), dtype=np.float64)

    for scores in component_scores.values():
        arr = np.asarray(scores, dtype=np.float64)
        for i in range(n_queries):
            if tie_break_keys is not None:
                order = np.lexsort((-tie_break_keys[i], -arr[i]))
            else:
                order = np.argsort(-arr[i], kind="mergesort")
            ranks = np.empty(n_pool, dtype=np.float64)
            ranks[order] = np.arange(1, n_pool + 1, dtype=np.float64)
            fused[i] += 1.0 / (float(rrf_k) + ranks)
    return fused


def fuse_linear(
    normalized_components: dict[str, np.ndarray],
    weights: dict[str, float],
) -> np.ndarray:
    """Weighted linear fusion S = sum_c lambda_c * z_c with weights on the simplex."""
    if not normalized_components:
        raise ValueError("normalized_components must be non-empty.")
    arrays = [np.asarray(c) for c in normalized_components.values()]
    out_dtype = np.float32 if all(a.dtype == np.float32 for a in arrays) else np.float64
    fused = np.zeros(arrays[0].shape, dtype=out_dtype)
    for (name, _), arr in zip(normalized_components.items(), arrays):
        w = float(weights.get(name, 0.0))
        if w != 0.0:
            fused += out_dtype(w) * arr.astype(out_dtype, copy=False)
    return fused


def rank_candidates_with_tie_break(
    scores: np.ndarray,
    asker_pool_positions: np.ndarray,
    tie_break_keys: np.ndarray,
    top_k: int | None = None,
) -> np.ndarray:
    """Exclude query askers and rank candidates descending using identical per-question tie-break keys.

    Uses exact tie-preserving `argpartition` when `top_k << n_pool` and avoids copying the full
    `(B, P)` score matrix, dramatically reducing memory and runtime on large candidate pools.
    """
    arr = np.asarray(scores)
    n_queries, n_pool = arr.shape
    k = n_pool if top_k is None else min(int(top_k), n_pool)
    ranked = np.empty((n_queries, k), dtype=np.int64)
    if k == 0:
        return ranked

    use_partition = top_k is not None and n_pool > max(64, 4 * k)
    for i in range(n_queries):
        row = np.array(arr[i], dtype=np.float64, copy=True)
        asker_pos = int(asker_pool_positions[i])
        if 0 <= asker_pos < n_pool:
            row[asker_pos] = -np.inf

        if use_partition:
            # Find the k-th largest score without allocating a negated copy of `row`
            part = np.argpartition(row, n_pool - k)
            kth_val = row[part[n_pool - k]]
            cand = np.flatnonzero(row >= kth_val)
            if cand.size <= n_pool // 2:
                sub_order = np.lexsort((-tie_break_keys[i, cand], -row[cand]))
                ranked[i] = cand[sub_order[:k]]
                continue

        order = np.lexsort((-tie_break_keys[i], -row))
        ranked[i] = order[:k]

    return ranked


def rank_sparse_candidates_top_k(
    score_csr: sparse.csr_matrix,
    asker_pool_positions: np.ndarray,
    question_ids: np.ndarray,
    num_pool_users: int,
    tie_break_seed: int = 42,
    top_k: int = 10,
) -> np.ndarray:
    """Exact top-k ranking directly on a non-negative sparse `(B, P)` CSR score matrix.

    Produces bit-for-bit identical rankings to converting `score_csr.toarray()` and calling
    `rank_candidates_with_tie_break(..., make_tie_break_keys(...))`, while avoiding both
    dense `(B, P)` allocation and `P`-length RNG generation whenever a query has >= `top_k`
    strictly distinct positive scores.
    """
    csr = score_csr.tocsr()
    n_queries = csr.shape[0]
    n_pool = int(num_pool_users)
    k = min(int(top_k), n_pool)
    ranked = np.empty((n_queries, k), dtype=np.int64)
    if k == 0 or n_queries == 0:
        return ranked

    indptr = csr.indptr
    indices = csr.indices
    data = csr.data
    qids = np.asarray(question_ids, dtype=np.int64)

    for i in range(n_queries):
        asker_pos = int(asker_pool_positions[i])
        start, end = int(indptr[i]), int(indptr[i + 1])
        cols = indices[start:end]
        vals = data[start:end]

        if vals.size > 0:
            mask = vals > 0.0
            if 0 <= asker_pos < n_pool:
                mask = mask & (cols != asker_pos)
            pos_cols = cols[mask]
            pos_vals = vals[mask]
        else:
            pos_cols = np.empty(0, dtype=np.int64)
            pos_vals = np.empty(0, dtype=np.float64)

        n_pos = pos_vals.size
        if n_pos >= k:
            # Partition to find the k-th largest strictly positive value (> 0.0)
            part = np.argpartition(-pos_vals, k - 1)
            kth_val = float(pos_vals[part[k - 1]])
            cand_mask = pos_vals >= kth_val
            c_cols = pos_cols[cand_mask]
            c_vals = pos_vals[cand_mask]
            if c_vals.size == k:
                order = np.argsort(-c_vals)
                sorted_vals = c_vals[order]
                # If all top-k values are strictly distinct, tie-break keys cannot affect order
                if k <= 1 or np.all(sorted_vals[:-1] > sorted_vals[1:]):
                    ranked[i] = c_cols[order]
                    continue
            # Rare tie among positive top-k scores: use exact per-query deterministic tie-break keys
            rng = np.random.default_rng(np.random.SeedSequence([int(tie_break_seed), int(qids[i])]))
            keys_i = rng.random(n_pool)
            order = np.lexsort((-keys_i[c_cols], -c_vals))
            ranked[i] = c_cols[order[:k]]
            continue

        # Fewer than k positive non-asker candidates: rank positives first, fill rest with highest tie-key zeros
        rng = np.random.default_rng(np.random.SeedSequence([int(tie_break_seed), int(qids[i])]))
        keys_i = rng.random(n_pool)
        out_pos = 0
        if n_pos > 0:
            order_pos = np.lexsort((-keys_i[pos_cols], -pos_vals))
            ranked[i, :n_pos] = pos_cols[order_pos]
            out_pos = n_pos

        need = k - out_pos
        if need > 0:
            zero_keys = keys_i.copy()
            if n_pos > 0:
                zero_keys[pos_cols] = -np.inf
            if 0 <= asker_pos < n_pool:
                zero_keys[asker_pos] = -np.inf
            # Note: negative values (if any existed in CSR) would rank below 0; mask them if present
            if vals.size > 0 and np.any(vals < 0.0):
                zero_keys[cols[vals < 0.0]] = -np.inf
            if n_pool > need:
                z_part = np.argpartition(-zero_keys, need - 1)[:need]
                z_order = z_part[np.argsort(-zero_keys[z_part])]
            else:
                z_order = np.argsort(-zero_keys)[:need]
            ranked[i, out_pos:] = z_order

    return ranked
