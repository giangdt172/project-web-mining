"""Deterministic candidate ranking with asker exclusion and identical tie-breaking."""

from __future__ import annotations

import numpy as np
from scipy import sparse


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


def rank_candidates_with_tie_break(
    scores: np.ndarray,
    asker_pool_positions: np.ndarray,
    tie_break_keys: np.ndarray,
    top_k: int | None = None,
) -> np.ndarray:
    """Exclude query askers and rank candidates descending using identical per-question tie-break keys."""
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
    """Exact top-k ranking directly on a non-negative sparse `(B, P)` CSR score matrix."""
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
            part = np.argpartition(-pos_vals, k - 1)
            kth_val = float(pos_vals[part[k - 1]])
            cand_mask = pos_vals >= kth_val
            c_cols = pos_cols[cand_mask]
            c_vals = pos_vals[cand_mask]
            if c_vals.size == k:
                order = np.argsort(-c_vals)
                sorted_vals = c_vals[order]
                if k <= 1 or np.all(sorted_vals[:-1] > sorted_vals[1:]):
                    ranked[i] = c_cols[order]
                    continue
            rng = np.random.default_rng(np.random.SeedSequence([int(tie_break_seed), int(qids[i])]))
            keys_i = rng.random(n_pool)
            order = np.lexsort((-keys_i[c_cols], -c_vals))
            ranked[i] = c_cols[order[:k]]
            continue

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
            if vals.size > 0 and np.any(vals < 0.0):
                zero_keys[cols[vals < 0.0]] = -np.inf
            if n_pool > need:
                z_part = np.argpartition(-zero_keys, need - 1)[:need]
                z_order = z_part[np.argsort(-zero_keys[z_part])]
            else:
                z_order = np.argsort(-zero_keys)[:need]
            ranked[i, out_pos:] = z_order

    return ranked
