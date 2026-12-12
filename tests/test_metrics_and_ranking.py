"""Deterministic tie-breaking, ranking, graded metrics, and Holm-Bonferroni significance tests."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from so_expert_rec.evaluation.metrics import (
    compute_load_concentration,
    evaluate_ranked_user_ids,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)
from so_expert_rec.evaluation.significance import (
    apply_holm_correction,
    paired_bootstrap_ci,
    paired_randomization_test,
)
from so_expert_rec.models.ranking import (
    make_tie_break_keys,
    rank_candidates_with_tie_break,
    rank_sparse_candidates_top_k,
)


def test_tie_breaking_is_deterministic_and_shared_across_systems() -> None:
    """Verify tied users are ordered identically across systems and askers are always excluded."""
    qids = np.array([101, 202], dtype=np.int64)
    keys_sys_a = make_tie_break_keys(qids, num_pool_users=5, seed=42)
    keys_sys_b = make_tie_break_keys(qids, num_pool_users=5, seed=42)
    assert np.array_equal(keys_sys_a, keys_sys_b)
    assert not np.array_equal(keys_sys_a[0], keys_sys_a[1])

    tied_scores = np.zeros((2, 5), dtype=np.float64)
    asker_pos = np.array([2, -1], dtype=np.int64)
    ranked_a = rank_candidates_with_tie_break(tied_scores, asker_pos, keys_sys_a, top_k=4)
    ranked_b = rank_candidates_with_tie_break(tied_scores, asker_pos, keys_sys_b, top_k=4)

    assert np.array_equal(ranked_a, ranked_b)
    assert 2 not in ranked_a[0]

    rng = np.random.default_rng(123)
    n_q, n_pool, k = 8, 250, 10
    big_scores = rng.choice([0.0, 0.0, 0.5, 1.0, 2.0], size=(n_q, n_pool))
    big_qids = np.arange(1000, 1000 + n_q, dtype=np.int64)
    big_keys = make_tie_break_keys(big_qids, num_pool_users=n_pool, seed=42)
    big_askers = np.array([0, 5, -1, 10, 249, 12, -1, 3], dtype=np.int64)
    fast_ranked = rank_candidates_with_tie_break(big_scores, big_askers, big_keys, top_k=k)
    full_ranked = rank_candidates_with_tie_break(big_scores, big_askers, big_keys, top_k=None)[:, :k]
    assert np.array_equal(fast_ranked, full_ranked)

    sparse_mat = np.zeros((6, 120), dtype=np.float64)
    sparse_mat[0, :20] = np.linspace(0.1, 2.0, 20)
    sparse_mat[1, :15] = rng.choice([0.5, 1.0, 1.5], size=15)
    sparse_mat[2, [3, 10, 42]] = [2.5, 1.0, 1.0]
    sparse_mat[4, :12] = np.linspace(1.0, 12.0, 12)
    sparse_mat[5, [0, 5]] = [1.0, 2.0]
    s_qids = np.array([501, 502, 503, 504, 505, 506], dtype=np.int64)
    s_askers = np.array([-1, 4, 3, 17, 11, 22], dtype=np.int64)
    s_keys = make_tie_break_keys(s_qids, num_pool_users=120, seed=42)
    dense_ref = rank_candidates_with_tie_break(sparse_mat, s_askers, s_keys, top_k=10)
    sparse_got = rank_sparse_candidates_top_k(
        sparse.csr_matrix(sparse_mat), s_askers, s_qids, num_pool_users=120, tie_break_seed=42, top_k=10
    )
    assert np.array_equal(sparse_got, dense_ref)


def test_graded_ndcg_gini_and_holm_correction() -> None:
    """Verify graded NDCG@10, Recall/MRR, out-of-pool ceiling, Gini/top-1%, bootstrap, randomization, Holm."""
    ranked = np.array([[0, 1, 2, 3]], dtype=np.int64)
    graded = np.array([[1, 2, 0, 0]], dtype=np.int64)
    expected_dcg = (2**1 - 1) / np.log2(2) + (2**2 - 1) / np.log2(3)
    expected_idcg = (2**2 - 1) / np.log2(2) + (2**1 - 1) / np.log2(3)
    assert ndcg_at_k(ranked, graded, k=10)[0] == pytest.approx(expected_dcg / expected_idcg)
    assert recall_at_k(ranked, graded > 0, k=1)[0] == pytest.approx(0.5)
    assert recall_at_k(ranked, graded > 0, k=2)[0] == pytest.approx(1.0)
    assert mrr_at_k(ranked, graded > 0, k=10)[0] == pytest.approx(1.0)

    metrics = evaluate_ranked_user_ids(
        ranked_user_ids=np.array([[10, 20, 30]], dtype=np.int64),
        query_ground_truth=[{10: 1, 999: 2}],
        k_ndcg=10,
        k_recall=(5, 10),
        k_mrr=10,
    )
    assert metrics["recall@5"][0] == pytest.approx(0.5)
    assert metrics["ndcg@10"][0] == pytest.approx(1.0 / expected_idcg)

    concentrated = np.ones((20, 5), dtype=np.int64)
    top1_share, gini = compute_load_concentration(concentrated, num_pool_users=100)
    assert top1_share == pytest.approx(1.0)
    assert gini == pytest.approx(0.99, abs=1e-6)

    uniform = np.arange(100, dtype=np.int64).reshape(20, 5)
    top1_u, gini_u = compute_load_concentration(uniform, num_pool_users=100)
    assert top1_u == pytest.approx(0.01)
    assert gini_u == pytest.approx(0.0, abs=1e-12)

    rng = np.random.default_rng(7)
    b = rng.uniform(0.1, 0.3, size=80)
    a = b + 0.15
    delta, ci_lo, ci_hi = paired_bootstrap_ci(a, b, n_samples=500, alpha=0.05, seed=7)
    assert delta == pytest.approx(0.15)
    assert ci_lo > 0.0 and ci_hi >= ci_lo
    p_val = paired_randomization_test(a, b, n_trials=1000, seed=7)
    assert p_val < 0.01

    holm = apply_holm_correction({"H1": 0.005, "H2": 0.02, "H3": 0.04, "H4": 0.50}, alpha=0.05)
    assert holm["H1"] == (pytest.approx(0.02), True)
    assert holm["H2"] == (pytest.approx(0.06), False)
    assert holm["H3"] == (pytest.approx(0.08), False)
    assert holm["H4"] == (pytest.approx(0.50), False)


def test_deeper_cutoffs_ndcg30_ndcg50_recall50_mrr50() -> None:
    """Verify multi-cutoff evaluation (NDCG@10/30/50, Recall@5/10/50, MRR@10/50)."""
    ranked = np.arange(1, 51, dtype=np.int64)[None, :]
    metrics = evaluate_ranked_user_ids(
        ranked_user_ids=ranked,
        query_ground_truth=[{35: 2}],
        k_ndcg=(10, 30, 50),
        k_recall=(5, 10, 50),
        k_mrr=(10, 50),
    )
    assert metrics["ndcg@10"][0] == pytest.approx(0.0)
    assert metrics["ndcg@30"][0] == pytest.approx(0.0)
    assert metrics["ndcg@50"][0] > 0.0
    assert metrics["recall@5"][0] == pytest.approx(0.0)
    assert metrics["recall@10"][0] == pytest.approx(0.0)
    assert metrics["recall@50"][0] == pytest.approx(1.0)
    assert metrics["mrr@10"][0] == pytest.approx(0.0)
    assert metrics["mrr@50"][0] == pytest.approx(1.0 / 35.0)

