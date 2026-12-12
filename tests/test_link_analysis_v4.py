"""Unit tests for v4 link analysis, temporal weights, U-U mixing, graph walks, and cache keys."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from so_expert_rec.config import (
    ExperimentConfig,
    GraphConfig,
    RetrievalConfig,
    cache_key_for_stage,
)
from so_expert_rec.features.expertise import ExpertiseMatrices, build_query_tag_weights
from so_expert_rec.features.quality import CumulativeVotesStore
from so_expert_rec.features.snapshot import (
    MonthlySnapshot,
    PrecomputedStore,
    build_competition_uu_adj,
    build_temporal_tag_question_weights,
)
from so_expert_rec.graph.builder import HeterogeneousGraph, build_transition_graph
from so_expert_rec.graph.ppr import (
    build_per_tag_user_ppr_cache,
    compose_online_ppr,
    ppr_batch,
    score_question_ppr_on_pool,
    score_tag_ppr_on_pool,
)
from so_expert_rec.graph.walks import (
    decompose_ppr_paths,
    global_pagerank,
    hits_scores,
    hkpr_on_pool,
    khop_on_pool,
)
from so_expert_rec.retrieval.hybrid import build_restart_matrix_with_text_seeds


def _make_synthetic_store_and_snapshot(
    tags: list[str],
    question_days: np.ndarray,
    qt_dense: np.ndarray,
    num_users: int,
    snapshot_day: int = 19000,
    month: str = "2022-01",
) -> tuple[PrecomputedStore, MonthlySnapshot]:
    """Build a minimal in-memory PrecomputedStore and MonthlySnapshot for unit tests."""
    num_q = len(question_days)
    num_t = len(tags)
    qt_matrix = sparse.csr_matrix(qt_dense, dtype=np.float64)

    empty_i32 = np.empty(0, dtype=np.int32)
    empty_i64 = np.empty(0, dtype=np.int64)
    empty_f64 = np.empty(0, dtype=np.float64)
    cum_votes = CumulativeVotesStore(
        answer_ids=empty_i64,
        parent_ids=empty_i64,
        owner_user_ids=empty_i64,
        answer_days=empty_i32,
        answer_ts=empty_f64,
        vote_offsets=np.zeros(1, dtype=np.int64),
        vote_days=empty_i32,
        cum_score=empty_i32,
        packed_keys=empty_i64,
        first_accept_day=empty_i32,
    )
    user_ids = np.arange(100, 100 + num_users, dtype=np.int64)
    store = PrecomputedStore(
        cum_votes=cum_votes,
        at_weights=sparse.csr_matrix((0, num_t), dtype=np.float64),
        answer_user_idx=empty_i32,
        answer_question_idx=empty_i32,
        qt_matrix=qt_matrix,
        question_ids=np.arange(1, num_q + 1, dtype=np.int64),
        question_days=np.asarray(question_days, dtype=np.int32),
        rep_user_idx=empty_i32,
        rep_vote_day=empty_i32,
        rep_delta=empty_i32,
        tags=tags,
        tag_to_idx={t: i for i, t in enumerate(tags)},
        user_ids=user_ids,
        user_to_idx={int(uid): i for i, uid in enumerate(user_ids)},
    )
    empty_tu = sparse.csr_matrix((num_t, num_users), dtype=np.float64)
    expertise = ExpertiseMatrices(
        e_sum=empty_tu,
        n_tau=empty_tu.copy(),
        e_prod=empty_tu.copy(),
        mu_t=np.zeros(num_t, dtype=np.float64),
        tag_idf=np.ones(num_t, dtype=np.float64),
    )
    snap = MonthlySnapshot(
        month=month,
        snapshot_day=snapshot_day,
        snapshot_dir=Path("."),
        num_users=num_users,
        num_questions=num_q,
        num_answers=0,
        num_tags=num_t,
        q_tau=empty_f64,
        w_tau=empty_f64,
        expertise=expertise,
        user_last_answer_day=np.full(num_users, -1, dtype=np.int32),
        user_reputation_proxy=np.zeros(num_users, dtype=np.float64),
    )
    return store, snap


def _build_hetero_uu_fixture(eta: float = 0.25) -> HeterogeneousGraph:
    """Build a small heterogeneous graph with mixed and single-edge-type users."""
    # 3 tags, 4 questions, 5 users
    tq = sparse.csr_matrix(
        np.array(
            [
                [1.0, 1.0, 0.0, 0.0],
                [0.0, 1.0, 1.0, 0.0],
                [1.0, 0.0, 1.0, 1.0],
            ],
            dtype=np.float64,
        )
    )
    qu = sparse.csr_matrix(
        np.array(
            [
                [2.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 1.5, 2.5, 0.0, 0.0],
                [1.0, 0.0, 0.0, 3.0, 0.0],
                [0.0, 0.0, 1.0, 0.0, 2.0],
            ],
            dtype=np.float64,
        )
    )
    # Users 0,1,3 have U->T; User 2 has U->T and U->U; User 4 has only U->U
    ut = sparse.csr_matrix(
        np.array(
            [
                [2.0, 0.0, 1.0],
                [1.0, 1.5, 0.0],
                [0.0, 2.5, 0.0],
                [0.0, 0.0, 3.0],
                [0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
    )
    # Users 0,2,4 have U->U (with cycle 0->2->4->0); Users 1,3 have no U->U
    uu = sparse.csr_matrix(
        np.array(
            [
                [0.0, 1.0, 2.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0, 3.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
    )
    return build_transition_graph(
        tag_question_adj=tq,
        question_user_qtau=qu,
        user_tag_esum=ut,
        kappa_override=1.0,
        user_user_adj=uu,
        eta=eta,
    )


def test_temporal_tq_and_answered_only_filter() -> None:
    """Verify P_TQ zeros unanswered questions and favors newer, fewer-tag answered questions."""
    snapshot_day = 19000
    # q0: old answered (1 tag); q1: recent answered (3 tags); q2: recent answered (1 tag); q3: recent unanswered (2 tags)
    q_days = np.array([18500, 18990, 18990, 18995], dtype=np.int32)
    qt_dense = np.array(
        [
            [1.0, 0.0, 0.0],  # q0: tag 0
            [1.0, 1.0, 1.0],  # q1: tags 0, 1, 2
            [1.0, 0.0, 0.0],  # q2: tag 0
            [1.0, 1.0, 0.0],  # q3: tags 0, 1 (unanswered)
        ],
        dtype=np.float64,
    )
    store, snap = _make_synthetic_store_and_snapshot(
        tags=["t0", "t1", "t2"],
        question_days=q_days,
        qt_dense=qt_dense,
        num_users=2,
        snapshot_day=snapshot_day,
    )
    ans_q_idx = np.array([0, 1, 2], dtype=np.int32)

    tq_weights = build_temporal_tag_question_weights(
        store=store,
        snapshot=snap,
        tau_days=365.0,
        answered_only=True,
        ans_q_idx=ans_q_idx,
    )
    qu = sparse.csr_matrix(
        np.array(
            [
                [1.0, 0.0],
                [0.0, 2.0],
                [1.5, 0.0],
                [0.0, 0.0],
            ],
            dtype=np.float64,
        )
    )
    ut = sparse.csr_matrix(np.ones((2, 3), dtype=np.float64))
    graph = build_transition_graph(
        tag_question_adj=store.qt_matrix.T.tocsr(),
        question_user_qtau=qu,
        user_tag_esum=ut,
        kappa_override=1.0,
        tag_question_weights=tq_weights,
    )

    p_tq = graph.p_tag_to_question.toarray()
    # Unanswered q3 gets strictly 0.0 across all tags
    assert np.all(p_tq[:, 3] == 0.0)
    # Tag 0: recent 1-tag q2 > recent 3-tag q1, and recent 1-tag q2 > old 1-tag q0
    assert p_tq[0, 2] > p_tq[0, 1] > 0.0
    assert p_tq[0, 2] > p_tq[0, 0] > 0.0
    assert p_tq[0, 2] == pytest.approx(3.0 * p_tq[0, 1], rel=1e-12)
    assert np.allclose(p_tq.sum(axis=1), np.ones(3), atol=1e-12)

    # Without answered_only, unanswered q3 receives positive weight
    tq_all = build_temporal_tag_question_weights(
        store=store,
        snapshot=snap,
        tau_days=365.0,
        answered_only=False,
        ans_q_idx=ans_q_idx,
    )
    assert tq_all[0, 3] > 0.0


def test_eta_mixing_and_single_edge_type_users() -> None:
    """Verify convex eta mixing for mixed users and 1.0 fallback for single-edge-type users."""
    tq = sparse.csr_matrix([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    qu = sparse.csr_matrix([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]], dtype=np.float64)
    # User 0: both U->T and U->U; User 1: only U->T; User 2: only U->U
    ut = sparse.csr_matrix(
        np.array(
            [
                [2.0, 1.0],
                [3.0, 0.0],
                [0.0, 0.0],
            ],
            dtype=np.float64,
        )
    )
    uu = sparse.csr_matrix(
        np.array(
            [
                [0.0, 1.0, 3.0],
                [0.0, 0.0, 0.0],
                [2.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
    )

    graph = build_transition_graph(
        tag_question_adj=tq,
        question_user_qtau=qu,
        user_tag_esum=ut,
        kappa_override=1.0,
        user_user_adj=uu,
        eta=0.25,
    )
    assert graph.p_user_to_user is not None
    p_ut = graph.p_user_to_tag.toarray()
    p_uu = graph.p_user_to_user.toarray()

    assert p_ut[0].sum() == pytest.approx(0.75, abs=1e-12)
    assert p_uu[0].sum() == pytest.approx(0.25, abs=1e-12)
    assert p_ut[1].sum() == pytest.approx(1.0, abs=1e-12)
    assert p_uu[1].sum() == pytest.approx(0.0, abs=1e-12)
    assert p_ut[2].sum() == pytest.approx(0.0, abs=1e-12)
    assert p_uu[2].sum() == pytest.approx(1.0, abs=1e-12)

    p_full_rows = np.asarray(graph.p_transpose.T.sum(axis=1)).ravel()
    assert np.all(p_full_rows <= 1.0 + 1e-12)

    graph_eta0 = build_transition_graph(
        tag_question_adj=tq,
        question_user_qtau=qu,
        user_tag_esum=ut,
        kappa_override=1.0,
        user_user_adj=uu,
        eta=0.0,
    )
    assert graph_eta0.p_user_to_user is None
    assert graph_eta0.p_user_to_tag.toarray()[0].sum() == pytest.approx(1.0, abs=1e-12)
    assert graph_eta0.p_user_to_tag.toarray()[2].sum() == pytest.approx(0.0, abs=1e-12)


def test_block_solver_matches_full_ppr_with_uu() -> None:
    """Verify block PPR solvers and per-tag cache match full-graph ppr_batch with P_UU != None."""
    graph = _build_hetero_uu_fixture(eta=0.2)
    assert graph.p_user_to_user is not None

    d = 0.6
    tol = 1e-13
    max_iter = 300
    pool = np.array([4, 1, 2, 0], dtype=np.int64)
    user_rows = graph.user_offset + pool

    # 1. score_tag_ppr_on_pool
    pi_mat = sparse.csr_matrix(
        np.array(
            [
                [0.7, 0.3, 0.0],
                [0.0, 0.4, 0.6],
                [0.2, 0.3, 0.5],
            ],
            dtype=np.float64,
        )
    )
    tag_pool_scores = score_tag_ppr_on_pool(
        pi_mat, graph, pool, damping=d, tol=tol, max_iter=max_iter, batch_size=2, num_workers=1
    )
    s_tag = np.zeros((graph.num_nodes, 3), dtype=np.float64)
    s_tag[graph.tag_slice, :] = pi_mat.toarray().T
    expected_tag = ppr_batch(
        graph.p_transpose, s_tag, damping=d, tol=tol, max_iter=max_iter, row_indices=user_rows, num_workers=1
    ).T
    assert np.allclose(tag_pool_scores, expected_tag, atol=1e-10, rtol=0.0)

    # 2. score_question_ppr_on_pool (including a row with no valid question seeds)
    q_idx = np.array([[0, 2], [1, -1], [-1, -1]], dtype=np.int64)
    q_scores = np.array([[3.0, 1.0], [2.5, 0.0], [0.0, 0.0]], dtype=np.float64)
    q_pool_scores, has_q = score_question_ppr_on_pool(
        q_idx, q_scores, graph, pool, damping=d, tol=tol, max_iter=max_iter, batch_size=2, num_workers=1
    )
    assert np.array_equal(has_q, np.array([True, True, False]))
    assert np.all(q_pool_scores[2] == 0.0)

    s_q = np.zeros((graph.num_nodes, 2), dtype=np.float64)
    s_q[graph.question_offset + 0, 0] = 0.75
    s_q[graph.question_offset + 2, 0] = 0.25
    s_q[graph.question_offset + 1, 1] = 1.0
    expected_q = ppr_batch(
        graph.p_transpose, s_q, damping=d, tol=tol, max_iter=max_iter, row_indices=user_rows, num_workers=1
    ).T
    assert np.allclose(q_pool_scores[:2], expected_q, atol=1e-10, rtol=0.0)

    # 3. build_per_tag_user_ppr_cache (graph block solver vs full-graph solver)
    cache_block = build_per_tag_user_ppr_cache(
        p_transpose=graph.p_transpose,
        tag_slice=graph.tag_slice,
        user_slice=graph.user_slice,
        damping=d,
        tol=tol,
        max_iter=max_iter,
        batch_size=2,
        pool_indices=pool,
        graph=graph,
        num_workers=1,
    )
    cache_full = build_per_tag_user_ppr_cache(
        p_transpose=graph.p_transpose,
        tag_slice=graph.tag_slice,
        user_slice=graph.user_slice,
        damping=d,
        tol=tol,
        max_iter=max_iter,
        batch_size=2,
        pool_indices=pool,
        graph=None,
        num_workers=1,
    )
    s_eye = np.zeros((graph.num_nodes, graph.num_tags), dtype=np.float64)
    tag_idx = np.arange(graph.num_tags)
    s_eye[graph.tag_offset + tag_idx, tag_idx] = 1.0
    expected_eye = ppr_batch(
        graph.p_transpose, s_eye, damping=d, tol=tol, max_iter=max_iter, row_indices=user_rows, num_workers=1
    ).T
    assert np.allclose(cache_block, expected_eye, atol=1e-10, rtol=0.0)
    assert np.allclose(cache_full, expected_eye, atol=1e-10, rtol=0.0)


def test_compose_online_ppr_with_uu_exact() -> None:
    """Verify compose_online_ppr with p_user_to_user matches ppr_batch for tag, question, and mixed seeds."""
    graph = _build_hetero_uu_fixture(eta=0.25)
    assert graph.p_user_to_user is not None

    d = 0.65
    tol = 1e-13
    max_iter = 300
    gamma = 0.4
    # Omit user 2 from pool_indices to verify propagation through non-pool U->U intermediates
    pool = np.array([4, 0, 3, 1], dtype=np.int64)

    per_tag_cache = build_per_tag_user_ppr_cache(
        p_transpose=graph.p_transpose,
        tag_slice=graph.tag_slice,
        user_slice=graph.user_slice,
        damping=d,
        tol=tol,
        max_iter=max_iter,
        pool_indices=pool,
        graph=graph,
        num_workers=1,
    )

    # Query 0: tag-only; Query 1: question-only (empty tags); Query 2: mixed tag + question
    pi_mat = sparse.csr_matrix(
        np.array(
            [
                [0.6, 0.4, 0.0],
                [0.0, 0.0, 0.0],
                [0.25, 0.5, 0.25],
            ],
            dtype=np.float64,
        )
    )
    q_idx = np.array([[0, 1], [0, 3], [1, 2]], dtype=np.int64)
    q_scores = np.array([[0.0, 0.0], [3.0, 1.0], [2.0, 3.0]], dtype=np.float64)

    s_mat = build_restart_matrix_with_text_seeds(
        pi_matrix=pi_mat,
        retrieved_q_indices=q_idx,
        retrieved_q_scores=q_scores,
        tag_offset=graph.tag_offset,
        question_offset=graph.question_offset,
        num_nodes=graph.num_nodes,
        gamma=gamma,
    )
    x_batched = ppr_batch(
        graph.p_transpose,
        s_mat,
        damping=d,
        tol=tol,
        max_iter=max_iter,
        row_indices=graph.user_offset + pool,
        num_workers=1,
    )

    # Query 0: tag-only
    u0 = compose_online_ppr(
        tag_weights={0: 0.6, 1: 0.4},
        question_weights=None,
        per_tag_user_ppr=per_tag_cache,
        p_question_to_user=graph.p_question_to_user,
        p_user_to_tag=graph.p_user_to_tag,
        damping=d,
        pool_indices=pool,
        p_user_to_user=graph.p_user_to_user,
        uu_tol=1e-13,
        uu_max_iter=200,
    )
    # Query 1: question-only (empty tag row -> 100% weight on question seeds)
    u1 = compose_online_ppr(
        tag_weights={},
        question_weights={0: 0.75, 3: 0.25},
        per_tag_user_ppr=per_tag_cache,
        p_question_to_user=graph.p_question_to_user,
        p_user_to_tag=graph.p_user_to_tag,
        damping=d,
        pool_indices=pool,
        p_user_to_user=graph.p_user_to_user,
        uu_tol=1e-13,
        uu_max_iter=200,
    )
    # Query 2: mixed tag + question
    u2 = compose_online_ppr(
        tag_weights={0: (1.0 - gamma) * 0.25, 1: (1.0 - gamma) * 0.5, 2: (1.0 - gamma) * 0.25},
        question_weights={1: gamma * 0.4, 2: gamma * 0.6},
        per_tag_user_ppr=per_tag_cache,
        p_question_to_user=graph.p_question_to_user,
        p_user_to_tag=graph.p_user_to_tag,
        damping=d,
        pool_indices=pool,
        p_user_to_user=graph.p_user_to_user,
        uu_tol=1e-13,
        uu_max_iter=200,
    )

    assert np.allclose(u0, x_batched[:, 0], atol=1e-9, rtol=0.0)
    assert np.allclose(u1, x_batched[:, 1], atol=1e-9, rtol=0.0)
    assert np.allclose(u2, x_batched[:, 2], atol=1e-9, rtol=0.0)


def test_global_pagerank_dangling_and_normalized_hits() -> None:
    """Verify global_pagerank handles dangling nodes and normalized log-damped HITS is unit L2."""
    # Asker -> Answerer graph: node 3 is highest in-degree authority and is dangling (out-degree 0)
    adj_uu = sparse.csr_matrix(
        np.array(
            [
                [0.0, 1.0, 0.0, 5.0, 0.0],
                [0.0, 0.0, 1.0, 4.0, 0.0],
                [1.0, 0.0, 0.0, 3.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 1.0, 0.0, 2.0, 0.0],
            ],
            dtype=np.float64,
        )
    )
    pr = global_pagerank(adj_uu, damping=0.85, tol=1e-12, max_iter=500)
    assert pr.shape == (5,)
    assert abs(float(pr.sum()) - 1.0) < 1e-8
    assert np.all(pr > 0.0)
    assert int(np.argmax(pr)) == 3

    auth, hub = hits_scores(adj_uu, normalized=True, log_damp=True, tol=1e-12, max_iter=500)
    assert auth.shape == (5,)
    assert hub.shape == (5,)
    assert np.linalg.norm(auth) == pytest.approx(1.0, abs=1e-10)
    assert np.all(auth >= 0.0)
    in_deg = np.asarray(adj_uu.sum(axis=0)).ravel()
    assert np.all(auth[in_deg > 0.0] > 0.0)
    assert auth[3] > 0.0

    # Empty (0x0) and zero-edge graphs
    empty_0 = sparse.csr_matrix((0, 0), dtype=np.float64)
    assert global_pagerank(empty_0).shape == (0,)
    a0, h0 = hits_scores(empty_0, normalized=True, log_damp=True)
    assert a0.shape == (0,) and h0.shape == (0,)

    zero_4 = sparse.csr_matrix((4, 4), dtype=np.float64)
    pr_zero = global_pagerank(zero_4)
    assert np.allclose(pr_zero, np.full(4, 0.25), atol=1e-12)
    az, hz = hits_scores(zero_4, normalized=True, log_damp=True)
    assert np.all(az == 0.0) and np.all(hz == 0.0)


def test_hkpr_and_khop_and_path_decomposition_exact() -> None:
    """Verify HKPR, K-hop, and 4-term PPR path decomposition against explicit matrix powers."""
    graph = _build_hetero_uu_fixture(eta=0.25)
    pool = np.array([3, 0, 4, 2], dtype=np.int64)
    user_rows = graph.user_offset + pool

    tag_seed = sparse.csr_matrix(
        np.array(
            [
                [0.7, 0.3, 0.0],
                [0.0, 0.0, 0.0],
                [0.3, 0.3, 0.4],
            ],
            dtype=np.float64,
        )
    )
    q_seed = sparse.csr_matrix(
        np.array(
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.6, 0.4, 0.0, 0.0],
                [0.25, 0.0, 0.75, 0.0],
            ],
            dtype=np.float64,
        )
    )

    s_full = np.zeros((graph.num_nodes, 3), dtype=np.float64)
    s_full[graph.tag_slice, :] = tag_seed.toarray().T
    s_full[graph.question_slice, :] = q_seed.toarray().T

    # 1. HKPR vs explicit truncated matrix exponential power series
    heat_t = 2.5
    max_k = 40
    hkpr_scores = hkpr_on_pool(
        graph, tag_seed, q_seed, pool, heat_t=heat_t, tol=1e-14, max_iter=max_k, batch_size=2, num_workers=1
    )
    p_t = graph.p_transpose
    term = s_full.copy()
    series_sum = term.copy()
    coeff = 1.0
    for k in range(1, max_k + 1):
        coeff *= heat_t / float(k)
        term = p_t @ term
        series_sum += coeff * term
    expected_hkpr = np.exp(-heat_t) * series_sum[user_rows, :].T
    assert np.allclose(hkpr_scores, expected_hkpr, atol=1e-9, rtol=0.0)

    # 2. K-hop vs explicit sum_{j=1}^k d^j (P^T)^j s for k=1..4
    d_khop = 0.7
    khop_res = khop_on_pool(
        graph, tag_seed, q_seed, pool, max_hops=4, damping=d_khop, batch_size=2, num_workers=1
    )
    cum = np.zeros_like(s_full)
    pow_term = s_full.copy()
    for k in range(1, 5):
        pow_term = d_khop * (p_t @ pow_term)
        cum += pow_term
        assert np.allclose(khop_res[k], cum[user_rows, :].T, atol=1e-11, rtol=0.0)

    # 3. 4-term PPR path decomposition for eta=0.0 and eta=0.25 + empty-tag fallback
    d_ppr = 0.7
    tol = 1e-13
    max_iter = 300
    gamma = 0.4

    for eta_val in (0.0, 0.25):
        g_case = _build_hetero_uu_fixture(eta=eta_val)
        dec = decompose_ppr_paths(
            g_case,
            tag_weights={0: 0.5, 2: 0.5},
            question_weights={0: 0.6, 2: 0.4},
            gamma=gamma,
            damping=d_ppr,
            tol=tol,
            max_iter=max_iter,
        )
        summed = dec["ret_hop1"] + dec["tag_hop2"] + dec["ret_hop2_uu"] + dec["higher_hop3plus"]
        assert np.allclose(dec["total"], summed, atol=1e-14, rtol=0.0)

        pi_single = sparse.csr_matrix([[0.5, 0.0, 0.5]], dtype=np.float64)
        s_single = build_restart_matrix_with_text_seeds(
            pi_single,
            np.array([[0, 2]], dtype=np.int64),
            np.array([[0.6, 0.4]], dtype=np.float64),
            g_case.tag_offset,
            g_case.question_offset,
            g_case.num_nodes,
            gamma=gamma,
        )
        ppr_u = ppr_batch(
            g_case.p_transpose, s_single, damping=d_ppr, tol=tol, max_iter=max_iter, num_workers=1
        )[g_case.user_slice, 0]
        assert np.allclose(dec["total"], ppr_u, atol=1e-9, rtol=0.0)

        if eta_val == 0.0:
            assert np.allclose(dec["ret_hop2_uu"], 0.0, atol=1e-15)
        else:
            assert np.any(dec["ret_hop2_uu"] > 0.0)

        # Empty-tag fallback: 100% weight shifts to question seeds
        dec_empty_t = decompose_ppr_paths(
            g_case,
            tag_weights={},
            question_weights={0: 0.6, 2: 0.4},
            gamma=gamma,
            damping=d_ppr,
            tol=tol,
            max_iter=max_iter,
        )
        assert np.allclose(dec_empty_t["tag_hop2"], 0.0, atol=1e-15)
        s_empty_t = build_restart_matrix_with_text_seeds(
            sparse.csr_matrix((1, g_case.num_tags), dtype=np.float64),
            np.array([[0, 2]], dtype=np.int64),
            np.array([[0.6, 0.4]], dtype=np.float64),
            g_case.tag_offset,
            g_case.question_offset,
            g_case.num_nodes,
            gamma=gamma,
        )
        ppr_empty_t = ppr_batch(
            g_case.p_transpose, s_empty_t, damping=d_ppr, tol=tol, max_iter=max_iter, num_workers=1
        )[g_case.user_slice, 0]
        assert np.allclose(dec_empty_t["total"], ppr_empty_t, atol=1e-9, rtol=0.0)


def test_competition_uu_adj_and_idf_alpha() -> None:
    """Verify competition Loser->Winner U-U edges and smooth IDF alpha interpolation."""
    snapshot_day = 19000
    tau_days = 365.0
    q_days = np.array([18900, 18950, 18980, 18990], dtype=np.int32)
    qt_dense = np.ones((4, 2), dtype=np.float64)
    store, snap = _make_synthetic_store_and_snapshot(
        tags=["t0", "t1"],
        question_days=q_days,
        qt_dense=qt_dense,
        num_users=3,
        snapshot_day=snapshot_day,
    )

    # q0: user 0 posts 2 answers (1.0 and 2.5 -> dedup to 2.5), user 1 posts 4.0 -> edge 0->1
    # q1: user 1 (2.0, acc=0) ties q_raw with user 2 (2.0, acc=1) -> edge 1->2 with 0.5*decay
    # q2: single user 0 posts 2 answers -> no edges, no self-loops
    # q3: user 1 and user 2 tie on both q_raw=3.0 and acc=0 -> no edges
    ans_q_idx = np.array([0, 0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int32)
    ans_u_idx = np.array([0, 0, 1, 1, 2, 0, 0, 1, 2], dtype=np.int32)
    ans_q_raw = np.array([1.0, 2.5, 4.0, 2.0, 2.0, 1.5, 3.0, 3.0, 3.0], dtype=np.float64)
    ans_accepted = np.array([0, 0, 1, 0, 1, 0, 1, 0, 0], dtype=np.int8)

    uu_comp = build_competition_uu_adj(
        store=store,
        snapshot=snap,
        ans_q_idx=ans_q_idx,
        ans_u_idx=ans_u_idx,
        ans_q_raw=ans_q_raw,
        ans_accepted=ans_accepted,
        tau_days=tau_days,
    )
    arr = uu_comp.toarray()
    decay_q0 = float(np.exp(-(snapshot_day - 18900) / tau_days))
    decay_q1 = float(np.exp(-(snapshot_day - 18950) / tau_days))

    assert np.all(uu_comp.diagonal() == 0.0)
    assert uu_comp.nnz == 2
    assert arr[0, 1] == pytest.approx((4.0 - 2.5) * decay_q0, rel=1e-12)
    assert arr[1, 0] == 0.0
    assert arr[1, 2] == pytest.approx(0.5 * decay_q1, rel=1e-12)
    assert arr[2, 1] == 0.0

    # Verify idf_alpha=0.0 / 0.5 / 1.0 interpolation (and zero weight on unseen tag 2)
    q_tags = sparse.csr_matrix([[1.0, 1.0, 1.0]], dtype=np.float64)
    tag_idf = np.array([4.0, 1.0, 0.0], dtype=np.float64)

    pi_0 = build_query_tag_weights(q_tags, tag_idf, idf_alpha=0.0).toarray()[0]
    pi_unif = build_query_tag_weights(q_tags, tag_idf, uniform=True).toarray()[0]
    pi_05 = build_query_tag_weights(q_tags, tag_idf, idf_alpha=0.5).toarray()[0]
    pi_1 = build_query_tag_weights(q_tags, tag_idf, idf_alpha=1.0).toarray()[0]

    assert np.allclose(pi_0, [0.5, 0.5, 0.0], atol=1e-12)
    assert np.allclose(pi_0, pi_unif, atol=1e-12)
    assert np.allclose(pi_05, [2.0 / 3.0, 1.0 / 3.0, 0.0], atol=1e-12)
    assert np.allclose(pi_1, [0.8, 0.2, 0.0], atol=1e-12)
    assert pi_0[0] < pi_05[0] < pi_1[0]
    assert pi_0[1] > pi_05[1] > pi_1[1]


def test_cache_key_backward_compatibility() -> None:
    """Verify default v4 config matches legacy stage cache keys and mutations change keys deterministically."""
    cfg = ExperimentConfig()
    assert cfg.graph == GraphConfig()
    assert cfg.retrieval == RetrievalConfig()

    def _legacy_hash(stage: str, payload: dict) -> str:
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return f"{stage}_{hashlib.sha256(encoded).hexdigest()[:12]}"

    q_payload = {
        "epsilon": cfg.quality.epsilon,
        "beta": cfg.quality.beta,
        "tau_days": cfg.quality.tau_days,
        "smoothing_m": cfg.quality.smoothing_m,
        "cap_vote_horizon": cfg.quality.cap_vote_horizon,
        "vote_horizon_days": cfg.labels.vote_horizon_days,
    }
    g_payload = {
        **q_payload,
        "kappa_multiplier": cfg.graph.kappa_multiplier,
        "include_asker_answerer": cfg.graph.include_asker_answerer,
    }
    p_payload = {
        **g_payload,
        "damping": cfg.graph.damping,
        "ppr_tol": cfg.graph.ppr_tol,
        "ppr_max_iter": cfg.graph.ppr_max_iter,
        "uniform_tag_weights": cfg.graph.uniform_tag_weights,
        "one_hop_only": cfg.graph.one_hop_only,
        "seed_gamma": cfg.retrieval.seed_gamma,
        "top_k": cfg.retrieval.top_k,
        "retrieval_variant": cfg.retrieval.variant,
        "dense_model": None,
    }

    base_q = cache_key_for_stage("quality", cfg)
    base_g = cache_key_for_stage("graph", cfg)
    base_p = cache_key_for_stage("ppr", cfg)
    assert base_q == _legacy_hash("quality", q_payload)
    assert base_g == _legacy_hash("graph", g_payload)
    assert base_p == _legacy_hash("ppr", p_payload)

    graph_mutations = [
        replace(cfg, graph=replace(cfg.graph, tq_temporal=True)),
        replace(cfg, graph=replace(cfg.graph, tq_answered_only=True)),
        replace(cfg, graph=replace(cfg.graph, qu_undecayed=True)),
        replace(cfg, graph=replace(cfg.graph, uu_mode="competition")),
        replace(cfg, graph=replace(cfg.graph, eta=0.25)),
    ]
    seen_graph_keys = {base_g}
    seen_ppr_keys = {base_p}
    for mut_cfg in graph_mutations:
        assert cache_key_for_stage("quality", mut_cfg) == base_q
        gk = cache_key_for_stage("graph", mut_cfg)
        pk = cache_key_for_stage("ppr", mut_cfg)
        assert gk == cache_key_for_stage("graph", mut_cfg)
        assert pk == cache_key_for_stage("ppr", mut_cfg)
        assert gk not in seen_graph_keys
        assert pk not in seen_ppr_keys
        seen_graph_keys.add(gk)
        seen_ppr_keys.add(pk)

    ppr_mutations = [
        replace(cfg, graph=replace(cfg.graph, tag_seed_idf_alpha=0.5)),
        replace(cfg, retrieval=replace(cfg.retrieval, question_seed_tau_days=180.0)),
    ]
    for mut_cfg in ppr_mutations:
        assert cache_key_for_stage("quality", mut_cfg) == base_q
        assert cache_key_for_stage("graph", mut_cfg) == base_g
        pk = cache_key_for_stage("ppr", mut_cfg)
        assert pk == cache_key_for_stage("ppr", mut_cfg)
        assert pk not in seen_ppr_keys
        seen_ppr_keys.add(pk)
