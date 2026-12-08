"""Milestone 8 unit & integration tests: explanations, leakage, online PPR parity, and FastAPI demo."""

from __future__ import annotations

import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from so_expert_rec.demo.api import create_app
from so_expert_rec.demo.service import OnlineRecommender
from so_expert_rec.features.expertise import build_query_tag_weights
from so_expert_rec.features.snapshot import (
    PrecomputedStore,
    build_or_load_bm25_snapshot,
    build_or_load_graph_snapshot,
    build_or_load_snapshot,
    month_start_day,
)
from so_expert_rec.models.baselines import score_b4_ppr, score_b6_ppr_with_text
from so_expert_rec.models.candidates import build_shared_candidate_pool
from so_expert_rec.models.explain import (
    CC_BY_SA_LICENSE,
    CC_BY_SA_URL,
    SnapshotExplanationIndex,
    explain_recommendation,
)
from so_expert_rec.retrieval.bm25 import retrieve_bm25_batch
from tests.test_eval_and_ablations import _build_m5_synthetic_fixture


def _build_jan2022_recommender(tmp_path: Path) -> tuple[OnlineRecommender, PrecomputedStore]:
    cfg, store = _build_m5_synthetic_fixture(tmp_path)
    rec = OnlineRecommender.from_config(
        cfg,
        month="2022-01",
        b5_fusion=("linear", {"expertise": 0.5, "ppr": 0.5}),
        site_base_url="https://stackoverflow.com",
    )
    return rec, store


def test_explain_recommendation_tags_answers_and_links(tmp_path: Path) -> None:
    cfg, store = _build_m5_synthetic_fixture(tmp_path)
    snap = build_or_load_snapshot(
        "2022-01", cfg, cfg.paths.processed_dir, cfg.paths.snapshots_dir, store=store
    )
    titles = {1: "PyTorch tensor shape mismatch", 3: "PyTorch CUDA out of memory", 7: "PyTorch GPU memory leak"}
    idx = SnapshotExplanationIndex.from_store(
        store, snap, cfg, question_titles=titles, site_base_url="https://stackoverflow.com"
    )
    pi = {"pytorch": 0.4, "cuda": 0.6}

    # Alice (uid=10) answered Q3 (retrieved) and Q7 (fallback)
    exp = explain_recommendation(
        user_id=10,
        query_tag_weights=pi,
        snapshot=idx,
        retrieved_questions=[(3, 0.91)],
        top_tags=2,
        top_answers=2,
    )
    assert exp.user_id == 10
    assert exp.user_url == "https://stackoverflow.com/users/10"
    assert len(exp.top_tag_contributions) == 2
    assert {t for t, _ in exp.top_tag_contributions} == {"pytorch", "cuda"}
    assert exp.top_tag_contributions[0][1] >= exp.top_tag_contributions[1][1] > 0.0

    # First evidence answer must come from retrieved question 3, second from snapshot fallback
    assert len(exp.evidence_answers) == 2
    first = exp.evidence_answers[0]
    assert first.question_id == 3
    assert first.answer_id == 1003
    assert first.question_title == "PyTorch CUDA out of memory"
    assert first.score_at_snapshot == 2
    assert first.accepted is True
    assert first.similarity == pytest.approx(0.91)
    assert first.question_url == "https://stackoverflow.com/q/3"
    assert first.answer_url == "https://stackoverflow.com/a/1003"

    second = exp.evidence_answers[1]
    assert second.similarity == 0.0
    assert second.question_id != 3
    assert exp.recent_answer_days_ago == snap.snapshot_day - int(snap.user_last_answer_day[store.user_to_idx[10]])
    assert "Top tag expertise" in exp.summary


def test_explain_has_no_point_in_time_leakage(tmp_path: Path) -> None:
    """Answers, votes, and acceptances dated >= YYYY-MM-01 must never change snapshot explanations."""
    cfg_a, store_a = _build_m5_synthetic_fixture(tmp_path / "a")
    snap_a = build_or_load_snapshot(
        "2022-01", cfg_a, cfg_a.paths.processed_dir, cfg_a.paths.snapshots_dir, store=store_a
    )
    titles_a = {int(qid): f"Title {int(qid)}" for qid in store_a.question_ids}
    idx_a = SnapshotExplanationIndex.from_store(store_a, snap_a, cfg_a, question_titles=titles_a)

    # In fixture b, retime future answers right onto the boundary 2022-01-01 and inject a post-boundary
    # acceptance + upvote on Bob's (uid=20) historical answer 1014 (on question 8)
    cfg_b, store_b = _build_m5_synthetic_fixture(tmp_path / "b")
    jan_day = month_start_day("2022-01")
    jan_ts = datetime(2022, 1, 1, 0, 0).timestamp()
    late_ans = store_b.cum_votes.answer_days >= jan_day
    assert late_ans.any()
    store_b.cum_votes.answer_days[late_ans] = jan_day
    store_b.cum_votes.answer_ts[late_ans] = jan_ts
    store_b.answer_user_idx[late_ans] = store_b.user_to_idx[20]

    # Set Bob's answer 1014 (index lookup) first_accept_day right on jan_day (must NOT count for 2022-01)
    bob_a_idx = int(np.flatnonzero(store_b.cum_votes.answer_ids == 1014)[0])
    store_b.cum_votes.first_accept_day[bob_a_idx] = jan_day

    snap_b = build_or_load_snapshot(
        "2022-01", cfg_b, cfg_b.paths.processed_dir, cfg_b.paths.snapshots_dir, store=store_b
    )
    idx_b = SnapshotExplanationIndex.from_store(store_b, snap_b, cfg_b, question_titles=titles_a)

    # Verify future questions (>= snapshot) are excluded from titles
    assert all(int(qid) in set(map(int, store_a.question_ids[: snap_a.num_questions])) for qid in idx_b.question_titles)

    for uid in (10, 20, 30, 40):
        exp_a = explain_recommendation(uid, {"pytorch": 1.0}, idx_a, [(8, 0.8), (3, 0.6)])
        exp_b = explain_recommendation(uid, {"pytorch": 1.0}, idx_b, [(8, 0.8), (3, 0.6)])
        assert exp_a.top_tag_contributions == exp_b.top_tag_contributions
        assert exp_a.evidence_answers == exp_b.evidence_answers
        assert exp_a.recent_answer_days_ago == exp_b.recent_answer_days_ago


def test_online_recommender_matches_batched_ppr_exact(tmp_path: Path) -> None:
    rec, store = _build_jan2022_recommender(tmp_path)
    cfg = rec.config
    snap = rec.snapshot
    graph = build_or_load_graph_snapshot(
        "2022-01", cfg, cfg.paths.processed_dir, cfg.paths.snapshots_dir, store=store, snapshot=snap
    )
    pool = build_shared_candidate_pool(
        snap.user_last_answer_day, snap.snapshot_day, cfg.candidates.activity_window_days
    )

    title = "PyTorch CUDA out of memory training"
    body = "<p>cuda oom backward pass</p>"
    tags = ["pytorch", "cuda"]

    # Build matching sparse pi_mat
    cols = [store.tag_to_idx[t] for t in tags]
    q_tag_mat = sparse.csr_matrix((np.ones(len(cols)), ([0] * len(cols), cols)), shape=(1, len(store.tags)))
    pi_mat = build_query_tag_weights(q_tag_mat, snap.expertise.tag_idf, uniform=cfg.graph.uniform_tag_weights)
    tag_weights_idx = {int(c): float(v) for c, v in zip(pi_mat.indices, pi_mat.data)}

    # 1. B4w parity
    online_b4w = rec._score_ppr_online(pi_mat, tag_weights_idx)
    batched_b4w = score_b4_ppr(
        pi_mat, graph, pool, damping=cfg.graph.damping, tol=cfg.graph.ppr_tol, max_iter=cfg.graph.ppr_max_iter
    )
    np.testing.assert_allclose(online_b4w, batched_b4w, rtol=1e-10, atol=1e-10)

    # 2. B6 question-seeded PPR parity
    bm25 = build_or_load_bm25_snapshot(
        "2022-01", cfg.paths.processed_dir, cfg.paths.snapshots_dir, store=store, snapshot=snap
    )
    r_idx, r_scores = retrieve_bm25_batch(bm25, [f"{title} cuda oom backward pass"], top_k=cfg.retrieval.top_k)
    online_b6_ppr = rec._score_ppr_online(
        pi_mat, tag_weights_idx, r_idx=r_idx, r_scores=r_scores, gamma=cfg.retrieval.seed_gamma
    )
    batched_b6_ppr = score_b6_ppr_with_text(
        pi_mat,
        r_idx,
        r_scores,
        graph,
        pool,
        gamma=cfg.retrieval.seed_gamma,
        damping=cfg.graph.damping,
        tol=cfg.graph.ppr_tol,
        max_iter=cfg.graph.ppr_max_iter,
    )
    np.testing.assert_allclose(online_b6_ppr, batched_b6_ppr, rtol=1e-6, atol=1e-7)

    # 2b. Tight tolerance confirms machine-level linearity parity (< 1e-10)
    tight_cfg = replace(cfg, graph=replace(cfg.graph, ppr_tol=1e-12, ppr_max_iter=200))
    tight_rec = OnlineRecommender.from_config(tight_cfg, month="2022-01", use_cache=False, store=store)
    tight_online = tight_rec._score_ppr_online(
        pi_mat, tag_weights_idx, r_idx=r_idx, r_scores=r_scores, gamma=tight_cfg.retrieval.seed_gamma
    )
    tight_batched = score_b6_ppr_with_text(
        pi_mat,
        r_idx,
        r_scores,
        graph,
        pool,
        gamma=tight_cfg.retrieval.seed_gamma,
        damping=tight_cfg.graph.damping,
        tol=1e-12,
        max_iter=200,
    )
    np.testing.assert_allclose(tight_online, tight_batched, rtol=1e-10, atol=1e-10)

    # 3. End-to-end recommend(): Alice (uid=10) beats Bob (uid=20), asker exclusion & unseen tags work
    res = rec.recommend(title=title, body=body, tags=["pytorch", "cuda", "brand_new_tag"], system="B6", top_k=4)
    uids = [r["user_id"] for r in res["recommendations"]]
    assert uids[0] == 10
    assert res["query"]["matched_tags"] == ["pytorch", "cuda"]
    assert res["query"]["unseen_tags"] == ["brand_new_tag"]
    assert res["attribution"]["license"] == CC_BY_SA_LICENSE

    excluded = rec.recommend(
        title=title, body=body, tags=tags, system="B6", top_k=4, asker_user_id=10
    )
    assert 10 not in [r["user_id"] for r in excluded["recommendations"]]


def test_missing_fastapi_gives_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "fastapi", None)
    with pytest.raises(ImportError, match="--extra demo"):
        create_app()


def test_fastapi_endpoints_and_cc_by_sa_attribution(tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    rec, _ = _build_jan2022_recommender(tmp_path)
    app = create_app(recommender=rec)
    client = TestClient(app)

    # 1. Root UI
    ui_res = client.get("/")
    assert ui_res.status_code == 200
    assert CC_BY_SA_LICENSE in ui_res.text
    assert CC_BY_SA_URL in ui_res.text

    # 2. Health
    h_res = client.get("/health")
    assert h_res.status_code == 200
    h_json = h_res.json()
    assert h_json["status"] == "ok"
    assert h_json["snapshot_month"] == "2022-01"
    assert h_json["attribution"]["license"] == CC_BY_SA_LICENSE

    # 3. Tags autocomplete
    t_res = client.get("/api/tags", params={"q": "py", "limit": 5})
    assert t_res.status_code == 200
    assert any(item["tag"] == "pytorch" for item in t_res.json()["tags"])

    # 4. Recommendation endpoint
    r_res = client.post(
        "/api/recommend",
        json={
            "title": "PyTorch CUDA out of memory",
            "body": "cuda oom backward pass",
            "tags": ["pytorch", "cuda"],
            "system": "B6",
            "top_k": 3,
        },
    )
    assert r_res.status_code == 200
    body = r_res.json()
    assert body["attribution"]["license"] == CC_BY_SA_LICENSE
    assert body["attribution"]["license_url"] == CC_BY_SA_URL
    assert body["recommendations"][0]["user_id"] == 10
    assert body["recommendations"][0]["user_url"] == "https://stackoverflow.com/users/10"
    assert body["recommendations"][0]["evidence_answers"][0]["answer_url"].startswith("https://stackoverflow.com/a/")
    assert body["recommendations"][0]["evidence_answers"][0]["question_url"].startswith("https://stackoverflow.com/q/")

    # 5. Invalid inputs return 400 / 422
    empty_res = client.post("/api/recommend", json={"title": "  ", "body": "", "tags": []})
    assert empty_res.status_code == 400
    bad_sys = client.post("/api/recommend", json={"title": "help", "system": "B99"})
    assert bad_sys.status_code == 422
