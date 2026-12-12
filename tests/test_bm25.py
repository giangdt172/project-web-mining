"""BM25 per-snapshot retrieval and point-in-time index leakage tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from so_expert_rec.config import ExperimentConfig
from so_expert_rec.features.snapshot import (
    PrecomputedStore,
    build_or_load_bm25_snapshot,
    build_or_load_snapshot,
)
from so_expert_rec.retrieval.bm25 import build_bm25_index, load_bm25_index, retrieve_bm25_batch
from tests.test_point_in_time_leakage import _build_leakage_fixture


def test_bm25_index_retrieve_save_load_and_empty_queries(tmp_path: Path) -> None:
    """Verify bm25s index ranking, zero-score masking (-1), save/load round-trip, and empty edge cases."""
    corpus = [
        "pytorch cuda out of memory error during backward pass RuntimeError",
        "keras sequential model fit validation loss nan",
        "tensorflow dataset prefetch pipeline performance",
    ]
    idx_dir = tmp_path / "bm25_cache"
    idx = build_bm25_index(corpus, index_dir=idx_dir)
    assert idx.num_docs == 3

    queries = ["cuda out of memory RuntimeError", "unmatchedxyztoken", ""]
    docs, scores = retrieve_bm25_batch(idx, queries, top_k=5)
    assert docs.shape == (3, 3)
    assert docs[0, 0] == 0
    assert scores[0, 0] > 0.0
    assert np.all(docs[1] == -1) and np.all(scores[1] == 0.0)
    assert np.all(docs[2] == -1) and np.all(scores[2] == 0.0)

    reloaded = load_bm25_index(idx_dir)
    docs2, scores2 = retrieve_bm25_batch(reloaded, queries, top_k=5)
    assert np.array_equal(docs, docs2)
    assert np.allclose(scores, scores2)

    empty_idx = build_bm25_index([], index_dir=tmp_path / "empty_bm25")
    ed, es = retrieve_bm25_batch(empty_idx, ["cuda"], top_k=5)
    assert ed.shape == (1, 0) and es.shape == (1, 0)
    assert load_bm25_index(tmp_path / "empty_bm25").num_docs == 0


def test_bm25_snapshot_point_in_time_no_leakage(tmp_path: Path) -> None:
    """Verify BM25 snapshot S_{2021-07} strictly indexes < 2021-07-01 questions (Q2 excluded until 2021-08)."""
    _, processed_dir = _build_leakage_fixture(tmp_path)
    store = PrecomputedStore.load(processed_dir)
    cfg = ExperimentConfig()
    snap_dir = tmp_path / "snapshots"

    snap_jul = build_or_load_snapshot("2021-07", cfg, processed_dir, snap_dir, store=store, use_cache=True)
    bm25_jul = build_or_load_bm25_snapshot("2021-07", processed_dir, snap_dir, store=store, snapshot=snap_jul)
    assert bm25_jul.num_docs == 1

    docs_jul, scores_jul = retrieve_bm25_batch(bm25_jul, ["Initial title"], top_k=5)
    assert np.all(docs_jul == -1) and np.all(scores_jul == 0.0)

    snap_aug = build_or_load_snapshot("2021-08", cfg, processed_dir, snap_dir, store=store, use_cache=True)
    bm25_aug = build_or_load_bm25_snapshot("2021-08", processed_dir, snap_dir, store=store, snapshot=snap_aug)
    assert bm25_aug.num_docs == 2
    docs_aug, scores_aug = retrieve_bm25_batch(bm25_aug, ["Initial title"], top_k=5)
    assert docs_aug[0, 0] == 1 and scores_aug[0, 0] > 0.0
