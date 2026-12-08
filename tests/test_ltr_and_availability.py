"""B7 availability features, LambdaRank, and Milestone 7 experiment tests (Section 7)."""

from __future__ import annotations

import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from so_expert_rec.config import RetrievalConfig, SplitsConfig
from so_expert_rec.evaluation import ltr_eval
from so_expert_rec.evaluation.analysis import run_frozen_test_evaluation
from so_expert_rec.evaluation.ltr_eval import (
    FEATURE_NAMES,
    LTRSetting,
    MonthFeatures,
    build_month_features,
    evaluate_scores,
    flatten_training_rows,
    run_milestone7,
    score_month,
    select_setting,
)
from so_expert_rec.evaluation.tuning import evaluate_systems_on_batches, load_eval_queries_by_month
from so_expert_rec.features.availability import (
    compute_days_since_last_answer,
    compute_hour_of_week_share,
    hour_of_week,
)
from so_expert_rec.features.snapshot import PrecomputedStore, month_start_ts
from so_expert_rec.models import ltr
from so_expert_rec.models.ltr import B7Artifact, load_b7_artifact
from tests.test_eval_and_ablations import _build_m5_synthetic_fixture

B5 = ("linear", {"expertise": 0.5, "ppr": 0.5})


def _ts(*args: int) -> float:
    return datetime(*args, tzinfo=timezone.utc).timestamp()


def test_hour_of_week_share_wraps_around_the_week() -> None:
    """Sunday 23:30 and Monday 01:00 are 1.5 h apart; the window is inclusive at 2 h."""
    assert hour_of_week(np.array([_ts(2021, 6, 28)]))[0] == 0.0  # a Monday
    sunday, monday = _ts(2021, 6, 6, 23, 30), _ts(2021, 6, 28, 1, 0)
    snap = month_start_ts("2021-07")

    def share(answer: float, query: float) -> float:
        # User 1's answer is far from every query here, so p0 is 1/2 on a hit and 0 on a miss.
        times = np.array([answer, _ts(2021, 6, 10, 12)])
        return compute_hour_of_week_share(
            np.array([0, 1]), times, np.array([query]), np.array([0]), 2, snap
        )[0, 0]

    hit = (1 + 10 * 0.5) / (1 + 10)
    assert share(sunday, monday) == pytest.approx(hit)
    assert share(monday, sunday) == pytest.approx(hit)
    assert share(sunday, _ts(2021, 6, 28, 1, 30)) == pytest.approx(hit)  # exactly 2 h
    assert share(sunday, _ts(2021, 6, 28, 1, 31)) == 0.0


def test_availability_smoothing_and_users_without_history() -> None:
    snap = month_start_ts("2021-07")
    query = np.array([_ts(2021, 7, 7, 10, 0)])  # Wednesday 10:00
    near, far = _ts(2021, 6, 9, 9, 0), _ts(2021, 6, 11, 22, 0)
    users = np.array([0, 0, 1])
    times = np.array([near, far, far])
    share = compute_hour_of_week_share(users, times, query, np.arange(3), 3, snap)[0]
    p0 = 1.0 / 3.0
    assert share == pytest.approx([(1 + 10 * p0) / 12, 10 * p0 / 11, p0])

    days = compute_days_since_last_answer(users, times, 3, snap)
    assert days[:2] == pytest.approx([(snap - far) / 86400.0] * 2)
    assert np.isnan(days[2])

    empty = np.empty(0)
    share = compute_hour_of_week_share(empty.astype(int), empty, query, np.arange(2), 2, snap)
    assert share == pytest.approx(np.full((1, 2), 4 / 168))
    assert np.isnan(compute_days_since_last_answer(empty.astype(int), empty, 2, snap)).all()


def test_availability_ignores_answers_on_or_after_month_start() -> None:
    """An answer at YYYY-MM-01T00:00:00 or later must not change any availability value."""
    snap = month_start_ts("2021-07")
    query = np.array([_ts(2021, 7, 22, 0, 0)])  # same hour-of-week as 2021-07-01T00:00
    # User 0's answer is off-window, so any leaked answer at the boundary would move the shares.
    users, times = np.array([0, 1]), np.array([_ts(2021, 6, 4, 12), _ts(2021, 6, 30, 23, 59, 59)])
    late_users = np.append(users, [0, 2, 1])
    late_times = np.append(times, [snap, snap + 1, _ts(2021, 7, 21, 23)])

    def features(u: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (
            compute_hour_of_week_share(u, t, query, np.arange(3), 3, snap),
            compute_days_since_last_answer(u, t, 3, snap),
        )

    base, late = features(users, times), features(late_users, late_times)
    np.testing.assert_array_equal(base[0], late[0])
    np.testing.assert_array_equal(base[1], late[1])
    # One second before the boundary does count.
    assert base[1][1] == pytest.approx(1 / 86400.0)


def _january_features(tmp_path: Path, mutate=None) -> MonthFeatures:
    cfg, _ = _build_m5_synthetic_fixture(tmp_path)
    store = PrecomputedStore.load(cfg.paths.processed_dir)
    if mutate is not None:
        mutate(store)
    batches = load_eval_queries_by_month(
        cfg.paths.processed_dir / "eval_queries.parquet",
        cfg.paths.processed_dir / "labels.parquet",
        store.tag_to_idx,
        "2022-01-01",
        "2022-01-31",
    )
    return build_month_features(batches[0], cfg, store, B5)


def test_feature_matrix_ignores_answers_after_the_snapshot(tmp_path: Path) -> None:
    """Retiming and reassigning every answer dated >= 2022-01-01 changes no January feature."""

    def mutate(store: PrecomputedStore) -> None:
        late = store.cum_votes.answer_ts >= month_start_ts("2022-01")
        assert late.any()
        store.cum_votes.answer_ts[late] = month_start_ts("2022-01")
        store.cum_votes.answer_days[late] = int(month_start_ts("2022-01") // 86400)
        store.answer_user_idx[late] = store.user_to_idx[10]

    base = _january_features(tmp_path / "a")
    mutated = _january_features(tmp_path / "b", mutate)
    np.testing.assert_array_equal(base.x, mutated.x)


def test_feature_matrix_contents(tmp_path: Path) -> None:
    m = _january_features(tmp_path)
    assert m.x.dtype == np.float32
    assert m.x.shape == (2, len(m.pool_user_ids), len(FEATURE_NAMES))
    assert np.isfinite(m.x).all()
    pos = {int(u): p for p, u in enumerate(m.pool_user_ids)}
    assert m.labels[0, pos[10]] == 2 and m.labels[0, pos[20]] == 1
    days = m.x[0, pos[40], FEATURE_NAMES.index("days_since_last_answer")]
    assert days == pytest.approx((_ts(2022, 1, 1) - _ts(2021, 11, 15, 10)) / 86400.0)
    # The fixture's default gamma > 0, so question seeds must differ from tag-only PPR.
    tag, seeded = FEATURE_NAMES.index("b4w_ppr"), FEATURE_NAMES.index("question_ppr")
    assert not np.allclose(m.x[:, :, tag], m.x[:, :, seeded])


def _synthetic_month(asker_pos: list[int], labels: list[list[int]]) -> MonthFeatures:
    lab = np.asarray(labels, dtype=np.int8)
    b, p = lab.shape
    x = np.zeros((b, p, len(FEATURE_NAMES)), dtype=np.float32)
    x[:, :, 0] = np.arange(b * p).reshape(b, p)
    uids = np.arange(100, 100 + p)
    return MonthFeatures(
        month="2021-07",
        question_ids=np.arange(b),
        pool_user_ids=uids,
        asker_pos=np.asarray(asker_pos),
        ground_truth=[{int(uids[j]): int(r) for j, r in enumerate(row) if r} for row in lab],
        tie_keys=np.zeros((b, p)),
        x=x,
        labels=lab,
        reference_scores={},
        b6_base=x[:, :, 0].astype(np.float64),
    )


def test_asker_is_excluded_from_training_rows_and_ranking() -> None:
    # Query 0: asker at 1. Query 1: no positive left. Query 2: asker not in the pool.
    m = _synthetic_month([1, 2, -1], [[2, 0, 0], [0, 0, 0], [0, 1, 0]])
    x, y, sizes, init = flatten_training_rows([m], [FEATURE_NAMES[0]], base="b6")
    assert sizes.tolist() == [2, 3]
    assert x[:, 0].tolist() == [0, 2, 6, 7, 8]
    assert y.tolist() == [2, 0, 0, 1, 0]
    assert init.tolist() == [0, 2, 6, 7, 8]

    scores = np.zeros((3, 3))
    scores[0, 1] = 100.0  # the asker would win query 0
    metrics, _ = evaluate_scores([replace(m, tie_keys=np.tile([3.0, 2.0, 1.0], (3, 1)))], [scores])
    assert metrics["ndcg@10"][0] == pytest.approx(1.0)


def _toy_data(n_groups: int = 60, size: int = 20) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.random((n_groups * size, 2)).astype(np.float32)
    y = np.zeros(len(x), dtype=np.int32)
    for g in range(n_groups):
        order = g * size + np.argsort(-x[g * size : (g + 1) * size, 0])
        y[order[0]], y[order[1]] = 2, 1
    return x, y, np.full(n_groups, size)


def test_lambdarank_learns_toy_ranking_and_is_deterministic(tmp_path: Path) -> None:
    pytest.importorskip("lightgbm")
    x, y, sizes = _toy_data()

    def train() -> ltr.LTRModel:
        return ltr.train_b7_lambdarank(x, y, sizes, ["signal", "noise"], num_iterations=60)

    model = train()
    scores = ltr.predict_b7_scores(model, x)
    top = scores.reshape(60, 20).argmax(axis=1)
    assert (y.reshape(60, 20)[np.arange(60), top] > 0).mean() > 0.9
    assert next(iter(ltr.feature_importance(model))) == "signal"

    np.testing.assert_array_equal(scores, ltr.predict_b7_scores(train(), x))
    ltr.save_ltr_model(model, tmp_path / "m.txt")
    loaded = ltr.load_ltr_model(tmp_path / "m.txt")
    assert loaded.feature_names == ["signal", "noise"]
    np.testing.assert_allclose(scores, ltr.predict_b7_scores(loaded, x))

    with pytest.raises(ValueError, match="features"):
        ltr.predict_b7_scores(model, x[:, :1])


def test_missing_lightgbm_gives_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "lightgbm", None)
    x, y, sizes = _toy_data(2)
    with pytest.raises(ImportError, match="--extra ltr"):
        ltr.train_b7_lambdarank(x, y, sizes, ["a", "b"])


def test_select_setting_prefers_the_simpler_of_tied_settings() -> None:
    rng = np.random.default_rng(1)
    simple = LTRSetting("none", "z", 4, 500, 20)
    worse_iterations = replace(simple, iterations=5)
    complex_ = LTRSetting("b6", "z+raw", 16, 100, 100)
    noise = rng.normal(0.3, 0.1, 200)
    tied = {
        worse_iterations: noise - 0.1,
        simple: noise,
        complex_: noise + rng.normal(0.001, 0.1, 200),
    }
    assert select_setting(tied, 500, 0.05, 42)[0] == simple
    clear = {simple: noise, complex_: noise + 0.05}
    chosen, table = select_setting(clear, 500, 0.05, 42)
    assert chosen == complex_ and len(table) == 2


def test_run_milestone7_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Runs on synthetic data, reproduces B3/B5/B6, and refuses to reach into the test split."""
    pytest.importorskip("lightgbm")
    cfg, _ = _build_m5_synthetic_fixture(tmp_path)
    # Reuse the fixture's labeled 2022 months as "months 1-4" and its 2023 ones as "months 5-6".
    # gamma = 0 exercises the question-seeded PPR fallback of the real tuned config.
    cfg = replace(
        cfg,
        retrieval=RetrievalConfig(seed_gamma=0.0),
        splits=SplitsConfig(
            val_tune_start="2022-01-01",
            val_tune_end="2022-02-28",
            val_check_start="2023-07-01",
            val_check_end="2023-08-31",
            test_main_start="2024-01-01",
        ),
    )
    grid = {
        "base": ("none", "b6"), "feature_set": ("z",), "num_leaves": (4,), "min_data_in_leaf": (1,)
    }
    monkeypatch.setattr(ltr_eval, "GRID", grid)
    monkeypatch.setattr(ltr_eval, "ITERATIONS", (2, 4))
    out = tmp_path / "out"

    run_milestone7(cfg, B5, out, cv_only=True)
    assert not (out / "milestone7_ltr.json").exists()

    res = run_milestone7(cfg, B5, out)
    assert (out / "milestone7_ltr.json").is_file()
    assert res["decision"] in ("adopt", "reject")
    assert res["decision"] == ("adopt" if res["months_5_6"]["primary_B7_vs_B6"]["ci"][0] > 0 else "reject")
    assert set(res["months_5_6"]["systems"]) == {"B3", "B5", "B6", "B7", "B7_no_avail"}
    assert max(max(g.values()) for g in res["reproduction_max_abs_gap"].values()) == 0.0

    leaky = replace(cfg, splits=replace(cfg.splits, test_main_start="2023-08-01"))
    with pytest.raises(ValueError, match="test split"):
        run_milestone7(leaky, B5, out)


def test_chunked_memmap_features_match_in_memory_and_bypass_2gb_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, _ = _build_m5_synthetic_fixture(tmp_path)
    store = PrecomputedStore.load(cfg.paths.processed_dir)
    batches = load_eval_queries_by_month(
        cfg.paths.processed_dir / "eval_queries.parquet",
        cfg.paths.processed_dir / "labels.parquet",
        store.tag_to_idx,
        "2022-01-01",
        "2022-01-31",
    )
    in_mem = build_month_features(batches[0], cfg, store, B5, query_chunk_size=100)

    monkeypatch.setattr(ltr_eval, "MAX_MONTH_MATRIX_BYTES", 100)
    with pytest.raises(MemoryError, match="memmap_dir"):
        build_month_features(batches[0], cfg, store, B5)

    mm_dir = tmp_path / "mm"
    chunked = build_month_features(
        batches[0], cfg, store, B5, query_chunk_size=1, memmap_dir=mm_dir
    )
    assert isinstance(chunked.x, np.memmap)
    assert isinstance(chunked.b6_base, np.memmap)
    np.testing.assert_allclose(chunked.x, in_mem.x, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(chunked.b6_base, in_mem.b6_base, rtol=1e-8, atol=1e-9)
    for sys_name in ("B3", "B5", "B6"):
        np.testing.assert_allclose(
            chunked.reference_scores[sys_name],
            in_mem.reference_scores[sys_name],
            rtol=1e-8,
            atol=1e-9,
        )


def test_evaluate_systems_b7_matches_ltr_eval_exact(tmp_path: Path) -> None:
    pytest.importorskip("lightgbm")
    cfg, _ = _build_m5_synthetic_fixture(tmp_path)
    store = PrecomputedStore.load(cfg.paths.processed_dir)
    jan_batches = load_eval_queries_by_month(
        cfg.paths.processed_dir / "eval_queries.parquet",
        cfg.paths.processed_dir / "labels.parquet",
        store.tag_to_idx,
        "2022-01-01",
        "2022-01-31",
    )
    jan_feat = build_month_features(jan_batches[0], cfg, store, B5)

    for base in ("none", "b6"):
        setting = LTRSetting(base=base, feature_set="z", num_leaves=4, min_data_in_leaf=1, iterations=4)
        model = ltr_eval.train_setting([jan_feat], setting)
        art = B7Artifact(model=model, base=base, iterations=4, b2_tau_days=cfg.baselines.b2_tau_days)

        expected, _ = evaluate_scores([jan_feat], [score_month(model, jan_feat, base, iterations=4)])
        got = evaluate_systems_on_batches(
            jan_batches,
            cfg,
            store,
            cfg.paths.processed_dir,
            cfg.paths.snapshots_dir,
            systems=("B3", "B5", "B6", "B7"),
            b5_fusion_override=B5,
            query_chunk_size=1,
            b7_artifact=art,
        )
        for metric in ltr_eval.METRICS:
            gap = float(np.abs(got["per_query"]["B7"][metric] - expected[metric]).max())
            assert gap < 1e-12


def test_evaluate_systems_b7_has_no_point_in_time_leakage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutating answers dated >= 2022-01-01 must not alter January B7 features or metrics."""
    pytest.importorskip("lightgbm")
    from so_expert_rec.evaluation import tuning as tuning_mod

    captured_features: list[np.ndarray] = []
    orig_predict = tuning_mod.predict_b7_scores

    def _spy_predict(model, features, num_iterations=None, init_scores=None):
        captured_features.append(features.copy())
        return orig_predict(model, features, num_iterations=num_iterations, init_scores=init_scores)

    monkeypatch.setattr(tuning_mod, "predict_b7_scores", _spy_predict)

    cfg_a, _ = _build_m5_synthetic_fixture(tmp_path / "a")
    store_a = PrecomputedStore.load(cfg_a.paths.processed_dir)
    batches_a = load_eval_queries_by_month(
        cfg_a.paths.processed_dir / "eval_queries.parquet",
        cfg_a.paths.processed_dir / "labels.parquet",
        store_a.tag_to_idx,
        "2022-01-01",
        "2022-01-31",
    )
    feat_a = build_month_features(batches_a[0], cfg_a, store_a, B5)
    setting = LTRSetting(base="b6", feature_set="z+raw", num_leaves=4, min_data_in_leaf=1, iterations=4)
    model = ltr_eval.train_setting([feat_a], setting)
    art = B7Artifact(model=model, base="b6", iterations=4, b2_tau_days=cfg_a.baselines.b2_tau_days)

    res_a = evaluate_systems_on_batches(
        batches_a,
        cfg_a,
        store_a,
        cfg_a.paths.processed_dir,
        cfg_a.paths.snapshots_dir,
        systems=("B7",),
        b5_fusion_override=B5,
        b7_artifact=art,
    )
    feats_a = np.vstack(captured_features)
    captured_features.clear()

    cfg_b, _ = _build_m5_synthetic_fixture(tmp_path / "b")
    store_b = PrecomputedStore.load(cfg_b.paths.processed_dir)
    late = store_b.cum_votes.answer_ts >= month_start_ts("2022-01")
    assert late.any()
    store_b.cum_votes.answer_ts[late] = month_start_ts("2022-01")
    store_b.cum_votes.answer_days[late] = int(month_start_ts("2022-01") // 86400)
    store_b.answer_user_idx[late] = store_b.user_to_idx[10]
    batches_b = load_eval_queries_by_month(
        cfg_b.paths.processed_dir / "eval_queries.parquet",
        cfg_b.paths.processed_dir / "labels.parquet",
        store_b.tag_to_idx,
        "2022-01-01",
        "2022-01-31",
    )
    res_b = evaluate_systems_on_batches(
        batches_b,
        cfg_b,
        store_b,
        cfg_b.paths.processed_dir,
        cfg_b.paths.snapshots_dir,
        systems=("B7",),
        b5_fusion_override=B5,
        b7_artifact=art,
    )
    feats_b = np.vstack(captured_features)
    np.testing.assert_array_equal(feats_a, feats_b)
    for metric in ltr_eval.METRICS:
        np.testing.assert_array_equal(res_a["per_query"]["B7"][metric], res_b["per_query"]["B7"][metric])


def test_frozen_test_evaluation_with_b7_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("lightgbm")
    cfg, _ = _build_m5_synthetic_fixture(tmp_path)
    cfg = replace(
        cfg,
        retrieval=RetrievalConfig(seed_gamma=0.0),
        splits=SplitsConfig(
            val_tune_start="2022-01-01",
            val_tune_end="2022-02-28",
            val_check_start="2023-07-01",
            val_check_end="2023-08-31",
            test_main_start="2024-01-01",
        ),
    )
    monkeypatch.setattr(
        ltr_eval,
        "GRID",
        {"base": ("b6",), "feature_set": ("z",), "num_leaves": (4,), "min_data_in_leaf": (1,)},
    )
    monkeypatch.setattr(ltr_eval, "ITERATIONS", (2, 4))
    ltr_out = tmp_path / "ltr_out"
    run_milestone7(cfg, B5, ltr_out)
    art = load_b7_artifact(ltr_out / "milestone7_b7_model.txt")
    assert art.base == "b6"

    # Evaluate frozen test using the 2023 labeled months as test_main
    test_cfg = replace(
        cfg,
        splits=SplitsConfig(
            test_main_start="2023-07-01",
            test_main_end="2023-08-31",
            test_shift_start=None,
            test_shift_end=None,
        ),
    )
    test_out = tmp_path / "test_out"
    report = run_frozen_test_evaluation(
        frozen_config=test_cfg,
        snapshots_dir=test_cfg.paths.snapshots_dir,
        output_dir=test_out,
        b5_fusion_override=B5,
        run_shift=False,
        run_latency_benchmark=False,
        b7_artifact=art,
    )
    main_sec = report["test_main"]
    assert "B7" in main_sec["systems"]
    assert all("B7" in rec["systems"] for rec in main_sec["per_month"])
    assert "B7_vs_B6" in main_sec["diagnostics"]
    assert set(main_sec["hypotheses_holm"]) == {"H1", "H2", "H3", "H4"}
    assert "B7" in (test_out / "test_main_systems.csv").read_text(encoding="utf-8")
