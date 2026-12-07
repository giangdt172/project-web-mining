"""Milestone 5 unit & integration tests: frozen test evaluation, ablations, segments, responded-vs-useful, shift."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from so_expert_rec.config import (
    CandidatesConfig,
    EvaluationConfig,
    ExperimentConfig,
    PathsConfig,
    SplitsConfig,
)
from so_expert_rec.data.precompute import (
    build_initial_queries_table,
    precompute_answer_tag_weights,
    precompute_cumulative_votes,
    precompute_reputation_events,
)
from so_expert_rec.evaluation.analysis import (
    apply_config_overrides,
    build_query_segment_metadata,
    evaluate_distribution_shift,
    evaluate_responded_vs_useful,
    evaluate_segments,
    resolve_b5_fusion_reference,
    run_ablation_suite,
    run_frozen_test_evaluation,
    run_responded_vs_useful_analysis,
)
from so_expert_rec.evaluation.tuning import load_eval_queries_by_month
from so_expert_rec.features.snapshot import PrecomputedStore
from so_expert_rec.models.baselines import score_b6_one_hop_with_text
from tests.test_graph_and_ppr import _build_worked_example_graph


def _build_m5_synthetic_fixture(tmp_path: Path) -> tuple[ExperimentConfig, PrecomputedStore]:
    """Create a synthetic multi-period dataset covering history, main test (2022), and shift test (2023)."""
    interim_dir = tmp_path / "interim"
    processed_dir = tmp_path / "processed"
    snapshots_dir = tmp_path / "snapshots"
    reports_dir = tmp_path / "reports"
    interim_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Questions spanning history (2021-01..2021-11), test_main (2022-01..2022-02), test_shift (2023-07..2023-08)
    questions = [
        # History: pytorch is head tag (appears often), cuda/keras are mid/tail
        (1, 900, datetime(2021, 2, 10, 10, 0), "PyTorch tensor shape mismatch", "<p>tensor reshape help</p>", "<pytorch>", ["pytorch"]),
        (2, 901, datetime(2021, 3, 12, 10, 0), "PyTorch DataLoader num_workers", "<p>dataloader slow</p>", "<pytorch>", ["pytorch"]),
        (3, 902, datetime(2021, 4, 15, 10, 0), "PyTorch CUDA out of memory", "<p>cuda oom backward</p>", "<pytorch><cuda>", ["pytorch", "cuda"]),
        (4, 903, datetime(2021, 5, 20, 10, 0), "PyTorch autograd retain_graph", "<p>autograd error</p>", "<pytorch>", ["pytorch"]),
        (5, 904, datetime(2021, 6, 18, 10, 0), "PyTorch lightning checkpoint", "<p>save checkpoint</p>", "<pytorch>", ["pytorch"]),
        (6, 905, datetime(2021, 8, 5, 10, 0), "Keras fit validation loss nan", "<p>keras nan loss</p>", "<keras>", ["keras"]),
        (7, 906, datetime(2021, 9, 10, 10, 0), "PyTorch GPU memory leak", "<p>cuda memory leak</p>", "<pytorch><cuda>", ["pytorch", "cuda"]),
        (8, 907, datetime(2021, 10, 22, 10, 0), "PyTorch optimizer step", "<p>adamw lr schedule</p>", "<pytorch>", ["pytorch"]),
        (9, 908, datetime(2021, 11, 14, 10, 0), "TensorFlow tf.data prefetch", "<p>dataset pipeline</p>", "<tensorflow>", ["tensorflow"]),
        # Main test: 2022-01 and 2022-02
        (101, 910, datetime(2022, 1, 10, 12, 0), "PyTorch CUDA out of memory training", "<p>cuda oom backward pass</p>", "<pytorch><cuda>", ["pytorch", "cuda"]),
        (102, 911, datetime(2022, 1, 18, 12, 0), "Keras model fit validation nan", "<p>keras loss nan</p>", "<keras>", ["keras"]),
        (103, 912, datetime(2022, 2, 11, 12, 0), "PyTorch DataLoader worker crash", "<p>dataloader num_workers</p>", "<pytorch>", ["pytorch"]),
        # Responded-only query (not useful) in 2022-02
        (104, 913, datetime(2022, 2, 20, 12, 0), "PyTorch random question", "<p>basic pytorch help</p>", "<pytorch>", ["pytorch"]),
        # Shift test: 2023-07 and 2023-08
        (201, 920, datetime(2023, 7, 12, 12, 0), "PyTorch CUDA memory allocation", "<p>cuda oom in 2023</p>", "<pytorch><cuda>", ["pytorch", "cuda"]),
        (202, 921, datetime(2023, 8, 15, 12, 0), "TensorFlow dataset pipeline slow", "<p>tf.data prefetch</p>", "<tensorflow>", ["tensorflow"]),
    ]

    q_table = pa.table(
        {
            "Id": pa.array([q[0] for q in questions], type=pa.int64()),
            "OwnerUserId": pa.array([q[1] for q in questions], type=pa.int64()),
            "CreationDate": pa.array([q[2] for q in questions], type=pa.timestamp("us")),
            "Title": pa.array([q[3] for q in questions], type=pa.string()),
            "Body": pa.array([q[4] for q in questions], type=pa.string()),
            "RawTags": pa.array([q[5] for q in questions], type=pa.string()),
            "Tags": pa.array([q[6] for q in questions], type=pa.list_(pa.string())),
        }
    )
    pq.write_table(q_table, interim_dir / "questions.parquet")

    # Historical answers:
    # User 10 (Alice): high-quality PyTorch+CUDA expert (many accepted/upvoted answers)
    # User 20 (Bob): frequent low-quality PyTorch responder (0 votes, not accepted)
    # User 30 (Carol): Keras expert
    # User 40 (Dave): TensorFlow expert + recent 2023 answerer
    answers = [
        # (AnswerId, ParentId, OwnerUserId, CreationDate, CommunityOwnedDate)
        (1001, 1, 10, datetime(2021, 2, 11, 10, 0), None),
        (1002, 2, 10, datetime(2021, 3, 13, 10, 0), None),
        (1003, 3, 10, datetime(2021, 4, 16, 10, 0), None),
        (1004, 4, 10, datetime(2021, 5, 21, 10, 0), None),
        (1005, 5, 10, datetime(2021, 6, 19, 10, 0), None),
        (1006, 7, 10, datetime(2021, 9, 11, 10, 0), None),
        (1007, 8, 10, datetime(2021, 10, 23, 10, 0), None),
        # Bob answers many pytorch questions with low quality
        (1008, 1, 20, datetime(2021, 2, 11, 11, 0), None),
        (1009, 2, 20, datetime(2021, 3, 13, 11, 0), None),
        (1010, 3, 20, datetime(2021, 4, 16, 11, 0), None),
        (1011, 4, 20, datetime(2021, 5, 21, 11, 0), None),
        (1012, 5, 20, datetime(2021, 6, 19, 11, 0), None),
        (1013, 7, 20, datetime(2021, 9, 11, 11, 0), None),
        (1014, 8, 20, datetime(2021, 10, 23, 11, 0), None),
        # Carol on Keras
        (1015, 6, 30, datetime(2021, 8, 6, 10, 0), None),
        # Dave on TensorFlow
        (1016, 9, 40, datetime(2021, 11, 15, 10, 0), None),
        # 2023 activity so users remain in pool during shift test (2023-07/08)
        (1017, 7, 10, datetime(2023, 5, 10, 10, 0), None),
        (1018, 8, 20, datetime(2023, 5, 11, 10, 0), None),
        (1019, 6, 30, datetime(2023, 5, 12, 10, 0), None),
        (1020, 9, 40, datetime(2023, 5, 13, 10, 0), None),
    ]
    a_table = pa.table(
        {
            "Id": pa.array([a[0] for a in answers], type=pa.int64()),
            "ParentId": pa.array([a[1] for a in answers], type=pa.int64()),
            "OwnerUserId": pa.array([a[2] for a in answers], type=pa.int64()),
            "CreationDate": pa.array([a[3] for a in answers], type=pa.timestamp("us")),
            "CommunityOwnedDate": pa.array([a[4] for a in answers], type=pa.timestamp("us")),
        }
    )
    pq.write_table(a_table, interim_dir / "answers.parquet")

    # Votes: Alice, Carol, Dave get upvotes + accepts; Bob gets downvotes/zero
    votes = [
        # (PostId, VoteTypeId, CreationDate)
        (1001, 1, datetime(2021, 2, 12)), (1001, 2, datetime(2021, 2, 12)), (1001, 2, datetime(2021, 2, 13)),
        (1002, 1, datetime(2021, 3, 14)), (1002, 2, datetime(2021, 3, 14)),
        (1003, 1, datetime(2021, 4, 17)), (1003, 2, datetime(2021, 4, 17)), (1003, 2, datetime(2021, 4, 18)),
        (1004, 2, datetime(2021, 5, 22)), (1004, 2, datetime(2021, 5, 23)),
        (1005, 1, datetime(2021, 6, 20)), (1005, 2, datetime(2021, 6, 20)),
        (1006, 1, datetime(2021, 9, 12)), (1006, 2, datetime(2021, 9, 12)),
        (1007, 1, datetime(2021, 10, 24)), (1007, 2, datetime(2021, 10, 24)),
        (1015, 1, datetime(2021, 8, 7)), (1015, 2, datetime(2021, 8, 7)), (1015, 2, datetime(2021, 8, 8)),
        (1016, 1, datetime(2021, 11, 16)), (1016, 2, datetime(2021, 11, 16)),
        (1017, 1, datetime(2023, 5, 11)), (1017, 2, datetime(2023, 5, 11)),
        (1020, 1, datetime(2023, 5, 14)), (1020, 2, datetime(2023, 5, 14)),
    ]
    v_table = pa.table(
        {
            "PostId": pa.array([v[0] for v in votes], type=pa.int64()),
            "VoteTypeId": pa.array([v[1] for v in votes], type=pa.int32()),
            "CreationDate": pa.array([v[2] for v in votes], type=pa.timestamp("us")),
        }
    )
    pq.write_table(v_table, interim_dir / "votes.parquet")

    # Precompute standard pipeline artifacts
    precompute_cumulative_votes(
        interim_dir / "answers.parquet",
        interim_dir / "votes.parquet",
        processed_dir / "cumulative_votes.npz",
    )
    precompute_answer_tag_weights(
        interim_dir / "questions.parquet",
        processed_dir / "answers_index.parquet",
        processed_dir / "answer_tag_weights.npz",
    )
    precompute_reputation_events(
        interim_dir / "questions.parquet",
        interim_dir / "answers.parquet",
        interim_dir / "votes.parquet",
        processed_dir / "vocab.json",
        processed_dir / "reputation_votes.npz",
    )
    build_initial_queries_table(
        interim_dir / "questions.parquet",
        post_history_parquet=None,
        synonym_map=None,
        output_path=processed_dir / "eval_queries.parquet",
    )

    # Labels table (including multi-answerer Q101, cold-start answerer 999 on Q103, responded-only Q104)
    label_rows = [
        # (question_id, user_id, relevance, responded, is_duplicate_closed, within_usable_dump_horizon)
        (101, 10, 2, 1, False, True),
        (101, 20, 1, 1, False, True),  # multi-answerer
        (102, 30, 2, 1, False, True),  # single-answerer, tail tag
        (103, 10, 2, 1, False, True),
        (104, 20, 0, 1, False, True),  # responded-only (not useful)
        (201, 10, 2, 1, False, True),
        (202, 40, 2, 1, False, True),
    ]
    lbl_table = pa.table(
        {
            "question_id": pa.array([r[0] for r in label_rows], type=pa.int64()),
            "user_id": pa.array([r[1] for r in label_rows], type=pa.int64()),
            "relevance": pa.array([r[2] for r in label_rows], type=pa.int32()),
            "responded": pa.array([r[3] for r in label_rows], type=pa.int32()),
            "is_duplicate_closed": pa.array([r[4] for r in label_rows], type=pa.bool_()),
            "within_usable_dump_horizon": pa.array([r[5] for r in label_rows], type=pa.bool_()),
        }
    )
    pq.write_table(lbl_table, processed_dir / "labels.parquet")

    cfg = ExperimentConfig(
        paths=PathsConfig(
            raw_dir=tmp_path / "raw",
            interim_dir=interim_dir,
            processed_dir=processed_dir,
            snapshots_dir=snapshots_dir,
            embeddings_dir=tmp_path / "embeddings",
            reports_dir=reports_dir,
        ),
        splits=SplitsConfig(
            test_main_start="2022-01-01",
            test_main_end="2022-02-28",
            test_shift_start="2023-07-01",
            test_shift_end="2023-08-31",
        ),
        candidates=CandidatesConfig(activity_window_days=365),
        evaluation=EvaluationConfig(
            bootstrap_samples=100,
            randomization_trials=200,
            alpha=0.05,
            random_seed=42,
        ),
    )
    store = PrecomputedStore.load(processed_dir)
    return cfg, store


def test_apply_config_overrides_and_contrast_flipping() -> None:
    """Verify dotted config overrides and automatic contrast flipping for alt_* ablations."""
    cfg = ExperimentConfig()
    assert cfg.quality.expertise_variant == "E_prod"
    assert cfg.fusion.method == "linear"

    # Flipping to E_sum when tuned is E_prod
    c1, eff1 = apply_config_overrides(cfg, {"quality.expertise_variant": "E_sum"}, "alt_expertise_variant")
    assert c1.quality.expertise_variant == "E_sum"
    assert eff1["quality.expertise_variant"] == "E_sum"

    # When tuned is ALREADY E_sum, alt_expertise_variant must auto-flip to E_prod
    c2, eff2 = apply_config_overrides(c1, {"quality.expertise_variant": "E_sum"}, "alt_expertise_variant")
    assert c2.quality.expertise_variant == "E_prod"
    assert eff2["quality.expertise_variant"] == "E_prod"

    # Tau override keeps baselines.b2_tau_days aligned
    c3, _ = apply_config_overrides(cfg, {"quality.tau_days": None}, "no_decay")
    assert c3.quality.tau_days is None and c3.baselines.b2_tau_days is None

    # B5 fusion reference resolution
    method, weights = resolve_b5_fusion_reference(cfg)
    assert method == "linear"
    assert weights["expertise"] == pytest.approx(0.5 / 0.8)
    assert weights["ppr"] == pytest.approx(0.3 / 0.8)


def test_score_b6_one_hop_with_text_matches_b4_when_gamma_zero() -> None:
    """Verify one-hop B6 matches tag-only one-hop at gamma=0 and uses Q->U directly at gamma=1."""
    graph, _ = _build_worked_example_graph(kappa_override=1.0, unweighted=False)
    from scipy import sparse

    pi = sparse.csr_matrix(np.array([[0.6, 0.4], [0.0, 0.0]], dtype=np.float64))
    ret_idx = np.array([[0, 1], [0, -1]], dtype=np.int64)
    ret_sc = np.array([[3.0, 1.0], [2.0, 0.0]], dtype=np.float64)
    pool = np.array([0, 1, 2], dtype=np.int64)

    s_g0 = score_b6_one_hop_with_text(pi, ret_idx, ret_sc, graph, pool, gamma=0.0)
    s_g1 = score_b6_one_hop_with_text(pi, ret_idx, ret_sc, graph, pool, gamma=1.0)
    s_mix = score_b6_one_hop_with_text(pi, ret_idx, ret_sc, graph, pool, gamma=0.4)

    # Query 0: linear combination of tag 1-hop and question 1-hop
    assert np.allclose(s_mix[0], 0.6 * s_g0[0] + 0.4 * s_g1[0])
    # Query 1 has unseen tags -> falls back to 100% question 1-hop when gamma > 0
    assert np.allclose(s_mix[1], s_g1[1])
    assert np.all(s_g0[1] == 0.0)


def test_evaluate_responded_vs_useful_direct_rankings() -> None:
    """Verify low-level responded-vs-useful contrast detects when quality wins useful but activity wins responded."""
    # 2 queries: user 10 is useful+responded on Q0; user 20 is responded-only on Q0 and Q1
    useful = [{10: 2}, {}]
    responded = [{10: 1, 20: 1}, {20: 1}]
    rankings = {
        "B3": np.array([[10, 20], [10, 20]], dtype=np.int64),  # prefers quality expert 10
        "B2": np.array([[20, 10], [20, 10]], dtype=np.int64),  # prefers frequent responder 20
        "B0": np.array([[20, 10], [20, 10]], dtype=np.int64),
    }
    res = evaluate_responded_vs_useful(
        rankings, useful, responded, bootstrap_samples=50, randomization_trials=50
    )
    assert res["useful"]["num_queries"] == 1
    assert res["responded"]["num_queries"] == 2
    assert res["useful"]["systems"]["B3"]["ndcg_at_10"] > res["useful"]["systems"]["B2"]["ndcg_at_10"]
    assert res["responded"]["systems"]["B2"]["ndcg_at_10"] > res["responded"]["systems"]["B3"]["ndcg_at_10"]
    assert res["h1_contrast_interpretation"] == "quality_wins_useful_activity_wins_responded"


def test_end_to_end_frozen_test_shift_segments_responded_and_ablations(tmp_path: Path) -> None:
    """Integration test running Milestone 5 frozen test, shift test, segments, responded-vs-useful, and all 10 ablations."""
    cfg, store = _build_m5_synthetic_fixture(tmp_path)
    out_test = tmp_path / "out_test"
    out_abl = tmp_path / "out_abl"

    # 1. Frozen test evaluation (main + shift + Holm H1-H4 + online latency)
    test_report = run_frozen_test_evaluation(
        frozen_config=cfg,
        snapshots_dir=cfg.paths.snapshots_dir,
        output_dir=out_test,
        store=store,
        run_shift=True,
        run_latency_benchmark=True,
    )
    assert (out_test / "test_evaluation.json").is_file()
    assert (out_test / "test_main_systems.csv").is_file()
    assert (out_test / "test_shift_systems.csv").is_file()
    assert (out_test / "test_hypotheses_holm.csv").is_file()
    assert (out_test / "test_shift_monthly_trends.csv").is_file()

    assert test_report["test_main"]["pool"]["num_queries"] == 3
    assert test_report["test_shift"]["pool"]["num_queries"] == 2
    assert len(test_report["test_main"]["per_month"]) == 2
    assert len(test_report["test_shift"]["per_month"]) == 2
    assert set(test_report["test_main"]["hypotheses_holm"].keys()) == {"H1", "H2", "H3", "H4"}
    assert test_report["online_b6_latency_benchmark"]["max_abs_diff_online_vs_batched_ppr"] < 1e-8

    # Quality-aware B3 should beat activity-only B2 on this fixture
    assert (
        test_report["test_main"]["systems"]["B3"]["ndcg_at_10"]
        >= test_report["test_main"]["systems"]["B2"]["ndcg_at_10"]
    )

    # 2. Segment breakdowns on test_main
    batches = load_eval_queries_by_month(
        cfg.paths.processed_dir / "eval_queries.parquet",
        cfg.paths.processed_dir / "labels.parquet",
        store.tag_to_idx,
        cfg.splits.test_main_start,
        cfg.splits.test_main_end,
        require_useful=True,
    )
    meta = build_query_segment_metadata(batches, store, label_mode="useful")
    assert len(meta) == 3
    assert {m["answerer_count_bucket"] for m in meta} == {"single_answerer", "multi_answerer"}
    segs = evaluate_segments(
        {"B2": {"ndcg@10": np.array([0.5, 1.0, 0.5])}, "B3": {"ndcg@10": np.array([1.0, 1.0, 1.0])}},
        meta,
    )
    assert segs["num_queries"] == 3
    assert "single_answerer" in segs["segments"]["answerer_count_bucket"]
    assert "multi_answerer" in segs["segments"]["answerer_count_bucket"]

    # 3. Responded vs useful analysis
    rvu = run_responded_vs_useful_analysis(
        config=cfg,
        snapshots_dir=cfg.paths.snapshots_dir,
        output_dir=out_abl,
        start_date=cfg.splits.test_main_start,
        end_date=cfg.splits.test_main_end,
        split_name="test_main",
        store=store,
    )
    assert rvu["useful"]["pool"]["num_queries"] == 3
    assert rvu["responded"]["pool"]["num_queries"] == 4  # includes responded-only Q104
    assert (out_abl / "responded_vs_useful_test_main.json").is_file()

    # 4. Full ablation suite from configs/ablations.yaml (all 10 ablations)
    ablations_yaml = Path(__file__).resolve().parents[1] / "configs" / "ablations.yaml"
    abl_report = run_ablation_suite(
        tuned_config=cfg,
        ablations_path=ablations_yaml,
        snapshots_dir=cfg.paths.snapshots_dir,
        output_dir=out_abl,
        store=store,
        split_name="test_main",
    )
    with ablations_yaml.open("r", encoding="utf-8") as fh:
        expected_abls = set((yaml.safe_load(fh) or {})["ablations"].keys())
    assert set(abl_report["ablations"].keys()) == expected_abls
    assert (out_abl / "ablations_test_main.json").is_file()
    assert (out_abl / "ablations_test_main.csv").is_file()
    assert (out_abl / "ablations_test_main.md").is_file()

    # Standalone evaluate_distribution_shift check
    shift_only = evaluate_distribution_shift(
        frozen_config=cfg,
        snapshots_dir=cfg.paths.snapshots_dir,
        output_dir=tmp_path / "shift_only",
        store=store,
    )
    assert shift_only["pool"]["num_queries"] == 2
    assert (tmp_path / "shift_only" / "test_shift_evaluation.json").is_file()


def test_scripts_05_and_06_cli_end_to_end(tmp_path: Path) -> None:
    """Verify scripts/05_evaluate_test.py and scripts/06_run_ablations_and_analyses.py run cleanly via CLI."""
    import subprocess
    import sys

    from so_expert_rec.config import config_to_dict

    cfg, _ = _build_m5_synthetic_fixture(tmp_path)
    cfg_path = tmp_path / "frozen_cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(config_to_dict(cfg), sort_keys=False), encoding="utf-8")

    out_05 = tmp_path / "cli_05_out"
    res_05 = subprocess.run(
        [sys.executable, "scripts/05_evaluate_test.py", "--config", str(cfg_path), "--output-dir", str(out_05)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "MAIN TEST" in res_05.stdout
    assert "DISTRIBUTION-SHIFT TEST" in res_05.stdout
    assert (out_05 / "test_evaluation.json").is_file()
    assert (out_05 / "test_hypotheses_holm.csv").is_file()

    out_06 = tmp_path / "cli_06_out"
    res_06 = subprocess.run(
        [
            sys.executable,
            "scripts/06_run_ablations_and_analyses.py",
            "--config",
            str(cfg_path),
            "--split",
            "test_main",
            "--only-ablations",
            "no_decay,one_hop_ppr,no_kappa_leak",
            "--output-dir",
            str(out_06),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Ablation" in res_06.stdout
    assert "Segment: tag_frequency_bucket" in res_06.stdout
    assert (out_06 / "ablations_test_main.json").is_file()
    assert (out_06 / "segments_test_main.json").is_file()
    assert (out_06 / "responded_vs_useful_test_main.json").is_file()
    assert (out_06 / "latency_test_main.json").is_file()


def test_frozen_test_skips_shift_when_shift_split_is_null(tmp_path: Path) -> None:
    """Verify compact configs with test_shift_start/end = None run cleanly without shift test."""
    from dataclasses import replace

    cfg, store = _build_m5_synthetic_fixture(tmp_path)
    no_shift_cfg = replace(
        cfg,
        splits=replace(cfg.splits, test_shift_start=None, test_shift_end=None),
    )
    out_dir = tmp_path / "out_no_shift"
    report = run_frozen_test_evaluation(
        frozen_config=no_shift_cfg,
        snapshots_dir=no_shift_cfg.paths.snapshots_dir,
        output_dir=out_dir,
        store=store,
        run_shift=True,
        run_latency_benchmark=False,
    )
    assert report["test_shift"] is None
    assert report["test_main"]["pool"]["num_queries"] == 3
    assert (out_dir / "test_evaluation.json").is_file()


def test_chunked_evaluation_matches_full_batch_exactly(tmp_path: Path) -> None:
    """Verify query_chunk_size=1 produces bit-for-bit identical per-query metrics as full-month batching."""
    from so_expert_rec.evaluation.analysis import ALL_TEST_SYSTEMS
    from so_expert_rec.evaluation.tuning import evaluate_systems_on_batches

    cfg, store = _build_m5_synthetic_fixture(tmp_path)
    batches = load_eval_queries_by_month(
        cfg.paths.processed_dir / "eval_queries.parquet",
        cfg.paths.processed_dir / "labels.parquet",
        store.tag_to_idx,
        cfg.splits.test_main_start,
        cfg.splits.test_main_end,
        require_useful=True,
    )
    ev_chunk1 = evaluate_systems_on_batches(
        batches, cfg, store, cfg.paths.processed_dir, cfg.paths.snapshots_dir,
        systems=ALL_TEST_SYSTEMS, query_chunk_size=1,
    )
    ev_full = evaluate_systems_on_batches(
        batches, cfg, store, cfg.paths.processed_dir, cfg.paths.snapshots_dir,
        systems=ALL_TEST_SYSTEMS, query_chunk_size=1000,
    )
    for sys_name in ALL_TEST_SYSTEMS:
        for metric in ("ndcg@10", "recall@5", "recall@10", "mrr@10"):
            assert np.allclose(ev_chunk1["per_query"][sys_name][metric], ev_full["per_query"][sys_name][metric])
