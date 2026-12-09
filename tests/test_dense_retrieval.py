"""Dense artifacts, date-prefix retrieval, hybrid wiring and variant selection tests (Section 6, M6)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import types
import zipfile
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import yaml

from so_expert_rec.config import ExperimentConfig, config_to_dict, load_config
from so_expert_rec.evaluation.tuning import select_text_variant
from so_expert_rec.features.snapshot import PrecomputedStore, build_text_retriever
from so_expert_rec.retrieval.bm25 import build_bm25_index, retrieve_bm25_batch
from so_expert_rec.retrieval.dense import (
    DENSE_MODELS,
    load_dense_embeddings,
    parse_retrieval_variant,
    retrieve_dense_prefix_batch,
)
from so_expert_rec.retrieval.hybrid import fuse_retrieval_rrf
from so_expert_rec.retrieval.text import TextRetriever
from tests.test_eval_and_ablations import _build_m5_synthetic_fixture
from tests.test_kaggle_embedding_notebook import NOTEBOOK_PATH, _load_notebook_namespace
from tests.test_point_in_time_leakage import _build_leakage_fixture


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _unit(rows: list[list[float]]) -> np.ndarray:
    m = np.asarray(rows, dtype=np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def _write_artifact(
    root: Path,
    ids: np.ndarray,
    days: np.ndarray,
    corpus: np.ndarray,
    queries: np.ndarray,
    key: str = "minilm",
    processed_dir: Path | None = None,
) -> Path:
    d = root / key
    d.mkdir(parents=True)
    arrays = {
        "question_ids": ids,
        "query_ids": ids,
        "question_days": days,
        "question_embeddings": corpus,
        "query_embeddings": queries,
    }
    for name, arr in arrays.items():
        np.save(d / f"{name}.npy", arr)
    sources = ("eval_queries.parquet", "answer_tag_weights.npz") if processed_dir else ()
    manifest = {
        "status": "complete",
        "model_id": DENSE_MODELS[key],
        "dimension": corpus.shape[1],
        "max_seq_length": 8,
        "query_prompt": "",
        "sources_sha256": {n: _sha(processed_dir / n) for n in sources},
        "files": {p.name: {"sha256": _sha(p), "bytes": p.stat().st_size} for p in d.glob("*.npy")},
    }
    (d / "manifest.json").write_text(json.dumps(manifest))
    return d


def test_prefix_search_is_exact_and_never_sees_rows_past_the_prefix() -> None:
    rng = np.random.default_rng(0)
    corpus = _unit(rng.normal(size=(400, 16)).tolist())
    queries = corpus[300:310]  # exact duplicates of rows beyond the prefix
    idx, scores = retrieve_dense_prefix_batch(queries, corpus, prefix_end=300, top_k=20)
    expected = np.argsort(-(queries @ corpus[:300].T), axis=1)[:, :20]
    assert np.array_equal(idx, expected)
    assert idx.max() < 300 and scores.max() < 0.999
    assert np.all(np.diff(scores, axis=1) <= 0)
    # One row further, the duplicate becomes visible
    idx_next, _ = retrieve_dense_prefix_batch(queries, corpus, prefix_end=301, top_k=20)
    assert idx_next[0, 0] == 300


def test_prefix_search_edge_cases() -> None:
    corpus = _unit([[1, 0], [1, 0], [-1, 0], [0, 1]])
    idx, scores = retrieve_dense_prefix_batch(_unit([[1, 0]]), corpus, prefix_end=4, top_k=10)
    # Ties by row; opposite (-1) and orthogonal (0) rows are masked like BM25's empty slots
    assert idx.tolist() == [[0, 1, -1, -1]]
    assert scores[0] == pytest.approx([1.0, 1.0, 0.0, 0.0])
    assert retrieve_dense_prefix_batch(corpus, corpus, 0, 5)[0].shape == (4, 0)
    assert retrieve_dense_prefix_batch(corpus[:0], corpus, 4, 5)[0].shape == (0, 0)


def test_dense_retriever_month_boundary_no_leakage(tmp_path: Path) -> None:
    """Q2 is dated exactly 2021-07-01: invisible to S_2021-07, visible to S_2021-08."""
    _, processed = _build_leakage_fixture(tmp_path)
    store = PrecomputedStore.load(processed)
    emb = tmp_path / "embeddings"
    vecs = _unit([[1.0, 0.2], [0.2, 1.0]])  # Q2's best match is itself
    _write_artifact(emb, store.question_ids, store.question_days, vecs, vecs, processed_dir=processed)
    base = ExperimentConfig()
    for variant in ("dense_minilm", "hybrid_minilm"):
        cfg = replace(
            base,
            paths=replace(base.paths, embeddings_dir=emb),
            retrieval=replace(base.retrieval, variant=variant),
        )
        seen = {}
        for month in ("2021-07", "2021-08"):
            r = build_text_retriever(month, cfg, processed, tmp_path / "snap", store)
            seen[month] = r.retrieve(["Initial title"], np.array([2]), top_k=5)[0][0].tolist()
        assert 1 not in seen["2021-07"], variant
        assert seen["2021-08"][0] == 1, variant


def test_load_rejects_wrong_or_stale_artifacts(tmp_path: Path) -> None:
    ids, days = np.array([5, 9], dtype=np.int64), np.array([10, 11], dtype=np.int32)
    vecs = _unit([[1, 0], [0, 1]])
    processed = tmp_path / "processed"
    processed.mkdir()
    for name in ("eval_queries.parquet", "answer_tag_weights.npz"):
        (processed / name).write_bytes(b"v1")
    d = _write_artifact(tmp_path, ids, days, vecs, vecs[::-1], processed_dir=processed)

    emb = load_dense_embeddings(tmp_path, "minilm", ids, days, processed)
    assert np.allclose(emb.query_vectors(np.array([9, 5])), vecs)  # looked up by ID, not position
    with pytest.raises(KeyError):
        emb.query_vectors(np.array([123]))
    assert [emb.prefix_end(x) for x in (10, 11, 12)] == [0, 1, 2]

    with pytest.raises(ValueError, match="question order"):
        load_dense_embeddings(tmp_path, "minilm", ids[::-1], days, processed)
    with pytest.raises(FileNotFoundError):
        load_dense_embeddings(tmp_path, "bge_small", ids, days, processed)
    (processed / "eval_queries.parquet").write_bytes(b"v2")
    with pytest.raises(ValueError, match="different eval_queries"):
        load_dense_embeddings(tmp_path, "minilm", ids, days, processed)
    np.save(d / "question_embeddings.npy", vecs[::-1].copy())  # same size, different content
    with pytest.raises(ValueError, match="Checksum"):
        load_dense_embeddings(tmp_path, "minilm", ids, days)


def test_variant_names() -> None:
    minilm, bge = DENSE_MODELS["minilm"], DENSE_MODELS["bge_small"]
    assert parse_retrieval_variant("bm25", minilm) == (True, None)
    assert parse_retrieval_variant("dense", bge) == (False, "bge_small")
    assert parse_retrieval_variant("dense_bge_small", minilm) == (False, "bge_small")
    assert parse_retrieval_variant("hybrid", minilm) == (True, "minilm")
    assert parse_retrieval_variant("hybrid_bge_small", minilm) == (True, "bge_small")
    for variant, model in (("tfidf", minilm), ("dense_nope", minilm), ("dense", "other/model")):
        with pytest.raises(ValueError):
            parse_retrieval_variant(variant, model)


def test_retriever_variants_and_many_k_consistency(tmp_path: Path) -> None:
    texts = ["cuda memory error", "keras loss nan", "cuda driver install", "pandas merge frames"]
    ids, days = np.arange(4, dtype=np.int64), np.arange(4, dtype=np.int32)
    rng = np.random.default_rng(1)
    vecs = _unit(rng.uniform(0.1, 1, size=(4, 6)).tolist())
    _write_artifact(tmp_path, ids, days, vecs, vecs)
    dense = load_dense_embeddings(tmp_path, "minilm", ids, days)
    bm25 = build_bm25_index(texts)
    query, qid = ["cuda error"], np.array([1])

    b_idx, b_sc = retrieve_bm25_batch(bm25, query, top_k=3)
    got = TextRetriever(4, bm25=bm25).retrieve(query, qid, 3)
    assert np.array_equal(got[0], b_idx) and np.array_equal(got[1], b_sc)

    hybrid = TextRetriever(4, bm25=bm25, dense=dense, rrf_k=60)
    many = hybrid.retrieve_many_k(query, qid, [2, 3])
    for k in (2, 3):
        single = hybrid.retrieve(query, qid, k)
        assert np.array_equal(many[k][0], single[0]) and np.allclose(many[k][1], single[1])
    d_idx, _ = retrieve_dense_prefix_batch(vecs[[1]], vecs, 4, 3)
    assert np.array_equal(many[3][0], fuse_retrieval_rrf(b_idx, d_idx, top_k=3)[0])

    with pytest.raises(ValueError):
        TextRetriever(4)


def test_select_text_variant_prefers_simpler_within_ci() -> None:
    rng = np.random.default_rng(2)
    base = rng.uniform(size=300)
    noisy = base + rng.normal(0.001, 0.2, size=300)
    kw = {"n_bootstrap": 500, "alpha": 0.05, "seed": 0}
    assert select_text_variant({"bm25": base, "dense_minilm": noisy}, **kw)[0] == "bm25"
    assert select_text_variant({"bm25": base, "dense_minilm": base + 0.1}, **kw)[0] == "dense_minilm"
    # Dense clearly beats BM25; hybrid is only noisily better than dense, so dense is kept
    three = {"bm25": base, "dense_minilm": base + 0.1, "hybrid_minilm": noisy + 0.101}
    assert select_text_variant(three, **kw)[0] == "dense_minilm"
    assert select_text_variant({"bm25": base + 0.1, "dense_minilm": base}, **kw)[0] == "bm25"


class _BagOfWordsEncoder:
    """Stands in for SentenceTransformer: hashed bag of words, so similar texts get similar vectors."""

    max_seq_length = 256

    def __init__(self, *args: object, **kwargs: object) -> None:
        pass

    def eval(self) -> None:
        pass

    def get_sentence_embedding_dimension(self) -> int:
        return 384

    def encode(self, texts: list[str], prompt: str | None = None, **kwargs: object) -> np.ndarray:
        out = np.full((len(texts), 384), 1e-3, dtype=np.float32)
        for i, text in enumerate(texts):
            for word in ((prompt or "") + text).lower().split():
                out[i, int(hashlib.md5(word.encode()).hexdigest(), 16) % 384] += 1.0
        return out / np.linalg.norm(out, axis=1, keepdims=True)

    def save(self, path: str) -> None:
        Path(path).mkdir(parents=True)
        (Path(path) / "modules.json").write_text("[]")


def _run_notebook_with_fake_encoder(
    processed_dir: Path, work_dir: Path, embeddings_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run the real notebook code (embed, verify, zip) and unzip into `embeddings_dir` as a user would."""
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch.manual_seed = lambda seed: None
    torch.inference_mode = nullcontext
    hub = types.ModuleType("huggingface_hub")
    hub.model_info = lambda model_id, revision=None: types.SimpleNamespace(sha="abc123")
    st = types.ModuleType("sentence_transformers")
    st.SentenceTransformer = _BagOfWordsEncoder
    for module in (torch, hub, st):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    cells = ["".join(c["source"]) for c in json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))["cells"]]
    ns = _load_notebook_namespace({"OUTPUT_ROOT": work_dir, "SAVE_MODEL": True})
    settings = next(c for c in cells if "MODEL_SPECS = {" in c)
    start = settings.index("MODEL_SPECS = {")
    exec(settings[start : settings.index("\n}\n", start) + 3], ns)  # noqa: S102
    (
        ns["question_ids"],
        ns["creation_dates"],
        ns["question_days"],
        ns["dense_texts"],
        ns["has_initial_history"],
        ns["sources"],
        ns["input_stats"],
    ) = ns["load_embedding_input"](processed_dir)
    exec(next(c for c in cells if "def run_model(" in c), ns)  # noqa: S102
    monkeypatch.setattr(ns["subprocess"], "check_output", lambda *a, **k: "numpy==0\n")
    work_dir.mkdir()
    for key in ns["MODEL_SPECS"]:
        directory = ns["run_model"](key)
        ns["verify_artifact"](directory)
        archive = ns["package_artifact_zip"](directory, work_dir / f"{key}.zip")
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(embeddings_dir / key)


def _run_script(*args: object) -> str:
    res = subprocess.run([sys.executable, *map(str, args)], check=False, capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
    return res.stdout


def test_milestone6_from_notebook_output_to_reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Synthetic dry run of the whole Milestone 6 workflow: notebook -> unzip -> scripts 04, 05, 06."""
    cfg, store = _build_m5_synthetic_fixture(tmp_path)
    processed, emb_dir = cfg.paths.processed_dir, cfg.paths.embeddings_dir
    # The fixture's labeled 2022 months act as validation, and its 2023 ones as the test split
    cfg = replace(
        cfg,
        splits=replace(
            cfg.splits,
            val_tune_start="2022-01-01",
            val_tune_end="2022-01-31",
            val_check_start="2022-02-01",
            val_check_end="2022-02-28",
            test_main_start="2023-07-01",
            test_main_end="2023-08-31",
            test_shift_start=None,
            test_shift_end=None,
        ),
        graph=replace(cfg.graph, ppr_tol=1e-9),
    )
    cfg_path, grid_path = tmp_path / "m3.yaml", tmp_path / "grid.yaml"
    cfg_path.write_text(yaml.safe_dump(config_to_dict(cfg)), encoding="utf-8")
    grid = yaml.safe_load(Path("configs/tuning_grid.yaml").read_text(encoding="utf-8"))
    grid["stage_3_text_and_fusion"].update(top_k=[3, 6], seed_gamma=[0.0, 0.4], linear_weight_step=0.5)
    grid_path.write_text(yaml.safe_dump(grid), encoding="utf-8")
    tune = ("scripts/04_run_tuning.py", "--milestone", 6, "--stage3-from", cfg_path, "--grid", grid_path)

    # Without embeddings it must stop early with a clear message
    res = subprocess.run([sys.executable, *map(str, tune)], check=False, capture_output=True, text=True)
    assert res.returncode != 0 and "08_kaggle_embed_dataset.ipynb" in res.stderr

    _run_notebook_with_fake_encoder(processed, tmp_path / "kaggle", emb_dir, monkeypatch)
    minilm, bge = (
        load_dense_embeddings(emb_dir, key, store.question_ids, store.question_days, processed)
        for key in ("minilm", "bge_small")
    )
    assert np.allclose(minilm.corpus, minilm.queries)      # same vectors: no query prompt
    assert not np.allclose(bge.corpus, bge.queries)        # BGE queries carry the instruction
    # Encoding a question live gives the vector the notebook stored for it
    rows = pq.read_table(processed / "eval_queries.parquet", columns=["question_id", "dense_text"])
    qid, text = rows["question_id"][0].as_py(), rows["dense_text"][0].as_py()
    for emb in (minilm, bge):
        assert np.allclose(emb.encode_queries([text]), emb.query_vectors(np.array([qid])), atol=1e-6)

    # Script 04 tunes all five variants and selects one
    out = _run_script(*tune)
    tables = cfg.paths.reports_dir / "tables"
    report = json.loads((tables / "milestone6_tuning.json").read_text(encoding="utf-8"))
    variants = ["bm25", "dense_minilm", "dense_bge_small", "hybrid_minilm", "hybrid_bge_small"]
    assert [r["variant"] for r in report["variant_comparison"]] == variants
    selected = load_config(tables / "tuned_milestone6_config.yaml")
    assert selected.retrieval.variant == report["selected_variant"] and "Selected M6" in out
    val = json.loads((tables / "milestone6_val_evaluation.json").read_text(encoding="utf-8"))
    assert list(val["variants_val_check_months_5_6"]) == variants
    assert not (tables / "milestone4_val_evaluation.json").exists()  # M4 results are left alone

    # Scripts 05 and 06 accept a dense or hybrid config, and online PPR still matches batched PPR
    for variant in ("dense_bge_small", "hybrid_minilm"):
        frozen = tmp_path / f"{variant}.yaml"
        retrieval = replace(cfg.retrieval, variant=variant)
        frozen.write_text(yaml.safe_dump(config_to_dict(replace(cfg, retrieval=retrieval))), encoding="utf-8")
        out_dir = tmp_path / f"out_{variant}"
        _run_script("scripts/05_evaluate_test.py", "--config", frozen, "--output-dir", out_dir)
        latency = json.loads((out_dir / "test_evaluation.json").read_text(encoding="utf-8"))[
            "online_b6_latency_benchmark"
        ]
        assert latency["retrieval_variant"] == variant
        assert latency["max_abs_diff_online_vs_batched_ppr"] < 1e-7
        _run_script(
            "scripts/06_run_ablations_and_analyses.py",
            "--config", frozen,
            "--split", "val_check",
            "--only-ablations", "no_decay,one_hop_ppr",
            "--output-dir", out_dir,
        )  # fmt: skip
        assert (out_dir / "ablations_val_check.json").is_file()
