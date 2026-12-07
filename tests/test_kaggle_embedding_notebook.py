"""Unit tests for the standalone Kaggle embedding notebook (`notebooks/08_kaggle_embed_dataset.ipynb`).

Extracts and executes the helper cells directly from the notebook JSON using synthetic
Parquet/NPZ inputs and a deterministic fake encoder (no GPU or network access required).
"""

from __future__ import annotations

import json
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

NOTEBOOK_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "08_kaggle_embed_dataset.ipynb"


def _load_notebook_namespace(extra_globals: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load imports and helper functions from the Kaggle notebook without running Kaggle I/O cells."""
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    cells_by_id = {cell.get("id"): "".join(cell.get("source", [])) for cell in nb["cells"]}

    ns: dict[str, Any] = {
        "BATCH_SIZE": 4,
        "CHUNK_SIZE": 3,
        "DEVICE": "cpu",
        "PRECISION": "fp32",
        "SEED": 42,
        "SAVE_MODEL": False,
        "CREATE_ZIP": True,
        "KEEP_UNZIPPED_DIR": True,
        "ALLOW_EMPTY_DENSE_TEXT": False,
        "KAGGLE_INPUT_ROOT": Path("/nonexistent"),
    }
    if extra_globals:
        ns.update(extra_globals)

    for cell_id in ("imports", "io-helpers", "encoding-helpers", "verify-helper"):
        exec(compile(cells_by_id[cell_id], f"{NOTEBOOK_PATH}:{cell_id}", "exec"), ns)
    return ns


def _make_synthetic_input(
    directory: Path,
    rows: list[tuple[int, datetime, str, bool, str]],
    weights_ids: np.ndarray | None = None,
    weights_days: np.ndarray | None = None,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "question_id": pa.array([r[0] for r in rows], type=pa.int64()),
            "creation_date": pa.array([r[1] for r in rows], type=pa.timestamp("us")),
            "dense_text": pa.array([r[2] for r in rows], type=pa.string()),
            "has_initial_history": pa.array([r[3] for r in rows], type=pa.bool_()),
            "bm25_text": pa.array([r[4] for r in rows], type=pa.string()),
        }
    )
    pq.write_table(table, directory / "eval_queries.parquet")

    # Reference order sorted by (creation_date, question_id)
    sorted_rows = sorted(rows, key=lambda r: (r[1], r[0]))
    ref_ids = (
        weights_ids
        if weights_ids is not None
        else np.asarray([r[0] for r in sorted_rows], dtype=np.int64)
    )
    ref_dates = np.asarray([r[1] for r in sorted_rows], dtype="datetime64[us]")
    ref_days = (
        weights_days
        if weights_days is not None
        else ref_dates.astype("datetime64[D]").astype(np.int32)
    )
    np.savez_compressed(
        directory / "answer_tag_weights.npz",
        question_ids=ref_ids,
        question_days=ref_days,
    )
    return directory


class _FakeEncoder:
    """Deterministic fake SentenceTransformer producing 384-d vectors sensitive to text & prompt."""

    def __init__(self, dim: int = 384, fail_after_calls: int | None = None) -> None:
        self.dim = dim
        self.max_seq_length = 256
        self.calls = 0
        self.fail_after_calls = fail_after_calls
        self.seen_prompts: list[str | None] = []

    def encode(
        self,
        texts: list[str],
        prompt: str | None = None,
        batch_size: int = 128,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        del batch_size, convert_to_numpy, show_progress_bar
        self.calls += 1
        self.seen_prompts.append(prompt)
        if self.fail_after_calls is not None and self.calls > self.fail_after_calls:
            raise RuntimeError("Simulated interruption")
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        prefix = prompt or ""
        for i, txt in enumerate(texts):
            seed = sum(ord(ch) * (k + 1) for k, ch in enumerate(prefix + "|" + txt)) % (2**31 - 1)
            rng = np.random.default_rng(seed)
            vec = rng.standard_normal(self.dim).astype(np.float32)
            if normalize_embeddings:
                vec /= np.linalg.norm(vec)
            out[i] = vec
        return out


def test_notebook_json_structure_and_resolve_input_dir(tmp_path: Path) -> None:
    """Verify valid nbformat JSON and automatic Kaggle input directory discovery."""
    ns = _load_notebook_namespace()
    resolve_input_dir = ns["resolve_input_dir"]

    kaggle_root = tmp_path / "kaggle_input"
    nested = kaggle_root / "my-so-dataset" / "sample_ds"
    base_dt = datetime(2021, 6, 15, 12, 0, 0)
    _make_synthetic_input(
        nested,
        [
            (102, base_dt, "PyTorch CUDA out of memory", True, "PyTorch CUDA OOM"),
            (101, base_dt, "TensorFlow keras loss nan", True, "TensorFlow keras loss nan"),
        ],
    )

    # Auto-detect when configured_dir is None
    assert resolve_input_dir(None, search_root=kaggle_root) == nested
    # Auto-detect inside parent slug directory
    assert resolve_input_dir(kaggle_root / "my-so-dataset", search_root=kaggle_root) == nested

    # Reject ambiguous multiple datasets
    _make_synthetic_input(
        kaggle_root / "other-dataset",
        [(201, base_dt, "Keras batch norm", True, "Keras batch norm")],
    )
    with pytest.raises(ValueError, match="Multiple datasets"):
        resolve_input_dir(None, search_root=kaggle_root)


def test_load_embedding_input_sorting_validation_and_empty_policy(tmp_path: Path) -> None:
    """Verify deterministic (creation_date, question_id) sort, strict errors, and empty fallback."""
    ns = _load_notebook_namespace()
    load_embedding_input = ns["load_embedding_input"]

    t1 = datetime(2021, 6, 30, 10, 0, 0)
    t2 = datetime(2021, 7, 1, 0, 0, 0)
    rows = [
        (50, t2, "July question on boundary", True, "July bm25"),
        (20, t1, "Earlier date tie B", True, "B"),
        (10, t1, "Earlier date tie A", False, "A"),
    ]
    in_dir = _make_synthetic_input(tmp_path / "ok", rows)
    ids, dates, days, texts, prov, sources, stats = load_embedding_input(in_dir)
    assert ids.tolist() == [10, 20, 50]
    assert texts[0] == "Earlier date tie A"
    assert prov.tolist() == [False, True, True]
    assert stats["empty_dense_text_fallback_count"] == 0
    assert set(sources.keys()) == {"eval_queries.parquet", "answer_tag_weights.npz"}

    # Strict prefix boundary (< 2021-07-01 excludes Q50 on 2021-07-01)
    cutoff = np.datetime64("2021-07-01", "D").astype(np.int32)
    prefix_end = int(np.searchsorted(days, cutoff, side="left"))
    assert prefix_end == 2
    assert ids[:prefix_end].tolist() == [10, 20]

    # Reference ID mismatch must raise
    bad_ref = _make_synthetic_input(
        tmp_path / "bad_ref", rows, weights_ids=np.array([10, 50, 20], dtype=np.int64)
    )
    with pytest.raises(ValueError, match="mismatch with answer_tag_weights"):
        load_embedding_input(bad_ref)

    # Empty dense_text fails by default, succeeds with fallback when explicitly allowed
    empty_dir = _make_synthetic_input(
        tmp_path / "empty_txt",
        [
            (1, t1, "Valid text", True, "Valid bm25"),
            (2, t2, "   ", True, "Recovered from bm25"),
        ],
    )
    with pytest.raises(ValueError, match="empty dense_text"):
        load_embedding_input(empty_dir, allow_empty_dense_text=False)

    _, _, _, fb_texts, _, _, fb_stats = load_embedding_input(empty_dir, allow_empty_dense_text=True)
    assert fb_texts[1] == "Recovered from bm25"
    assert fb_stats["empty_dense_text_fallback_count"] == 1


def test_embed_resume_identity_guard_prompt_policies_verify_and_zip(tmp_path: Path) -> None:
    """Verify chunked resume after interruption, identity guard, MiniLM/BGE policies, checksums, and ZIP."""
    ns = _load_notebook_namespace()
    embed_to_memmap = ns["embed_to_memmap"]
    verify_artifact = ns["verify_artifact"]
    package_artifact_zip = ns["package_artifact_zip"]
    file_sha256 = ns["file_sha256"]
    write_json_atomic = ns["write_json_atomic"]

    base_dt = datetime(2021, 5, 1, 8, 0, 0)
    rows = [
        (100 + i, base_dt + timedelta(days=i * 15), f"Deep learning question number {i}", True, f"bm25 {i}")
        for i in range(7)
    ]
    in_dir = _make_synthetic_input(tmp_path / "in", rows)
    ids, dates, days, texts, prov, sources, _ = ns["load_embedding_input"](in_dir)
    ns["question_ids"] = ids
    ns["creation_dates"] = dates
    ns["question_days"] = days
    ns["dense_texts"] = texts

    identity = {
        "schema_version": 2,
        "sources_sha256": sources,
        "model_id": "BAAI/bge-small-en-v1.5",
        "model_revision": "abc123",
        "max_seq_length": 256,
        "precision": "fp32",
        "normalize_embeddings": True,
        "dtype": "float32",
        "seed": 42,
    }

    out_dir = tmp_path / "out" / "bge_small"
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = out_dir / "question_embeddings.npy"

    # 1. Simulate interruption after first chunk (CHUNK_SIZE=3)
    flaky_enc = _FakeEncoder(dim=384, fail_after_calls=1)
    with pytest.raises(RuntimeError, match="Simulated interruption"):
        embed_to_memmap(corpus_path, texts, flaky_enc, 384, {**identity, "role": "corpus"}, prompt="")

    state = json.loads(corpus_path.with_suffix(".progress.json").read_text(encoding="utf-8"))
    assert state["completed_rows"] == 3

    # 2. Identity mismatch (changed precision or prompt) must be rejected on resume
    with pytest.raises(ValueError, match="identity mismatch"):
        embed_to_memmap(
            corpus_path,
            texts,
            _FakeEncoder(dim=384),
            384,
            {**identity, "precision": "fp16", "role": "corpus"},
            prompt="",
        )

    # 3. Clean resume finishes remaining 4 rows (2 chunks: 3 + 1) and passes None for empty prompt
    clean_enc = _FakeEncoder(dim=384)
    corpus = embed_to_memmap(
        corpus_path, texts, clean_enc, 384, {**identity, "role": "corpus"}, prompt=""
    )
    assert clean_enc.calls == 2  # resumed from row 3 -> chunks [3:6] and [6:7]
    assert clean_enc.seen_prompts == [None, None]
    assert corpus.shape == (7, 384)

    # 4. BGE query prompt produces distinct normalized vectors
    bge_prompt = "Represent this sentence for searching relevant passages: "
    q_enc = _FakeEncoder(dim=384)
    queries = embed_to_memmap(
        out_dir / "query_embeddings.npy",
        texts,
        q_enc,
        384,
        {**identity, "role": "query"},
        prompt=bge_prompt,
    )
    assert all(p == bge_prompt for p in q_enc.seen_prompts)
    assert not np.allclose(corpus, queries)

    # 5. Write contract files + manifest, verify, and detect corruption
    np.save(out_dir / "question_ids.npy", ids, allow_pickle=False)
    np.save(out_dir / "query_ids.npy", ids, allow_pickle=False)
    np.save(out_dir / "question_days.npy", days, allow_pickle=False)
    np.save(out_dir / "question_creation_dates.npy", dates, allow_pickle=False)
    pq.write_table(
        pa.table(
            {
                "row_index": np.arange(len(ids), dtype=np.int64),
                "question_id": ids,
                "creation_date": dates,
                "has_initial_history": prov,
            }
        ),
        out_dir / "question_metadata.parquet",
    )
    (out_dir / "pip_freeze.txt").write_text("numpy==2.0.0\n", encoding="utf-8")

    files = {
        str(p.relative_to(out_dir)): {"sha256": file_sha256(p), "bytes": p.stat().st_size}
        for p in sorted(out_dir.rglob("*"))
        if p.is_file()
    }
    manifest = {
        **identity,
        "status": "complete",
        "num_questions": len(ids),
        "dimension": 384,
        "corpus_prompt": "",
        "query_prompt": bge_prompt,
        "files": files,
    }
    write_json_atomic(out_dir / "manifest.json", manifest)

    verified = verify_artifact(out_dir)
    assert verified["num_questions"] == 7

    # 6. Fast ZIP packaging uses ZIP_STORED for .npy and ZIP_DEFLATED for json/txt
    zip_path = package_artifact_zip(out_dir, tmp_path / "bge_small.zip")
    with zipfile.ZipFile(zip_path, "r") as zf:
        info_by_name = {info.filename: info for info in zf.infolist()}
        assert "manifest.json" in info_by_name
        assert info_by_name["question_embeddings.npy"].compress_type == zipfile.ZIP_STORED
        assert info_by_name["manifest.json"].compress_type == zipfile.ZIP_DEFLATED

    # 7. Corrupting a file must fail verify_artifact checksum check
    (out_dir / "pip_freeze.txt").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Checksum"):
        verify_artifact(out_dir)
