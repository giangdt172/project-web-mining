"""Dense embedding artifacts and exact NumPy date-prefix retrieval (Section 6).

The artifacts come from `notebooks/08_kaggle_embed_dataset.ipynb`; their contract is in
`docs/milestone_6_embedding_preparation.md`. Nothing here needs a GPU or downloads a model, except
`DenseEmbeddings.encode_queries` for questions that were not embedded in advance.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# Artifact directory name (under `paths.embeddings_dir`) -> Hugging Face model ID
DENSE_MODELS: dict[str, str] = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "bge_small": "BAAI/bge-small-en-v1.5",
    "granite_r2": "ibm-granite/granite-embedding-english-r2",
}

_CHECKED_ARRAYS = (
    "question_embeddings.npy",
    "query_embeddings.npy",
    "question_ids.npy",
    "query_ids.npy",
    "question_days.npy",
)


def parse_retrieval_variant(variant: str, dense_model: str) -> tuple[bool, str | None]:
    """Resolve a `retrieval.variant` into `(uses_bm25, dense_key)`.

    Accepts `bm25`, `dense[_<key>]` and `hybrid[_<key>]` with `<key>` in `DENSE_MODELS`. Without a
    key, `dense_model` (a Hugging Face ID) picks the encoder.
    """
    if variant == "bm25":
        return True, None
    kind, _, key = variant.partition("_")
    if kind not in ("dense", "hybrid"):
        raise ValueError(f"Unknown retrieval variant {variant!r}")
    if not key:
        key = next((k for k, model_id in DENSE_MODELS.items() if model_id == dense_model), "")
    if key not in DENSE_MODELS:
        raise ValueError(f"No known dense encoder for variant={variant!r}, dense_model={dense_model!r}")
    return kind == "hybrid", key


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class DenseEmbeddings:
    """Memory-mapped, L2-normalized corpus and query vectors, row-aligned with `question_ids`."""

    key: str
    directory: Path
    manifest: dict[str, Any]
    question_ids: np.ndarray       # (N,) int64, date-sorted
    question_days: np.ndarray      # (N,) int32
    corpus: np.ndarray             # (N, d) float32 memmap
    queries: np.ndarray            # (N, d) float32 memmap
    _row_by_id: dict[int, int] = field(default_factory=dict, repr=False)
    _encoder: Any = field(default=None, repr=False)

    def prefix_end(self, snapshot_day: int) -> int:
        """Number of corpus rows created strictly before `snapshot_day` (Section 3)."""
        return int(np.searchsorted(self.question_days, snapshot_day, side="left"))

    def query_vectors(self, question_ids: np.ndarray) -> np.ndarray:
        """Return precomputed query vectors `(B, d)` for known question IDs."""
        if not self._row_by_id:
            self._row_by_id = {int(qid): i for i, qid in enumerate(self.question_ids)}
        try:
            rows = [self._row_by_id[int(qid)] for qid in question_ids]
        except KeyError as exc:
            raise KeyError(f"Question {exc} has no {self.key} query embedding") from exc
        return np.asarray(self.queries[rows], dtype=np.float32)

    def encode_queries(self, dense_texts: Sequence[str]) -> np.ndarray:
        """Encode new query texts with the exported encoder and prompt (needs the `dense` extra)."""
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer

            model_dir = self.directory / "model"
            if model_dir.is_dir():
                encoder = SentenceTransformer(str(model_dir), device="cpu")
            else:
                encoder = SentenceTransformer(
                    self.manifest["model_id"], revision=self.manifest["model_revision"], device="cpu"
                )
            encoder.max_seq_length = int(self.manifest["max_seq_length"])
            self._encoder = encoder
        vectors = self._encoder.encode(
            list(dense_texts),
            prompt=self.manifest["query_prompt"] or None,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


def load_dense_embeddings(
    embeddings_dir: Path,
    key: str,
    question_ids: np.ndarray,
    question_days: np.ndarray,
    processed_dir: Path | None = None,
) -> DenseEmbeddings:
    """Memory-map the artifact `embeddings_dir/<key>` after checking it against the dataset.

    Rejects incomplete or corrupted artifacts, another model's artifact, rows that do not match the
    store's `question_ids`/`question_days`, and (given `processed_dir`) artifacts embedded from a
    different dataset build.
    """
    directory = Path(embeddings_dir) / key
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing {manifest_path}; run notebooks/08_kaggle_embed_dataset.ipynb on "
            "Kaggle and unzip its output there."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise ValueError(f"Incomplete embedding artifact: {directory}")
    if manifest["model_id"] != DENSE_MODELS[key]:
        raise ValueError(f"{directory} holds {manifest['model_id']}, expected {DENSE_MODELS[key]}")
    for name in _CHECKED_ARRAYS:
        info = manifest["files"][name]
        path = directory / name
        if path.stat().st_size != info["bytes"] or _sha256(path) != info["sha256"]:
            raise ValueError(f"Checksum mismatch: {path}")
    if processed_dir is not None:
        for name, expected in manifest["sources_sha256"].items():
            if _sha256(Path(processed_dir) / name) != expected:
                raise ValueError(
                    f"{directory} was embedded from a different {name} than the one in {processed_dir}; "
                    "embed the current dataset again."
                )

    ids = np.load(directory / "question_ids.npy", allow_pickle=False)
    days = np.load(directory / "question_days.npy", allow_pickle=False)
    if not np.array_equal(ids, question_ids) or not np.array_equal(days, question_days):
        raise ValueError(f"Rows of {directory} do not match the dataset's question order.")
    if not np.array_equal(np.load(directory / "query_ids.npy", allow_pickle=False), ids):
        raise ValueError(f"query_ids and question_ids differ in {directory}")
    corpus = np.load(directory / "question_embeddings.npy", mmap_mode="r", allow_pickle=False)
    queries = np.load(directory / "query_embeddings.npy", mmap_mode="r", allow_pickle=False)
    for matrix in (corpus, queries):
        if matrix.shape != (len(ids), int(manifest["dimension"])) or matrix.dtype != np.float32:
            raise ValueError(f"Unexpected matrix shape or dtype in {directory}: {matrix.shape}")

    return DenseEmbeddings(
        key=key,
        directory=directory,
        manifest=manifest,
        question_ids=ids,
        question_days=days,
        corpus=corpus,
        queries=queries,
    )


def retrieve_dense_prefix_batch(
    query_embeddings: np.ndarray,
    corpus_embeddings_mmap: np.ndarray,
    prefix_end: int,
    top_k: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact prefix cosine search via `Qv @ V[:prefix_end].T` (no FAISS needed at ~100k scale).

    Returns `(indices, scores)` of shape `(B, k)`, best first with ties broken by row. As in
    `retrieve_bm25_batch`, slots with a non-positive score hold index -1 and score 0.
    """
    n_queries = len(query_embeddings)
    k = min(int(top_k), int(prefix_end))
    if n_queries == 0 or k <= 0:
        return np.empty((n_queries, 0), dtype=np.int64), np.empty((n_queries, 0), dtype=np.float64)

    out_idx = np.empty((n_queries, k), dtype=np.int64)
    out_scores = np.empty((n_queries, k), dtype=np.float64)
    prefix = corpus_embeddings_mmap[:prefix_end]
    chunk = 256  # keeps the dense (chunk x prefix) similarity block small
    for start in range(0, n_queries, chunk):
        sims = np.asarray(query_embeddings[start : start + chunk], dtype=np.float32) @ prefix.T
        if k < prefix_end:
            idx = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        else:
            idx = np.broadcast_to(np.arange(prefix_end), sims.shape)
        scores = np.take_along_axis(sims, idx, axis=1)
        order = np.lexsort((idx, -scores), axis=1)
        out_idx[start : start + chunk] = np.take_along_axis(idx, order, axis=1)
        out_scores[start : start + chunk] = np.take_along_axis(scores, order, axis=1)

    non_positive = out_scores <= 0.0
    out_idx[non_positive] = -1
    out_scores[non_positive] = 0.0
    return out_idx, out_scores
