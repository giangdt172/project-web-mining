"""One retrieval interface over the BM25, dense and hybrid variants (Section 6)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from so_expert_rec.retrieval.bm25 import BM25SnapshotIndex, retrieve_bm25_batch
from so_expert_rec.retrieval.dense import DenseEmbeddings, retrieve_dense_prefix_batch
from so_expert_rec.retrieval.hybrid import fuse_retrieval_rrf


@dataclass
class TextRetriever:
    """Point-in-time retriever over the `num_docs` questions created before month `M`.

    Uses BM25 when only `bm25` is set, dense when only `dense` is set, and hybrid RRF when both are.
    """

    num_docs: int
    bm25: BM25SnapshotIndex | None = None
    dense: DenseEmbeddings | None = None
    rrf_k: int = 60

    def __post_init__(self) -> None:
        if self.bm25 is None and self.dense is None:
            raise ValueError("TextRetriever needs a BM25 index, dense embeddings, or both.")

    def retrieve(
        self, bm25_texts: Sequence[str], question_ids: np.ndarray, top_k: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(B, k)` historical question indices (-1 = empty slot) and non-negative scores."""
        return self.retrieve_many_k(bm25_texts, question_ids, [top_k])[int(top_k)]

    def retrieve_many_k(
        self, bm25_texts: Sequence[str], question_ids: np.ndarray, top_ks: Sequence[int]
    ) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Retrieve for several `K`, searching once. Hybrid fuses the two top-`K` lists per `K`."""
        max_k = max(int(k) for k in top_ks)
        lists: list[tuple[np.ndarray, np.ndarray]] = []
        if self.bm25 is not None:
            lists.append(retrieve_bm25_batch(self.bm25, bm25_texts, top_k=max_k))
        if self.dense is not None:
            lists.append(
                retrieve_dense_prefix_batch(
                    self.dense.query_vectors(question_ids), self.dense.corpus, self.num_docs, max_k
                )
            )
        out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for k in (int(k) for k in top_ks):
            if len(lists) == 2:
                out[k] = fuse_retrieval_rrf(
                    lists[0][0][:, :k], lists[1][0][:, :k], top_k=k, rrf_k=self.rrf_k
                )
            else:
                out[k] = (lists[0][0][:, :k], lists[0][1][:, :k])
        return out
