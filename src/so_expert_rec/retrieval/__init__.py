"""Question-text retrieval: BM25, dense prefix search, hybrid RRF, and TextSim (Section 6)."""

from so_expert_rec.retrieval.bm25 import (
    BM25SnapshotIndex,
    build_bm25_index,
    load_bm25_index,
    retrieve_bm25_batch,
)
from so_expert_rec.retrieval.dense import (
    DENSE_MODELS,
    DenseEmbeddings,
    load_dense_embeddings,
    parse_retrieval_variant,
    retrieve_dense_prefix_batch,
)
from so_expert_rec.retrieval.hybrid import (
    build_restart_matrix_with_text_seeds,
    compute_text_sim_scores,
    fuse_retrieval_rrf,
)
from so_expert_rec.retrieval.text import TextRetriever

__all__ = [
    "DENSE_MODELS",
    "BM25SnapshotIndex",
    "DenseEmbeddings",
    "TextRetriever",
    "build_bm25_index",
    "build_restart_matrix_with_text_seeds",
    "compute_text_sim_scores",
    "fuse_retrieval_rrf",
    "load_bm25_index",
    "load_dense_embeddings",
    "parse_retrieval_variant",
    "retrieve_bm25_batch",
    "retrieve_dense_prefix_batch",
]
