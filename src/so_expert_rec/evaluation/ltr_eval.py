"""Milestone 7: B7 LambdaRank features, months 1-4 selection, and the months 5-6 decision (Section 7).

Protocol: every choice (feature set, starting ranking, tree size, number of trees) is made by
leave-one-month-out cross-validation on validation months 1-4. The chosen model is then trained on
all four months and compared once with linear fusion (B6) on months 5-6.
"""

from __future__ import annotations

import gc
import itertools
import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
from scipy import sparse

from so_expert_rec.config import ExperimentConfig
from so_expert_rec.evaluation.metrics import compute_load_concentration, evaluate_ranked_user_ids
from so_expert_rec.evaluation.significance import compare_systems_paired, paired_bootstrap_ci
from so_expert_rec.evaluation.tuning import (
    MonthlyEvalQueries,
    evaluate_systems_on_batches,
    load_eval_queries_by_month,
)
from so_expert_rec.features.availability import (
    compute_days_since_last_answer,
    compute_hour_of_week_share,
)
from so_expert_rec.features.expertise import build_query_tag_weights
from so_expert_rec.features.snapshot import (
    MonthlySnapshot,
    PrecomputedStore,
    build_decayed_activity_matrix,
    build_or_load_bm25_snapshot,
    build_or_load_graph_snapshot,
    build_or_load_snapshot,
    build_recent_tag_counts,
    build_snapshot_question_user_qtau,
    load_question_bm25_texts,
    month_start_ts,
)
from so_expert_rec.graph.builder import HeterogeneousGraph
from so_expert_rec.models.baselines import (
    score_b1_reputation_proxy,
    score_b4_ppr,
    score_b5_fusion,
    score_b6_fusion,
    score_b6_ppr_with_text,
    score_b6_text_sim,
)
from so_expert_rec.models.candidates import build_shared_candidate_pool
from so_expert_rec.models.fusion import (
    make_tie_break_keys,
    normalize_component_scores,
    rank_candidates_with_tie_break,
)
from so_expert_rec.models.ltr import (
    BASE_PARAMS,
    LTRModel,
    feature_importance,
    predict_b7_scores,
    save_ltr_model,
    train_b7_lambdarank,
)
from so_expert_rec.retrieval.bm25 import retrieve_bm25_batch

COMPONENTS = (
    "b0_recent_activity",
    "b1_reputation",
    "b2_decayed_activity",
    "b3_expertise",
    "b4w_ppr",
    "question_ppr",
    "text_sim",
)
# All feature columns, in matrix order. `z_*` is the Section 7 Step 2 per-query normalization.
FEATURE_NAMES = (
    *(f"z_{c}" for c in COMPONENTS),
    "z_hour_of_week_share",
    "days_since_last_answer",
    *COMPONENTS,
    "hour_of_week_share",
)
AVAILABILITY_FEATURES = frozenset(
    {"z_hour_of_week_share", "days_since_last_answer", "hour_of_week_share"}
)
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "z": FEATURE_NAMES[: len(COMPONENTS) + 2],
    "z+raw": FEATURE_NAMES,
}

# Seed weight of the question-seeded PPR feature when the tuned config has gamma = 0, where the
# feature would just repeat `b4w_ppr`. 0.4 is the spec's starting value (Section 9.4), not tuned.
FALLBACK_SEED_GAMMA = 0.4

# The whole search space; it is searched on months 1-4 only.
GRID: dict[str, tuple[Any, ...]] = {
    "base": ("none", "b6"),
    "feature_set": ("z", "z+raw"),
    "num_leaves": (4, 8, 16),
    "min_data_in_leaf": (500, 100),
}
ITERATIONS = (5, 10, 20, 30, 50, 75, 100, 150, 200)

REFERENCE_SYSTEMS = ("B3", "B5", "B6")
METRICS = ("ndcg@10", "recall@5", "recall@10", "mrr@10")
MAX_MONTH_MATRIX_BYTES = 2 * 1024**3


@dataclass(frozen=True)
class LTRSetting:
    """One LTR configuration. `base="b6"` boosts from the linear-fusion score instead of from 0."""

    base: str
    feature_set: str
    num_leaves: int
    min_data_in_leaf: int
    iterations: int
    availability: bool = True

    def feature_names(self) -> list[str]:
        names = FEATURE_SETS[self.feature_set]
        return [n for n in names if self.availability or n not in AVAILABILITY_FEATURES]

    def params(self) -> dict[str, Any]:
        return {"num_leaves": self.num_leaves, "min_data_in_leaf": self.min_data_in_leaf}

    def complexity(self) -> tuple[Any, ...]:
        """Sort key, simplest first (Section 9.4: prefer the simpler of two tied configurations)."""
        return (
            self.base != "none",
            len(FEATURE_SETS[self.feature_set]),
            self.num_leaves,
            -self.min_data_in_leaf,
            self.iterations,
        )


@dataclass
class MonthFeatures:
    """Features and labels of every (query, pool user) pair in one month."""

    month: str
    question_ids: np.ndarray            # (B,)
    pool_user_ids: np.ndarray           # (P,)
    asker_pos: np.ndarray               # (B,) position in the pool, -1 if not in it
    ground_truth: list[dict[int, int]]  # full ground truth, including out-of-pool answerers
    tie_keys: np.ndarray                # (B, P)
    x: np.ndarray                       # (B, P, F) float32, columns FEATURE_NAMES
    labels: np.ndarray                  # (B, P) int8
    reference_scores: dict[str, np.ndarray]  # B3 / B5 / B6 -> (B, P)
    b6_base: np.ndarray                 # (B, P) B6 score scaled to unit std per query


def retrieve_similar_questions(
    batch: MonthlyEvalQueries,
    snapshot: MonthlySnapshot,
    config: ExperimentConfig,
    store: PrecomputedStore,
    question_texts: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Retrieve past questions for one month's queries: `(indices, scores)` as `retrieve_bm25_batch`.

    The only text-retrieval call in this module. Dense and hybrid variants use Milestone 6's retriever.
    """
    if config.retrieval.variant != "bm25":
        try:
            from so_expert_rec.features.snapshot import build_text_retriever
        except ImportError as exc:
            raise NotImplementedError(
                f"retrieval.variant={config.retrieval.variant!r} needs Milestone 6 retrieval."
            ) from exc
        retriever = build_text_retriever(
            month=batch.month,
            config=config,
            processed_dir=config.paths.processed_dir,
            snapshots_dir=config.paths.snapshots_dir,
            store=store,
            question_bm25_texts=question_texts,
        )
        return retriever.retrieve(batch.bm25_texts, batch.question_ids, config.retrieval.top_k)
    index = build_or_load_bm25_snapshot(
        month=batch.month,
        processed_dir=config.paths.processed_dir,
        snapshots_dir=config.paths.snapshots_dir,
        store=store,
        snapshot=snapshot,
        question_bm25_texts=question_texts,
    )
    return retrieve_bm25_batch(index, batch.bm25_texts, top_k=config.retrieval.top_k)


def load_query_timestamps(eval_queries_parquet: Path, question_ids: np.ndarray) -> np.ndarray:
    """Return each question's creation time in UTC epoch seconds."""
    con = duckdb.connect()
    try:
        rows = con.execute(
            "SELECT question_id::BIGINT, EPOCH(creation_date)::DOUBLE FROM read_parquet(?)",
            [str(eval_queries_parquet)],
        ).fetchall()
    finally:
        con.close()
    by_id = dict(rows)
    return np.asarray([by_id[int(q)] for q in question_ids], dtype=np.float64)


def assemble_b7_feature_matrix_chunk(
    components: dict[str, np.ndarray],
    hour_share: np.ndarray | None,
    days_since_pool: np.ndarray | None,
    feature_names: tuple[str, ...] | list[str] = FEATURE_NAMES,
) -> np.ndarray:
    """Assemble `(c_n, P, len(feature_names))` float32 B7 features for one query chunk."""
    first = next(iter(components.values()))
    n_q, n_p = first.shape
    x = np.empty((n_q, n_p, len(feature_names)), dtype=np.float32)
    z_cache: dict[str, np.ndarray] = {}

    for f, name in enumerate(feature_names):
        if name == "days_since_last_answer":
            assert days_since_pool is not None
            x[:, :, f] = days_since_pool
        elif name.startswith("z_"):
            raw_key = name[2:]
            if raw_key not in z_cache:
                raw_arr = hour_share if raw_key == "hour_of_week_share" else components[raw_key]
                assert raw_arr is not None
                z_cache[raw_key] = normalize_component_scores(raw_arr)
            x[:, :, f] = z_cache[raw_key]
        elif name == "hour_of_week_share":
            assert hour_share is not None
            x[:, :, f] = hour_share
        else:
            x[:, :, f] = components[name]
    return x


def compute_b7_feature_chunk(
    c_pi: sparse.csr_matrix,
    c_r_idx: np.ndarray,
    c_r_scores: np.ndarray,
    c_query_ts: np.ndarray,
    c_tie_keys: np.ndarray,
    snap: MonthlySnapshot,
    graph: HeterogeneousGraph,
    pool: np.ndarray,
    recent_sub: sparse.csr_matrix | None,
    n_tau_sub: sparse.csr_matrix | None,
    exp_mat_sub: sparse.csr_matrix | None,
    qu_qtau: sparse.csr_matrix,
    days_since_pool: np.ndarray,
    answer_user_idx: np.ndarray,
    answer_ts: np.ndarray,
    snap_ts: float,
    config: ExperimentConfig,
    b5_fusion: tuple[str, dict[str, float]],
    fallback_seed_gamma: float = FALLBACK_SEED_GAMMA,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Compute `(x_chunk, b6_base_chunk, ref_scores_chunk)` for one query chunk."""
    c_n = c_pi.shape[0]
    n_p = len(pool)
    n_users = snap.num_users

    b0 = (
        np.asarray((c_pi @ recent_sub).toarray(), dtype=np.float64)
        if recent_sub is not None and n_p > 0
        else np.empty((c_n, n_p), dtype=np.float64)
    )
    b1 = score_b1_reputation_proxy(snap.user_reputation_proxy, c_n, pool)
    b2 = (
        np.asarray((c_pi @ n_tau_sub).toarray(), dtype=np.float64)
        if n_tau_sub is not None and n_p > 0
        else np.empty((c_n, n_p), dtype=np.float64)
    )
    b3 = (
        np.asarray((c_pi @ exp_mat_sub).toarray(), dtype=np.float64)
        if exp_mat_sub is not None and n_p > 0
        else np.empty((c_n, n_p), dtype=np.float64)
    )

    ppr_args = {
        "damping": config.graph.damping,
        "tol": config.graph.ppr_tol,
        "max_iter": config.graph.ppr_max_iter,
    }
    b4w = score_b4_ppr(c_pi, graph, pool, **ppr_args)
    tuned_gamma = config.retrieval.seed_gamma
    b6_ppr = score_b6_ppr_with_text(c_pi, c_r_idx, c_r_scores, graph, pool, gamma=tuned_gamma, **ppr_args)
    q_ppr = (
        b6_ppr
        if tuned_gamma > 0
        else score_b6_ppr_with_text(
            c_pi, c_r_idx, c_r_scores, graph, pool, gamma=fallback_seed_gamma, **ppr_args
        )
    )
    text_sim = score_b6_text_sim(c_r_idx, c_r_scores, qu_qtau, pool)

    components = {
        "b0_recent_activity": b0,
        "b1_reputation": b1,
        "b2_decayed_activity": b2,
        "b3_expertise": b3,
        "b4w_ppr": b4w,
        "question_ppr": q_ppr,
        "text_sim": text_sim,
    }
    fuse_args = {"rrf_k": config.retrieval.rrf_k, "tie_break_keys": c_tie_keys}
    b5 = score_b5_fusion(b3, b4w, method=b5_fusion[0], weights=b5_fusion[1], **fuse_args)
    b6 = score_b6_fusion(
        b3,
        b6_ppr,
        text_sim,
        method=config.fusion.method,
        weights=config.fusion.weights,
        **fuse_args,
    )
    b6_std = b6.std(axis=1, keepdims=True)
    b6_base = b6 / np.where(b6_std > 0, b6_std, 1.0)

    hour_share = compute_hour_of_week_share(
        answer_user_idx, answer_ts, c_query_ts, pool, n_users, snap_ts
    )
    x_chunk = assemble_b7_feature_matrix_chunk(components, hour_share, days_since_pool, FEATURE_NAMES)
    return x_chunk, b6_base, {"B3": b3, "B5": b5, "B6": b6}


def build_month_features(
    batch: MonthlyEvalQueries,
    config: ExperimentConfig,
    store: PrecomputedStore,
    b5_fusion: tuple[str, dict[str, float]],
    question_texts: list[str] | None = None,
    query_chunk_size: int = 256,
    memmap_dir: Path | None = None,
    store_reference_scores: bool = True,
) -> MonthFeatures:
    """Compute all B7 features for one month from snapshot `S_M` in query chunks.

    When `memmap_dir` is provided, the `(n_q, n_p, F)` feature matrix and auxiliary large arrays
    are stored as disk-backed `np.memmap` files instead of exceeding RAM limits.
    """
    if config.graph.one_hop_only:
        raise ValueError("B7 does not support the one_hop_only ablation.")
    paths = config.paths
    snap = build_or_load_snapshot(
        batch.month, config, paths.processed_dir, paths.snapshots_dir, store=store
    )
    graph = build_or_load_graph_snapshot(
        batch.month, config, paths.processed_dir, paths.snapshots_dir, store=store, snapshot=snap
    )
    pool = build_shared_candidate_pool(
        snap.user_last_answer_day, snap.snapshot_day, config.candidates.activity_window_days
    )
    pool_uids = store.user_ids[pool]
    pos_of = {int(u): p for p, u in enumerate(pool_uids)}
    n_q, n_p = len(batch.question_ids), len(pool)
    n_bytes = n_q * n_p * len(FEATURE_NAMES) * 4
    if memmap_dir is None and n_bytes > MAX_MONTH_MATRIX_BYTES:
        raise MemoryError(
            f"{batch.month}: feature matrix would need {n_bytes / 1024**3:.1f} GiB "
            f"({n_q} queries x {n_p} candidates). Pass memmap_dir to spill to disk."
        )
    tie_keys = make_tie_break_keys(batch.question_ids, n_p, seed=config.fusion.tie_break_seed)
    pi = build_query_tag_weights(
        batch.query_tag_matrix, snap.expertise.tag_idf, uniform=config.graph.uniform_tag_weights
    )
    snap_ts = month_start_ts(batch.month)

    # Pre-slice month-level sparse matrices once
    e_mat = (
        snap.expertise.e_sum
        if config.quality.expertise_variant == "E_sum"
        else snap.expertise.e_prod
    )
    n_tau = build_decayed_activity_matrix(
        store, snap.snapshot_day, snap_ts, tau_days=config.baselines.b2_tau_days
    )
    recent = build_recent_tag_counts(store, snap.snapshot_day, config.baselines.b0_window_days)
    recent_sub = recent.tocsc()[:, pool].tocsr() if n_p > 0 else None
    n_tau_sub = n_tau.tocsc()[:, pool].tocsr() if n_p > 0 else None
    exp_mat_sub = e_mat.tocsc()[:, pool].tocsr() if n_p > 0 else None

    r_idx, r_scores = retrieve_similar_questions(batch, snap, config, store, question_texts)
    qu_qtau, _, _, _ = build_snapshot_question_user_qtau(store, snap)

    query_ts = load_query_timestamps(paths.processed_dir / "eval_queries.parquet", batch.question_ids)
    n_users = len(store.user_ids)
    ans_ts = store.cum_votes.answer_ts
    days_since_pool = compute_days_since_last_answer(
        store.answer_user_idx, ans_ts, n_users, snap_ts
    )[pool]

    x_shape = (n_q, n_p, len(FEATURE_NAMES))
    base_shape = (n_q, n_p)
    if memmap_dir is not None:
        mm_dir = Path(memmap_dir)
        mm_dir.mkdir(parents=True, exist_ok=True)
        x: np.ndarray = np.memmap(
            mm_dir / f"{batch.month}_x.dat", dtype=np.float32, mode="w+", shape=x_shape
        )
        b6_base: np.ndarray = np.memmap(
            mm_dir / f"{batch.month}_b6_base.dat", dtype=np.float64, mode="w+", shape=base_shape
        )
        reference_scores: dict[str, np.ndarray] = (
            {
                s: np.memmap(
                    mm_dir / f"{batch.month}_ref_{s}.dat",
                    dtype=np.float64,
                    mode="w+",
                    shape=base_shape,
                )
                for s in REFERENCE_SYSTEMS
            }
            if store_reference_scores
            else {}
        )
    else:
        x = np.empty(x_shape, dtype=np.float32)
        b6_base = np.empty(base_shape, dtype=np.float64)
        reference_scores = (
            {s: np.empty(base_shape, dtype=np.float64) for s in REFERENCE_SYSTEMS}
            if store_reference_scores
            else {}
        )

    chunk_sz = max(1, int(query_chunk_size))
    for c_start in range(0, n_q, chunk_sz):
        c_end = min(c_start + chunk_sz, n_q)
        x_c, b6_base_c, ref_c = compute_b7_feature_chunk(
            c_pi=pi[c_start:c_end],
            c_r_idx=r_idx[c_start:c_end],
            c_r_scores=r_scores[c_start:c_end],
            c_query_ts=query_ts[c_start:c_end],
            c_tie_keys=tie_keys[c_start:c_end],
            snap=snap,
            graph=graph,
            pool=pool,
            recent_sub=recent_sub,
            n_tau_sub=n_tau_sub,
            exp_mat_sub=exp_mat_sub,
            qu_qtau=qu_qtau,
            days_since_pool=days_since_pool,
            answer_user_idx=store.answer_user_idx,
            answer_ts=ans_ts,
            snap_ts=snap_ts,
            config=config,
            b5_fusion=b5_fusion,
        )
        x[c_start:c_end] = x_c
        b6_base[c_start:c_end] = b6_base_c
        if store_reference_scores:
            for s, arr in ref_c.items():
                reference_scores[s][c_start:c_end] = arr

    if isinstance(x, np.memmap):
        x.flush()
    if isinstance(b6_base, np.memmap):
        b6_base.flush()
    for arr in reference_scores.values():
        if isinstance(arr, np.memmap):
            arr.flush()

    labels = np.zeros((n_q, n_p), dtype=np.int8)
    for i, gt in enumerate(batch.useful_ground_truth):
        for uid, rel in gt.items():
            if uid in pos_of:
                labels[i, pos_of[uid]] = rel

    return MonthFeatures(
        month=batch.month,
        question_ids=batch.question_ids,
        pool_user_ids=pool_uids,
        asker_pos=np.asarray(
            [pos_of.get(int(a), -1) if a is not None else -1 for a in batch.asker_ids],
            dtype=np.int64,
        ),
        ground_truth=batch.useful_ground_truth,
        tie_keys=tie_keys,
        x=x,
        labels=labels,
        reference_scores=reference_scores,
        b6_base=b6_base,
    )


def _chunk_keep_mask(labels_chunk: np.ndarray, asker_chunk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return `(keep_mask, has_positive_query)` excluding askers and queries with no positive."""
    c_keep = np.ones(labels_chunk.shape, dtype=bool)
    has_asker = np.flatnonzero(asker_chunk >= 0)
    if has_asker.size > 0:
        c_keep[has_asker, asker_chunk[has_asker]] = False
    has_pos = ((labels_chunk > 0) & c_keep).any(axis=1)
    c_keep &= has_pos[:, None]
    return c_keep, has_pos


def flatten_training_rows(
    months: list[MonthFeatures],
    feature_names: list[str],
    base: str = "none",
    memmap_dir: Path | None = None,
    query_chunk_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Stack months into `(features, labels, group_sizes, init_scores)` for LambdaRank.

    Keeps every pool user except the asker. Queries without a relevant user in their pool are left
    out: LambdaRank learns only from pairs with different labels, so they carry no signal.
    Uses a two-pass preallocated buffer (or disk-backed memmap when `memmap_dir` is provided).
    """
    cols = [FEATURE_NAMES.index(n) for n in feature_names]
    chunk_sz = max(1, int(query_chunk_size))

    # Pass 1: count rows and group sizes per query without copying feature blocks
    sizes_list: list[np.ndarray] = []
    total_rows = 0
    for m in months:
        n_q = m.labels.shape[0]
        for c_start in range(0, n_q, chunk_sz):
            c_end = min(c_start + chunk_sz, n_q)
            c_keep, has_pos = _chunk_keep_mask(m.labels[c_start:c_end], m.asker_pos[c_start:c_end])
            if has_pos.any():
                per_q = c_keep[has_pos].sum(axis=1)
                sizes_list.append(per_q)
                total_rows += int(per_q.sum())

    if total_rows == 0:
        empty_x = np.empty((0, len(cols)), dtype=np.float32)
        empty_y = np.empty(0, dtype=np.int8)
        empty_sizes = np.empty(0, dtype=np.int64)
        empty_init = np.empty(0, dtype=np.float64) if base == "b6" else None
        return empty_x, empty_y, empty_sizes, empty_init

    if memmap_dir is not None:
        mm_dir = Path(memmap_dir)
        mm_dir.mkdir(parents=True, exist_ok=True)
        x_out: np.ndarray = np.memmap(
            mm_dir / "train_x.dat", dtype=np.float32, mode="w+", shape=(total_rows, len(cols))
        )
    else:
        x_out = np.empty((total_rows, len(cols)), dtype=np.float32)
    y_out = np.empty(total_rows, dtype=np.int8)
    init_out = np.empty(total_rows, dtype=np.float64) if base == "b6" else None

    # Pass 2: stream chunks directly into preallocated output
    offset = 0
    for m in months:
        n_q = m.labels.shape[0]
        for c_start in range(0, n_q, chunk_sz):
            c_end = min(c_start + chunk_sz, n_q)
            c_keep, has_pos = _chunk_keep_mask(m.labels[c_start:c_end], m.asker_pos[c_start:c_end])
            if not has_pos.any():
                continue
            q_rel = np.flatnonzero(has_pos)
            sub_keep = c_keep[q_rel]
            q_abs = c_start + q_rel
            n_rows = int(sub_keep.sum())
            x_slice = np.asarray(m.x[q_abs], dtype=np.float32)
            x_out[offset : offset + n_rows] = x_slice[sub_keep][:, cols]
            y_out[offset : offset + n_rows] = m.labels[q_abs][sub_keep]
            if init_out is not None:
                init_out[offset : offset + n_rows] = m.b6_base[q_abs][sub_keep]
            offset += n_rows

    if isinstance(x_out, np.memmap):
        x_out.flush()
    return x_out, y_out, np.concatenate(sizes_list), init_out


def train_setting(
    months: list[MonthFeatures],
    setting: LTRSetting,
    memmap_dir: Path | None = None,
    query_chunk_size: int = 128,
) -> LTRModel:
    names = setting.feature_names()
    x, y, sizes, init = flatten_training_rows(
        months, names, setting.base, memmap_dir=memmap_dir, query_chunk_size=query_chunk_size
    )
    model = train_b7_lambdarank(
        x, y, sizes, names, setting.params(), num_iterations=setting.iterations, init_scores=init
    )
    del x, y, sizes, init
    if memmap_dir is not None:
        train_file = Path(memmap_dir) / "train_x.dat"
        if train_file.exists():
            train_file.unlink()
    return model


def score_month(
    model: LTRModel,
    month: MonthFeatures,
    base: str,
    iterations: int | None = None,
    query_chunk_size: int = 256,
) -> np.ndarray:
    """Return B7 scores `(B, P)` for the full pool of one month (scored in query chunks)."""
    cols = [FEATURE_NAMES.index(n) for n in model.feature_names]
    n_q, n_p = month.labels.shape
    out = np.empty((n_q, n_p), dtype=np.float64)
    chunk_sz = max(1, int(query_chunk_size))
    for c_start in range(0, n_q, chunk_sz):
        c_end = min(c_start + chunk_sz, n_q)
        rows = np.asarray(month.x[c_start:c_end, :, cols], dtype=np.float32).reshape(-1, len(cols))
        init = np.asarray(month.b6_base[c_start:c_end], dtype=np.float64).ravel() if base == "b6" else None
        out[c_start:c_end] = predict_b7_scores(model, rows, iterations, init).reshape(c_end - c_start, n_p)
    return out


def evaluate_model_on_months(
    model: LTRModel,
    months: list[MonthFeatures],
    base: str,
    iterations: int | None = None,
    query_chunk_size: int = 256,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Score and rank each month in query chunks without materializing full-month score arrays."""
    cols = [FEATURE_NAMES.index(n) for n in model.feature_names]
    chunk_sz = max(1, int(query_chunk_size))
    per_chunk: list[dict[str, np.ndarray]] = []
    top5: list[np.ndarray] = []
    for m in months:
        n_q, n_p = m.labels.shape
        k = min(10, len(m.pool_user_ids))
        for c_start in range(0, n_q, chunk_sz):
            c_end = min(c_start + chunk_sz, n_q)
            rows = np.asarray(m.x[c_start:c_end, :, cols], dtype=np.float32).reshape(-1, len(cols))
            init = np.asarray(m.b6_base[c_start:c_end], dtype=np.float64).ravel() if base == "b6" else None
            scores = predict_b7_scores(model, rows, iterations, init).reshape(c_end - c_start, n_p)
            ranked = m.pool_user_ids[
                rank_candidates_with_tie_break(
                    scores, m.asker_pos[c_start:c_end], m.tie_keys[c_start:c_end], k
                )
            ]
            per_chunk.append(evaluate_ranked_user_ids(ranked, m.ground_truth[c_start:c_end]))
            if k >= 5:
                top5.append(ranked[:, :5])
    metrics = (
        {k: np.concatenate([r[k] for r in per_chunk]) for k in METRICS}
        if per_chunk
        else {k: np.empty(0, dtype=np.float64) for k in METRICS}
    )
    return metrics, np.vstack(top5) if top5 else np.empty((0, 5), dtype=np.int64)


def evaluate_scores(
    months: list[MonthFeatures], scores: list[np.ndarray]
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Rank each month's full pool; return per-query metrics and the top-5 user ids."""
    per_month, top5 = [], []
    for m, s in zip(months, scores):
        k = min(10, len(m.pool_user_ids))
        ranked = m.pool_user_ids[rank_candidates_with_tie_break(s, m.asker_pos, m.tie_keys, k)]
        per_month.append(evaluate_ranked_user_ids(ranked, m.ground_truth))
        if k >= 5:
            top5.append(ranked[:, :5])
    metrics = {k: np.concatenate([r[k] for r in per_month]) for k in METRICS}
    return metrics, np.vstack(top5) if top5 else np.empty((0, 5), dtype=np.int64)


def summarize(
    months: list[MonthFeatures], metrics: dict[str, np.ndarray], top5: np.ndarray
) -> dict[str, float]:
    mean_pool = round(float(np.mean([len(m.pool_user_ids) for m in months])))
    share, gini = compute_load_concentration(top5, max(1, mean_pool))
    return {
        **{k: float(v.mean()) for k, v in metrics.items()},
        "top1pct_slot_share": share,
        "gini_top5": gini,
    }


def cross_validate(
    months: list[MonthFeatures],
    settings: list[LTRSetting],
    iterations: tuple[int, ...],
    memmap_dir: Path | None = None,
    query_chunk_size: int = 256,
) -> dict[LTRSetting, np.ndarray]:
    """Leave-one-month-out per-query NDCG@10 for each setting at each iteration count.

    Groups settings by `(base, feature_set, availability)` so each fold builds its flat training
    matrix once, trains one setting at a time, and immediately frees models and temp memmaps.
    """
    max_iters = max(iterations)
    grouped: dict[tuple[str, str, bool], list[LTRSetting]] = {}
    for s in settings:
        grouped.setdefault((s.base, s.feature_set, s.availability), []).append(s)

    n_folds = len(months)
    fold_ndcg: dict[tuple[LTRSetting, int], list[np.ndarray]] = {
        (s, n): [np.empty(0, dtype=np.float64)] * n_folds
        for s in settings
        for n in iterations
    }

    for (base, _fset, _avail), group_settings in grouped.items():
        names = group_settings[0].feature_names()
        for fold_idx, val_m in enumerate(months):
            train_months = [o for o in months if o is not val_m]
            x, y, sizes, init = flatten_training_rows(
                train_months,
                names,
                base,
                memmap_dir=memmap_dir,
                query_chunk_size=query_chunk_size,
            )
            for s in group_settings:
                model = train_b7_lambdarank(
                    x, y, sizes, names, s.params(), num_iterations=max_iters, init_scores=init
                )
                for n in iterations:
                    metrics, _ = evaluate_model_on_months(
                        model, [val_m], base, iterations=n, query_chunk_size=query_chunk_size
                    )
                    fold_ndcg[(s, n)][fold_idx] = metrics["ndcg@10"]
                del model
                gc.collect()
            del x, y, sizes, init
            if memmap_dir is not None:
                train_file = Path(memmap_dir) / "train_x.dat"
                if train_file.exists():
                    train_file.unlink()
            gc.collect()

    out: dict[LTRSetting, np.ndarray] = {}
    for s in settings:
        for n in iterations:
            key = LTRSetting(**{**asdict(s), "iterations": n})
            out[key] = np.concatenate(fold_ndcg[(s, n)])
    return out


def select_setting(
    cv: dict[LTRSetting, np.ndarray], n_bootstrap: int, alpha: float, seed: int
) -> tuple[LTRSetting, list[dict[str, Any]]]:
    """Pick a setting by the Section 9.4 rule and return it with the full CV table.

    Each configuration uses its best iteration count. Among configurations whose paired bootstrap
    CI against the best one does not exclude 0, the simplest wins.
    """
    best_by_config: dict[tuple[Any, ...], LTRSetting] = {}
    for s, ndcg in cv.items():
        key = s.complexity()[:-1]
        cur = best_by_config.get(key)
        if cur is None or ndcg.mean() > cv[cur].mean():
            best_by_config[key] = s
    best = max(best_by_config.values(), key=lambda s: cv[s].mean())
    table, tied = [], []
    for s in sorted(best_by_config.values(), key=lambda s: -cv[s].mean()):
        delta, lo, hi = paired_bootstrap_ci(cv[s], cv[best], n_bootstrap, alpha, seed)
        if hi >= 0.0:
            tied.append(s)
        table.append(
            {
                **asdict(s),
                "cv_ndcg@10": float(cv[s].mean()),
                "delta_vs_best": delta,
                "ci": [lo, hi],
                "tied_with_best": hi >= 0.0,
            }
        )
    return min(tied, key=LTRSetting.complexity), table


def check_reproduction(
    months: list[MonthFeatures],
    batches: list[MonthlyEvalQueries],
    config: ExperimentConfig,
    store: PrecomputedStore,
    b5_fusion: tuple[str, dict[str, float]],
    question_texts: list[str] | None,
) -> dict[str, float]:
    """Largest per-query metric gap between our B3/B5/B6 and `evaluate_systems_on_batches`."""
    ref = evaluate_systems_on_batches(
        batches,
        config,
        store,
        config.paths.processed_dir,
        config.paths.snapshots_dir,
        systems=REFERENCE_SYSTEMS,
        b5_fusion_override=b5_fusion,
        question_bm25_texts=question_texts,
    )
    gaps = {}
    for s in REFERENCE_SYSTEMS:
        ours, _ = evaluate_scores(months, [m.reference_scores[s] for m in months])
        gaps[s] = max(float(np.abs(ours[k] - ref["per_query"][s][k]).max()) for k in METRICS)
    if max(gaps.values()) > 1e-12:
        raise RuntimeError(f"B3/B5/B6 do not match evaluate_systems_on_batches: {gaps}")
    return gaps


def run_milestone7(
    config: ExperimentConfig,
    b5_fusion: tuple[str, dict[str, float]],
    output_dir: Path,
    cv_only: bool = False,
    query_chunk_size: int = 256,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Select B7 on months 1-4 and, unless `cv_only`, decide adopt/reject on months 5-6."""
    splits, ev = config.splits, config.evaluation
    if not splits.val_tune_end < splits.val_check_start <= splits.val_check_end < splits.test_main_start:
        raise ValueError("Expected months 1-4 < months 5-6 < test split.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    processed = config.paths.processed_dir
    store = PrecomputedStore.load(processed)
    texts = load_question_bm25_texts(processed, store)

    with tempfile.TemporaryDirectory(prefix="ltr_cache_", dir=cache_dir or output_dir) as tmp_root:
        tmp_path = Path(tmp_root)

        def load_split(
            start: str, end: str, sub_dir: Path
        ) -> tuple[list[MonthFeatures], dict[str, float]]:
            batches = load_eval_queries_by_month(
                processed / "eval_queries.parquet",
                processed / "labels.parquet",
                store.tag_to_idx,
                start,
                end,
            )
            feats = [
                build_month_features(
                    b,
                    config,
                    store,
                    b5_fusion,
                    texts,
                    query_chunk_size=query_chunk_size,
                    memmap_dir=sub_dir,
                )
                for b in batches
            ]
            return feats, check_reproduction(feats, batches, config, store, b5_fusion, texts)

        # Months 1-4: select everything
        tune_dir = tmp_path / "tune"
        tune, tune_gaps = load_split(splits.val_tune_start, splits.val_tune_end, tune_dir)
        settings = [
            LTRSetting(**dict(zip(GRID, values)), iterations=0)
            for values in itertools.product(*GRID.values())
        ]
        cv = cross_validate(
            tune, settings, ITERATIONS, memmap_dir=tune_dir, query_chunk_size=query_chunk_size
        )
        chosen, table = select_setting(cv, ev.bootstrap_samples, ev.alpha, ev.random_seed)
        no_avail = LTRSetting(**{**asdict(chosen), "availability": False})
        cv_no_avail = cross_validate(
            tune,
            [no_avail],
            (chosen.iterations,),
            memmap_dir=tune_dir,
            query_chunk_size=query_chunk_size,
        )[no_avail]

        refs_tune = {
            s: summarize(tune, *evaluate_scores(tune, [m.reference_scores[s] for m in tune]))
            for s in REFERENCE_SYSTEMS
        }
        model = train_setting(
            tune, chosen, memmap_dir=tune_dir, query_chunk_size=query_chunk_size
        )
        train_fit, _ = evaluate_model_on_months(
            model, tune, chosen.base, query_chunk_size=query_chunk_size
        )
        result: dict[str, Any] = {
            "months_1_4": {
                "months": [m.month for m in tune],
                "num_queries": sum(len(m.question_ids) for m in tune),
                "pool_sizes": [len(m.pool_user_ids) for m in tune],
                "reference_systems": refs_tune,
                "cv_table": table,
                "cv_ndcg@10": {"B7": float(cv[chosen].mean()), "B7_no_avail": float(cv_no_avail.mean())},
                "in_sample_ndcg@10": float(train_fit["ndcg@10"].mean()),
            },
            "chosen": {**asdict(chosen), "features": chosen.feature_names()},
            "fixed_params": BASE_PARAMS,
            "grid": {**GRID, "iterations": ITERATIONS},
            "b5_fusion": {"method": b5_fusion[0], "weights": b5_fusion[1]},
            "b2_tau_days": config.baselines.b2_tau_days,
            "fallback_seed_gamma": FALLBACK_SEED_GAMMA,
            "feature_importance": feature_importance(model),
            "reproduction_max_abs_gap": {"months_1_4": tune_gaps},
        }
        if cv_only:
            return result

        # Train no-availability ablation before releasing months 1-4 memmaps
        model_no_avail = train_setting(
            tune, no_avail, memmap_dir=tune_dir, query_chunk_size=query_chunk_size
        )
        del tune
        gc.collect()
        for f in tune_dir.glob("*.dat"):
            f.unlink()

        # Months 5-6: one comparison
        check_dir = tmp_path / "check"
        check, check_gaps = load_split(splits.val_check_start, splits.val_check_end, check_dir)
        result["reproduction_max_abs_gap"]["months_5_6"] = check_gaps
        evals: dict[str, tuple[dict[str, np.ndarray], np.ndarray]] = {
            s: evaluate_scores(check, [m.reference_scores[s] for m in check])
            for s in REFERENCE_SYSTEMS
        }
        evals["B7"] = evaluate_model_on_months(
            model, check, chosen.base, query_chunk_size=query_chunk_size
        )
        evals["B7_no_avail"] = evaluate_model_on_months(
            model_no_avail, check, chosen.base, query_chunk_size=query_chunk_size
        )

        def compare(a: str, b: str) -> dict[str, Any]:
            r = compare_systems_paired(
                f"{a}_vs_{b}",
                a,
                b,
                evals[a][0]["ndcg@10"],
                evals[b][0]["ndcg@10"],
                n_bootstrap=ev.bootstrap_samples,
                n_trials=ev.randomization_trials,
                alpha=ev.alpha,
                seed=ev.random_seed,
            )
            return {
                "delta": r.delta_mean, "ci": [r.ci_low, r.ci_high], "p_value": r.raw_p_value
            }

        per_month_ndcg: dict[str, dict[str, float]] = {}
        offset = 0
        for m in check:
            n_q = len(m.question_ids)
            per_month_ndcg[m.month] = {
                s: float(e[0]["ndcg@10"][offset : offset + n_q].mean()) for s, e in evals.items()
            }
            offset += n_q

        primary = compare("B7", "B6")
        result["months_5_6"] = {
            "months": [m.month for m in check],
            "num_queries": sum(len(m.question_ids) for m in check),
            "pool_sizes": [len(m.pool_user_ids) for m in check],
            "systems": {s: summarize(check, *e) for s, e in evals.items()},
            "per_month_ndcg@10": per_month_ndcg,
            "primary_B7_vs_B6": primary,
            "descriptive": {
                f"{a}_vs_{b}": compare(a, b)
                for a, b in (
                    ("B7", "B3"),
                    ("B7", "B5"),
                    ("B7", "B7_no_avail"),
                    ("B7_no_avail", "B6"),
                )
            },
        }
        result["decision"] = "adopt" if primary["ci"][0] > 0.0 else "reject"
        save_ltr_model(model, output_dir / "milestone7_b7_model.txt")
        (output_dir / "milestone7_ltr.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
