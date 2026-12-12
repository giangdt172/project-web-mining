"""Monthly evaluation query loading and point-in-time segment metadata."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
from scipy import sparse

from so_expert_rec.features.snapshot import PrecomputedStore, month_start_day


@dataclass
class MonthlyEvalQueries:
    """Evaluable queries for a single calendar month `YYYY-MM`."""

    month: str
    question_ids: np.ndarray                      # (B,) int64
    asker_ids: list[int | None]                   # length B
    query_tag_matrix: sparse.csr_matrix           # (B, |T|)
    useful_ground_truth: list[dict[int, int]]     # {user_id: relevance in {1, 2}}
    responded_ground_truth: list[dict[int, int]]  # {user_id: 1}
    bm25_texts: list[str]                         # length B (initial PostHistory BM25 text)


def load_eval_queries_by_month(
    eval_queries_parquet: Path,
    labels_parquet: Path,
    tag_to_idx: dict[str, int],
    start_date: str,
    end_date: str,
    require_useful: bool = True,
) -> list[MonthlyEvalQueries]:
    """Load non-duplicate, within-dump-horizon evaluation queries grouped by month `YYYY-MM`.

    When `require_useful=True`, keeps queries with >= 1 useful (horizon relevance >= 1) answer.
    When `False`, keeps queries with >= 1 eligible responded answer.
    """
    con = duckdb.connect()
    try:
        lbl_rows = con.execute(
            """
            SELECT
                question_id::BIGINT,
                user_id::BIGINT,
                MAX(relevance)::INTEGER AS max_rel,
                MAX(responded)::INTEGER AS max_resp
            FROM read_parquet(?)
            WHERE NOT is_duplicate_closed
              AND within_usable_dump_horizon
            GROUP BY question_id, user_id
            """,
            [str(labels_parquet)],
        ).fetchall()

        q_rows = con.execute(
            """
            SELECT
                question_id::BIGINT,
                asker_id,
                month,
                initial_tags,
                bm25_text
            FROM read_parquet(?)
            WHERE NOT is_duplicate_closed
              AND creation_date >= CAST(? AS TIMESTAMP)
              AND creation_date < CAST(? AS TIMESTAMP) + INTERVAL 1 DAY
            ORDER BY creation_date, question_id
            """,
            [str(eval_queries_parquet), start_date, end_date],
        ).fetchall()
    finally:
        con.close()

    useful_by_q: dict[int, dict[int, int]] = {}
    resp_by_q: dict[int, dict[int, int]] = {}
    for qid, uid, rel, resp in lbl_rows:
        q_i, u_i, r_i = int(qid), int(uid), int(rel)
        if int(resp) > 0:
            resp_by_q.setdefault(q_i, {})[u_i] = 1
        if r_i >= 1:
            useful_by_q.setdefault(q_i, {})[u_i] = r_i

    grouped: dict[str, list[tuple[int, int | None, list[str], dict[int, int], dict[int, int], str]]] = {}
    for qid, asker_id, month, tags, bm25_text in q_rows:
        q_i = int(qid)
        u_gt = useful_by_q.get(q_i, {})
        r_gt = resp_by_q.get(q_i, {})
        if require_useful and not u_gt:
            continue
        if not require_useful and not r_gt:
            continue
        a_id = None if asker_id is None else int(asker_id)
        grouped.setdefault(str(month), []).append(
            (q_i, a_id, [str(t) for t in (tags or [])], u_gt, r_gt, "" if bm25_text is None else str(bm25_text))
        )

    num_tags = len(tag_to_idx)
    monthly_batches: list[MonthlyEvalQueries] = []
    for month in sorted(grouped.keys()):
        items = grouped[month]
        qids = np.asarray([it[0] for it in items], dtype=np.int64)
        askers = [it[1] for it in items]
        u_gts = [it[3] for it in items]
        r_gts = [it[4] for it in items]
        bm25_txts = [it[5] for it in items]

        rows_i: list[int] = []
        cols_j: list[int] = []
        for idx, it in enumerate(items):
            for tag in it[2]:
                t_idx = tag_to_idx.get(tag)
                if t_idx is not None:
                    rows_i.append(idx)
                    cols_j.append(t_idx)
        qt_mat = sparse.csr_matrix(
            (np.ones(len(rows_i), dtype=np.float64), (rows_i, cols_j)),
            shape=(len(items), num_tags),
        )
        monthly_batches.append(
            MonthlyEvalQueries(
                month=month,
                question_ids=qids,
                asker_ids=askers,
                query_tag_matrix=qt_mat,
                useful_ground_truth=u_gts,
                responded_ground_truth=r_gts,
                bm25_texts=bm25_txts,
            )
        )
    return monthly_batches


def build_query_segment_metadata(
    monthly_batches: list[MonthlyEvalQueries],
    store: PrecomputedStore,
    label_mode: str = "useful",
    head_tag_percentile: float = 80.0,
) -> list[dict[str, Any]]:
    """Build strictly point-in-time per-query segment metadata aligned with concatenated `per_query` arrays."""
    metadata: list[dict[str, Any]] = []
    num_users = len(store.user_ids)

    for batch in monthly_batches:
        snap_day = month_start_day(batch.month)
        q_end = int(np.searchsorted(store.question_days, snap_day, side="left"))
        if q_end > 0:
            tag_df = np.asarray(store.qt_matrix[:q_end].sum(axis=0)).ravel().astype(np.float64)
        else:
            tag_df = np.zeros(len(store.tags), dtype=np.float64)

        seen_df = tag_df[tag_df > 0.0]
        head_threshold = float(np.percentile(seen_df, head_tag_percentile)) if seen_df.size > 0 else 0.0

        ans_end = int(np.searchsorted(store.cum_votes.answer_days, snap_day, side="left"))
        if ans_end > 0 and num_users > 0:
            user_hist_counts = np.bincount(
                store.answer_user_idx[:ans_end],
                minlength=num_users,
            ).astype(np.int64)
        else:
            user_hist_counts = np.zeros(num_users, dtype=np.int64)

        gt_list = batch.useful_ground_truth if label_mode == "useful" else batch.responded_ground_truth
        qt_csr = batch.query_tag_matrix.tocsr()

        for i, qid in enumerate(batch.question_ids):
            tag_cols = qt_csr.indices[qt_csr.indptr[i] : qt_csr.indptr[i + 1]]
            if tag_cols.size == 0:
                mean_df = 0.0
                tag_bucket = "unseen_tags"
            else:
                q_dfs = tag_df[tag_cols]
                mean_df = float(q_dfs.mean())
                if float(q_dfs.max()) <= 0.0:
                    tag_bucket = "unseen_tags"
                elif mean_df >= head_threshold:
                    tag_bucket = "head_tags"
                else:
                    tag_bucket = "tail_tags"

            gt = gt_list[i]
            n_labeled = len(gt)
            hist_vals: list[int] = []
            for uid in gt:
                u_idx = store.user_to_idx.get(int(uid))
                hist_vals.append(int(user_hist_counts[u_idx]) if u_idx is not None else 0)
            max_hist = max(hist_vals) if hist_vals else 0
            if max_hist == 0:
                hist_bucket = "cold_start"
            elif max_hist <= 4:
                hist_bucket = "few_history"
            elif max_hist <= 19:
                hist_bucket = "moderate_history"
            else:
                hist_bucket = "many_history"

            cnt_bucket = "single_answerer" if n_labeled <= 1 else "multi_answerer"

            metadata.append(
                {
                    "month": batch.month,
                    "question_id": int(qid),
                    "num_labeled_answerers": int(n_labeled),
                    "answerer_count_bucket": cnt_bucket,
                    "tag_frequency_bucket": tag_bucket,
                    "mean_tag_df": mean_df,
                    "head_tag_df_threshold": head_threshold,
                    "answerer_history_bucket": hist_bucket,
                    "max_answerer_past_answers": int(max_hist),
                }
            )

    return metadata


def evaluate_segments(
    per_query_metrics: dict[str, dict[str, np.ndarray]],
    query_metadata: list[dict[str, Any]],
    segment_fields: tuple[str, ...] = (
        "tag_frequency_bucket",
        "answerer_history_bucket",
        "answerer_count_bucket",
    ),
) -> dict[str, Any]:
    """Break down per-system metrics by tag frequency, user history bucket, and labeled answerer count."""
    n_queries = len(query_metadata)
    if n_queries == 0:
        return {"num_queries": 0, "segments": {field: {} for field in segment_fields}}

    for sys_name, m_dict in per_query_metrics.items():
        for metric_name, arr in m_dict.items():
            if len(arr) != n_queries:
                raise ValueError(
                    f"Length mismatch for {sys_name}.{metric_name}: "
                    f"got {len(arr)}, expected {n_queries}"
                )

    canonical_order: dict[str, tuple[str, ...]] = {
        "tag_frequency_bucket": ("head_tags", "tail_tags", "unseen_tags"),
        "answerer_history_bucket": ("cold_start", "few_history", "moderate_history", "many_history"),
        "answerer_count_bucket": ("single_answerer", "multi_answerer"),
    }

    segments_out: dict[str, dict[str, Any]] = {}
    for field in segment_fields:
        vals = [str(row.get(field, "unknown")) for row in query_metadata]
        present = set(vals)
        ordered_buckets = [b for b in canonical_order.get(field, ()) if b in present]
        for extra in sorted(present - set(ordered_buckets)):
            ordered_buckets.append(extra)

        field_res: dict[str, Any] = {}
        for bucket in ordered_buckets:
            mask = np.asarray([v == bucket for v in vals], dtype=bool)
            count = int(mask.sum())
            if count == 0:
                continue

            sys_summary: dict[str, dict[str, float]] = {}
            for sys_name, m_dict in per_query_metrics.items():
                sys_summary[sys_name] = {
                    metric_name: float(np.asarray(arr, dtype=np.float64)[mask].mean())
                    for metric_name, arr in m_dict.items()
                }

            field_res[bucket] = {
                "num_queries": count,
                "share_of_queries": float(count / n_queries),
                "systems": sys_summary,
            }
        segments_out[field] = field_res

    return {"num_queries": n_queries, "segments": segments_out}
