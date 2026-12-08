"""Pure-Python online recommendation engine for Milestone 8 (Sections 5.2, 7, 11)."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
from scipy import sparse

from so_expert_rec.config import ExperimentConfig, cache_key_for_stage
from so_expert_rec.data.cleaning import parse_so_tags, strip_html_for_bm25, strip_html_for_dense
from so_expert_rec.features.expertise import build_query_tag_weights
from so_expert_rec.features.snapshot import (
    MonthlySnapshot,
    PrecomputedStore,
    build_or_load_bm25_snapshot,
    build_or_load_graph_snapshot,
    build_or_load_snapshot,
    build_snapshot_question_user_qtau,
    load_configured_dense_embeddings,
)
from so_expert_rec.graph.builder import HeterogeneousGraph
from so_expert_rec.graph.ppr import build_per_tag_user_ppr_cache, compose_online_ppr
from so_expert_rec.models.baselines import (
    score_b4_ppr,
    score_b5_fusion,
    score_b6_fusion,
    score_b6_ppr_with_text,
    score_b6_text_sim,
)
from so_expert_rec.models.candidates import build_shared_candidate_pool
from so_expert_rec.models.explain import (
    DEFAULT_SITE_BASE_URL,
    SnapshotExplanationIndex,
    build_cc_by_sa_attribution,
    explain_recommendation,
)
from so_expert_rec.models.fusion import make_tie_break_keys, rank_candidates_with_tie_break
from so_expert_rec.retrieval.bm25 import BM25SnapshotIndex, retrieve_bm25_batch
from so_expert_rec.retrieval.dense import (
    DenseEmbeddings,
    parse_retrieval_variant,
    retrieve_dense_prefix_batch,
)
from so_expert_rec.retrieval.hybrid import fuse_retrieval_rrf

SUPPORTED_SYSTEMS = ("B3", "B4w", "B5", "B6")


def _resolve_b5_fusion(
    config: ExperimentConfig,
    b5_fusion: tuple[str, dict[str, float]] | None,
) -> tuple[str, dict[str, float]]:
    if b5_fusion is not None:
        return b5_fusion
    embedded = config.raw.get("b5_fusion_reference") if isinstance(config.raw, dict) else None
    if isinstance(embedded, dict) and "method" in embedded:
        w_raw = embedded.get("weights") or {"expertise": 0.5, "ppr": 0.5}
        return str(embedded["method"]), {str(k): float(v) for k, v in w_raw.items()}
    w = config.fusion.weights
    w_exp = float(w.get("expertise", 0.5))
    w_ppr = float(w.get("ppr", 0.5))
    denom = w_exp + w_ppr
    if denom > 0.0:
        return config.fusion.method, {"expertise": w_exp / denom, "ppr": w_ppr / denom}
    return config.fusion.method, {"expertise": 0.5, "ppr": 0.5}


def _load_snapshot_question_titles(
    processed_dir: Path,
    snapshot_question_ids: np.ndarray,
) -> dict[int, str]:
    eq_path = Path(processed_dir) / "eval_queries.parquet"
    if not eq_path.is_file() or len(snapshot_question_ids) == 0:
        return {}
    allowed = {int(q) for q in snapshot_question_ids}
    con = duckdb.connect()
    try:
        rows = con.execute(
            "SELECT question_id::BIGINT, initial_title FROM read_parquet(?)",
            [str(eq_path)],
        ).fetchall()
    finally:
        con.close()
    return {
        int(qid): ("" if title is None else str(title))
        for qid, title in rows
        if int(qid) in allowed
    }


def _normalize_input_tags(tags: Sequence[str] | str | None) -> list[str]:
    if tags is None:
        return []
    if isinstance(tags, str):
        raw = tags.strip()
        if not raw:
            return []
        if "<" in raw or "|" in raw:
            return parse_so_tags(raw)
        return parse_so_tags(raw.replace(",", " "))
    joined = " ".join(f"<{t.strip()}>" for t in tags if str(t).strip())
    return parse_so_tags(joined)


@dataclass
class OnlineRecommender:
    """Point-in-time online expert recommender backed by cached per-tag PPR vectors."""

    config: ExperimentConfig
    month: str
    store: PrecomputedStore
    snapshot: MonthlySnapshot
    graph: HeterogeneousGraph
    pool_indices: np.ndarray
    pool_user_ids: np.ndarray
    pool_uid_to_pos: dict[int, int]
    exp_mat_sub: sparse.csr_matrix
    qu_qtau: sparse.csr_matrix
    per_tag_user_ppr: np.ndarray | None
    bm25_index: BM25SnapshotIndex | None
    dense: DenseEmbeddings | None
    explanation_index: SnapshotExplanationIndex
    b5_fusion: tuple[str, dict[str, float]]
    tag_df: np.ndarray
    site_base_url: str = DEFAULT_SITE_BASE_URL

    @classmethod
    def from_config(
        cls,
        config: ExperimentConfig,
        month: str,
        *,
        b5_fusion: tuple[str, dict[str, float]] | None = None,
        site_base_url: str = DEFAULT_SITE_BASE_URL,
        use_cache: bool = True,
        store: PrecomputedStore | None = None,
    ) -> OnlineRecommender:
        """Load a monthly snapshot, graph, retrieval indexes, and per-tag PPR cache."""
        processed_dir = config.paths.processed_dir
        snapshots_dir = config.paths.snapshots_dir
        if store is None:
            store = PrecomputedStore.load(processed_dir)

        snap = build_or_load_snapshot(
            month=month,
            config=config,
            processed_dir=processed_dir,
            snapshots_dir=snapshots_dir,
            store=store,
            use_cache=use_cache,
        )
        graph = build_or_load_graph_snapshot(
            month=month,
            config=config,
            processed_dir=processed_dir,
            snapshots_dir=snapshots_dir,
            store=store,
            snapshot=snap,
            unweighted=False,
            use_cache=use_cache,
        )
        pool_indices = build_shared_candidate_pool(
            user_last_answer_day=snap.user_last_answer_day,
            snapshot_day=snap.snapshot_day,
            activity_window_days=config.candidates.activity_window_days,
        )
        pool_user_ids = store.user_ids[pool_indices]
        pool_uid_to_pos = {int(uid): pos for pos, uid in enumerate(pool_user_ids)}

        exp_mat = (
            snap.expertise.e_sum
            if config.quality.expertise_variant == "E_sum"
            else snap.expertise.e_prod
        )
        exp_mat_sub = (
            exp_mat.tocsc()[:, pool_indices].tocsr()
            if len(pool_indices) > 0
            else sparse.csr_matrix((snap.num_tags, 0), dtype=np.float64)
        )
        qu_qtau, _, _, _ = build_snapshot_question_user_qtau(store, snap, unweighted=False)

        per_tag_ppr: np.ndarray | None = None
        if graph.p_user_to_user is None and not config.graph.one_hop_only:
            graph_key = cache_key_for_stage("graph", config)
            cache_path = Path(snapshots_dir) / month / graph_key / f"per_tag_ppr_d{config.graph.damping}.npy"
            if use_cache and cache_path.is_file():
                per_tag_ppr = np.load(cache_path)
            else:
                per_tag_ppr = build_per_tag_user_ppr_cache(
                    p_transpose=graph.p_transpose,
                    tag_slice=graph.tag_slice,
                    user_slice=graph.user_slice,
                    damping=config.graph.damping,
                    tol=config.graph.ppr_tol,
                    max_iter=config.graph.ppr_max_iter,
                )
                if use_cache:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(cache_path, per_tag_ppr)

        uses_bm25, dense_key = parse_retrieval_variant(
            config.retrieval.variant, config.retrieval.dense_model
        )
        bm25_index = (
            build_or_load_bm25_snapshot(
                month=month,
                processed_dir=processed_dir,
                snapshots_dir=snapshots_dir,
                store=store,
                snapshot=snap,
                use_cache=use_cache,
            )
            if uses_bm25
            else None
        )
        dense = (
            load_configured_dense_embeddings(config, processed_dir, store)
            if dense_key is not None
            else None
        )

        snap_titles = _load_snapshot_question_titles(
            processed_dir, store.question_ids[: snap.num_questions]
        )
        explanation_index = SnapshotExplanationIndex.from_store(
            store=store,
            snapshot=snap,
            config=config,
            question_titles=snap_titles,
            site_base_url=site_base_url,
        )
        if snap.num_questions > 0:
            tag_df = np.asarray(store.qt_matrix[: snap.num_questions].sum(axis=0)).ravel().astype(np.int64)
        else:
            tag_df = np.zeros(len(store.tags), dtype=np.int64)

        return cls(
            config=config,
            month=month,
            store=store,
            snapshot=snap,
            graph=graph,
            pool_indices=pool_indices,
            pool_user_ids=pool_user_ids,
            pool_uid_to_pos=pool_uid_to_pos,
            exp_mat_sub=exp_mat_sub,
            qu_qtau=qu_qtau,
            per_tag_user_ppr=per_tag_ppr,
            bm25_index=bm25_index,
            dense=dense,
            explanation_index=explanation_index,
            b5_fusion=_resolve_b5_fusion(config, b5_fusion),
            tag_df=tag_df,
            site_base_url=site_base_url.rstrip("/") or DEFAULT_SITE_BASE_URL,
        )

    def _retrieve_for_query(
        self,
        bm25_text: str,
        dense_text: str,
        *,
        allow_bm25_only_fallback: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        top_k = int(self.config.retrieval.top_k)
        lists: list[tuple[np.ndarray, np.ndarray]] = []
        if self.bm25_index is not None:
            lists.append(retrieve_bm25_batch(self.bm25_index, [bm25_text], top_k=top_k))
        if self.dense is not None and not allow_bm25_only_fallback:
            q_vec = self.dense.encode_queries([dense_text])
            lists.append(
                retrieve_dense_prefix_batch(
                    q_vec,
                    self.dense.corpus,
                    prefix_end=self.snapshot.num_questions,
                    top_k=top_k,
                )
            )
        if not lists:
            return np.empty((1, 0), dtype=np.int64), np.empty((1, 0), dtype=np.float64)
        if len(lists) == 2:
            return fuse_retrieval_rrf(
                lists[0][0], lists[1][0], top_k=top_k, rrf_k=self.config.retrieval.rrf_k
            )
        return lists[0]

    def _score_ppr_online(
        self,
        pi_mat: sparse.csr_matrix,
        tag_weights_idx: dict[int, float],
        r_idx: np.ndarray | None = None,
        r_scores: np.ndarray | None = None,
        gamma: float = 0.0,
    ) -> np.ndarray:
        if len(self.pool_indices) == 0:
            return np.empty((1, 0), dtype=np.float64)

        if self.per_tag_user_ppr is None:
            if r_idx is not None and r_scores is not None and gamma > 0.0:
                return score_b6_ppr_with_text(
                    pi_matrix=pi_mat,
                    retrieved_q_indices=r_idx,
                    retrieved_q_scores=r_scores,
                    graph=self.graph,
                    pool_indices=self.pool_indices,
                    gamma=gamma,
                    damping=self.config.graph.damping,
                    tol=self.config.graph.ppr_tol,
                    max_iter=self.config.graph.ppr_max_iter,
                )
            return score_b4_ppr(
                pi_matrix=pi_mat,
                graph=self.graph,
                pool_indices=self.pool_indices,
                damping=self.config.graph.damping,
                tol=self.config.graph.ppr_tol,
                max_iter=self.config.graph.ppr_max_iter,
            )

        q_weights: dict[int, float] | None = None
        eff_tag_weights = dict(tag_weights_idx)
        if r_idx is not None and r_scores is not None and gamma > 0.0:
            row_idx = np.asarray(r_idx[0], dtype=np.int64)
            row_sc = np.maximum(0.0, np.asarray(r_scores[0], dtype=np.float64))
            valid = (row_idx >= 0) & (row_idx < self.graph.num_questions) & (row_sc > 0.0)
            q_sum = float(row_sc[valid].sum()) if np.any(valid) else 0.0
            if q_sum > 0.0:
                has_t = any(v > 0.0 for v in tag_weights_idx.values())
                tag_scale = 1.0 - float(gamma)
                q_scale = float(gamma) if has_t else 1.0
                eff_tag_weights = {t_i: tag_scale * w for t_i, w in tag_weights_idx.items()}
                q_weights = {}
                for q_i, sc in zip(row_idx[valid], row_sc[valid]):
                    qi = int(q_i)
                    q_weights[qi] = q_weights.get(qi, 0.0) + q_scale * (float(sc) / q_sum)

        full_scores = compose_online_ppr(
            tag_weights=eff_tag_weights,
            question_weights=q_weights,
            per_tag_user_ppr=self.per_tag_user_ppr,
            p_question_to_user=self.graph.p_question_to_user,
            p_user_to_tag=self.graph.p_user_to_tag,
            damping=self.config.graph.damping,
        )
        return np.ascontiguousarray(full_scores[self.pool_indices][None, :], dtype=np.float64)

    def recommend(
        self,
        title: str,
        body: str = "",
        tags: Sequence[str] | str = (),
        *,
        top_k: int = 10,
        system: str = "B6",
        asker_user_id: int | None = None,
        top_evidence_answers: int = 3,
    ) -> dict[str, Any]:
        """Rank candidate experts for a new question and attach Step-4 explanations."""
        t_total_start = time.perf_counter()
        if system not in SUPPORTED_SYSTEMS:
            raise ValueError(f"Unsupported system {system!r}; expected one of {SUPPORTED_SYSTEMS}.")
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}.")

        parsed_tags = _normalize_input_tags(tags)
        if not str(title).strip() and not str(body).strip() and not parsed_tags:
            raise ValueError("Provide a question title, body, or at least one tag.")

        bm25_text = strip_html_for_bm25(title, body)
        dense_text = strip_html_for_dense(title, body)

        matched_tags: list[str] = []
        unseen_tags: list[str] = []
        cols: list[int] = []
        for tag in parsed_tags:
            t_idx = self.store.tag_to_idx.get(tag)
            if t_idx is not None and self.snapshot.expertise.tag_idf[t_idx] > 0.0:
                matched_tags.append(tag)
                cols.append(t_idx)
            else:
                unseen_tags.append(tag)

        n_tags = len(self.store.tags)
        if cols:
            q_tag_mat = sparse.csr_matrix(
                (np.ones(len(cols), dtype=np.float64), ([0] * len(cols), cols)),
                shape=(1, n_tags),
            )
        else:
            q_tag_mat = sparse.csr_matrix((1, n_tags), dtype=np.float64)

        pi_mat = build_query_tag_weights(
            q_tag_mat,
            self.snapshot.expertise.tag_idf,
            uniform=self.config.graph.uniform_tag_weights,
        )
        tag_weights_idx = {int(c): float(v) for c, v in zip(pi_mat.indices, pi_mat.data)}
        query_tag_weights = {self.store.tags[t_i]: w for t_i, w in tag_weights_idx.items()}

        # 1. Retrieval (full variant for B6; optional BM25 context for B3/B4w/B5 explanations)
        t_ret = time.perf_counter()
        if system == "B6":
            r_idx, r_scores = self._retrieve_for_query(bm25_text, dense_text)
        elif self.bm25_index is not None:
            r_idx, r_scores = self._retrieve_for_query(
                bm25_text, dense_text, allow_bm25_only_fallback=True
            )
        else:
            r_idx = np.empty((1, 0), dtype=np.int64)
            r_scores = np.empty((1, 0), dtype=np.float64)
        retrieval_ms = (time.perf_counter() - t_ret) * 1000.0

        retrieved_pairs: list[tuple[int, float]] = []
        retrieved_items: list[dict[str, Any]] = []
        if r_idx.size > 0:
            for q_pos, sim in zip(r_idx[0], r_scores[0]):
                qp = int(q_pos)
                sf = float(sim)
                if qp >= 0 and qp < self.snapshot.num_questions and sf > 0.0:
                    qid = int(self.store.question_ids[qp])
                    retrieved_pairs.append((qid, sf))
                    retrieved_items.append(
                        {
                            "question_id": qid,
                            "title": self.explanation_index.question_titles.get(
                                qid, f"Question #{qid}"
                            ),
                            "similarity": sf,
                            "question_url": f"{self.site_base_url}/q/{qid}",
                        }
                    )

        # 2. Component scores
        b3_scores: np.ndarray | None = None
        ppr_scores: np.ndarray | None = None
        text_sim_scores: np.ndarray | None = None

        if system in ("B3", "B5", "B6"):
            b3_scores = (
                np.asarray((pi_mat @ self.exp_mat_sub).toarray(), dtype=np.float64)
                if len(self.pool_indices) > 0
                else np.empty((1, 0), dtype=np.float64)
            )

        t_ppr = time.perf_counter()
        if system in ("B4w", "B5"):
            ppr_scores = self._score_ppr_online(pi_mat, tag_weights_idx)
        elif system == "B6":
            ppr_scores = self._score_ppr_online(
                pi_mat,
                tag_weights_idx,
                r_idx=r_idx,
                r_scores=r_scores,
                gamma=float(self.config.retrieval.seed_gamma),
            )
        ppr_ms = (time.perf_counter() - t_ppr) * 1000.0

        # 3. Fusion & ranking
        t_fuse = time.perf_counter()
        tie_keys = make_tie_break_keys(
            np.array([0], dtype=np.int64),
            num_pool_users=len(self.pool_indices),
            seed=self.config.fusion.tie_break_seed,
        )
        if system == "B3":
            assert b3_scores is not None
            final_scores = b3_scores
        elif system == "B4w":
            assert ppr_scores is not None
            final_scores = ppr_scores
        elif system == "B5":
            assert b3_scores is not None and ppr_scores is not None
            final_scores = score_b5_fusion(
                b3_scores=b3_scores,
                b4w_scores=ppr_scores,
                method=self.b5_fusion[0],
                weights=self.b5_fusion[1],
                rrf_k=self.config.retrieval.rrf_k,
                tie_break_keys=tie_keys,
            )
        else:
            assert b3_scores is not None and ppr_scores is not None
            text_sim_scores = score_b6_text_sim(r_idx, r_scores, self.qu_qtau, self.pool_indices)
            final_scores = score_b6_fusion(
                b3_scores=b3_scores,
                ppr_text_scores=ppr_scores,
                text_sim_scores=text_sim_scores,
                method=self.config.fusion.method,
                weights=self.config.fusion.weights,
                rrf_k=self.config.retrieval.rrf_k,
                tie_break_keys=tie_keys,
            )

        asker_p = self.pool_uid_to_pos.get(int(asker_user_id), -1) if asker_user_id is not None else -1
        asker_pos = np.asarray([asker_p], dtype=np.int64)
        max_eligible = len(self.pool_indices) - (1 if asker_p >= 0 else 0)
        k_actual = min(int(top_k), max(0, max_eligible))
        ranked_pos = rank_candidates_with_tie_break(
            final_scores, asker_pos, tie_keys, top_k=k_actual
        )[0]
        ranked_pos = ranked_pos[ranked_pos != asker_p]
        fusion_ms = (time.perf_counter() - t_fuse) * 1000.0

        # 4. Explanations
        t_exp = time.perf_counter()
        recommendations: list[dict[str, Any]] = []
        for rank_idx, pool_pos in enumerate(ranked_pos, start=1):
            p_i = int(pool_pos)
            uid = int(self.pool_user_ids[p_i])
            exp = explain_recommendation(
                user_id=uid,
                query_tag_weights=query_tag_weights,
                snapshot=self.explanation_index,
                retrieved_questions=retrieved_pairs,
                top_tags=3,
                top_answers=int(top_evidence_answers),
                site_base_url=self.site_base_url,
            )
            comp_scores: dict[str, float] = {}
            if b3_scores is not None:
                comp_scores["expertise"] = float(b3_scores[0, p_i])
            if ppr_scores is not None:
                comp_scores["ppr"] = float(ppr_scores[0, p_i])
            if text_sim_scores is not None:
                comp_scores["text_sim"] = float(text_sim_scores[0, p_i])

            recommendations.append(
                {
                    "rank": rank_idx,
                    "user_id": uid,
                    "user_url": exp.user_url,
                    "score": float(final_scores[0, p_i]),
                    "component_scores": comp_scores,
                    "recent_answer_days_ago": exp.recent_answer_days_ago,
                    "summary": exp.summary,
                    "top_tag_contributions": [
                        {"tag": t, "contribution": float(val)}
                        for t, val in exp.top_tag_contributions
                    ],
                    "evidence_answers": [
                        {
                            "answer_id": ans.answer_id,
                            "question_id": ans.question_id,
                            "question_title": ans.question_title,
                            "score_at_snapshot": ans.score_at_snapshot,
                            "accepted": ans.accepted,
                            "similarity": ans.similarity,
                            "answer_url": ans.answer_url,
                            "question_url": ans.question_url,
                        }
                        for ans in exp.evidence_answers
                    ],
                }
            )
        explain_ms = (time.perf_counter() - t_exp) * 1000.0
        total_ms = (time.perf_counter() - t_total_start) * 1000.0

        return {
            "snapshot_month": self.month,
            "system": system,
            "retrieval_variant": self.config.retrieval.variant,
            "query": {
                "title": title,
                "parsed_tags": parsed_tags,
                "matched_tags": matched_tags,
                "unseen_tags": unseen_tags,
                "tag_weights": query_tag_weights,
            },
            "retrieved_questions": retrieved_items[:10],
            "recommendations": recommendations,
            "latency_ms": {
                "retrieval_ms": retrieval_ms,
                "ppr_ms": ppr_ms,
                "fusion_ms": fusion_ms,
                "explain_ms": explain_ms,
                "total_ms": total_ms,
            },
            "attribution": build_cc_by_sa_attribution(self.site_base_url),
        }

    def list_tags(self, prefix: str = "", limit: int = 25) -> list[dict[str, Any]]:
        """Return matching snapshot tags ordered by snapshot document frequency."""
        q = prefix.strip().lower()
        max_n = max(1, min(int(limit), 200))
        candidates = [
            (t_idx, self.store.tags[t_idx], int(self.tag_df[t_idx]))
            for t_idx in range(len(self.store.tags))
            if self.tag_df[t_idx] > 0 and (not q or q in self.store.tags[t_idx])
        ]
        candidates.sort(
            key=lambda item: (0 if item[1].startswith(q) else 1, -item[2], item[1])
        )
        return [
            {
                "tag": name,
                "question_count": df,
                "idf": float(self.snapshot.expertise.tag_idf[t_idx]),
            }
            for t_idx, name, df in candidates[:max_n]
        ]

    def health(self) -> dict[str, Any]:
        """Return active snapshot metadata and CC BY-SA attribution notice."""
        return {
            "status": "ok",
            "snapshot_month": self.month,
            "snapshot_day": int(self.snapshot.snapshot_day),
            "pool_size": len(self.pool_indices),
            "num_tags": int(self.snapshot.num_tags),
            "num_questions": int(self.snapshot.num_questions),
            "num_answers": int(self.snapshot.num_answers),
            "retrieval_variant": self.config.retrieval.variant,
            "available_systems": list(SUPPORTED_SYSTEMS),
            "attribution": build_cc_by_sa_attribution(self.site_base_url),
        }
