"""Human-readable recommendation explanations (Section 7 Step 4)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from so_expert_rec.features.quality import compute_snapshot_answer_scores

if TYPE_CHECKING:
    from so_expert_rec.config import ExperimentConfig
    from so_expert_rec.features.snapshot import MonthlySnapshot, PrecomputedStore

CC_BY_SA_LICENSE = "CC BY-SA 4.0"
CC_BY_SA_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
DEFAULT_SITE_BASE_URL = "https://stackoverflow.com"


def build_cc_by_sa_attribution(site_base_url: str = DEFAULT_SITE_BASE_URL) -> dict[str, str]:
    """Return CC BY-SA 4.0 attribution metadata for Stack Exchange content links."""
    site = site_base_url.rstrip("/") or DEFAULT_SITE_BASE_URL
    return {
        "license": CC_BY_SA_LICENSE,
        "license_url": CC_BY_SA_URL,
        "source_site": site,
        "notice": (
            f"Question and answer metadata from {site} is licensed under "
            f"{CC_BY_SA_LICENSE} ({CC_BY_SA_URL}) with attribution links."
        ),
    }


@dataclass
class PastAnswerEvidence:
    answer_id: int
    question_id: int
    question_title: str
    score_at_snapshot: int
    accepted: bool
    similarity: float
    answer_url: str = ""
    question_url: str = ""


@dataclass
class UserExplanation:
    user_id: int
    top_tag_contributions: list[tuple[str, float]]
    evidence_answers: list[PastAnswerEvidence]
    user_url: str = ""
    recent_answer_days_ago: int | None = None
    summary: str = ""


@dataclass(frozen=True, slots=True)
class _AnswerRecord:
    answer_id: int
    question_id: int
    score_at_snapshot: int
    accepted: bool
    q_tau: float
    tag_indices: tuple[int, ...]


class SnapshotExplanationIndex:
    """Point-in-time answer/question lookup strictly bounded by `< snapshot.snapshot_day`."""

    def __init__(
        self,
        snapshot: MonthlySnapshot,
        tags: Sequence[str],
        tag_to_idx: dict[str, int],
        user_to_idx: dict[int, int],
        expertise_variant: str,
        question_titles: dict[int, str],
        by_user_question: dict[tuple[int, int], list[_AnswerRecord]],
        by_user: dict[int, list[_AnswerRecord]],
        site_base_url: str = DEFAULT_SITE_BASE_URL,
    ) -> None:
        self.snapshot = snapshot
        self.tags = list(tags)
        self.tag_to_idx = tag_to_idx
        self.user_to_idx = user_to_idx
        self.expertise_variant = expertise_variant
        self.question_titles = question_titles
        self.by_user_question = by_user_question
        self.by_user = by_user
        self.site_base_url = site_base_url.rstrip("/") or DEFAULT_SITE_BASE_URL

    @classmethod
    def from_store(
        cls,
        store: PrecomputedStore,
        snapshot: MonthlySnapshot,
        config: ExperimentConfig,
        question_titles: dict[int, str] | None = None,
        site_base_url: str = DEFAULT_SITE_BASE_URL,
    ) -> SnapshotExplanationIndex:
        """Build point-in-time answer evidence strictly from answers and votes `< snapshot_day`."""
        ans_idx, score_m, accepted_m = compute_snapshot_answer_scores(
            store.cum_votes,
            snapshot_day=snapshot.snapshot_day,
            vote_horizon_days=config.labels.vote_horizon_days,
            cap_vote_horizon=config.quality.cap_vote_horizon,
        )

        # Restrict titles strictly to questions created `< snapshot_day`
        n_snap_q = int(snapshot.num_questions)
        snap_qids = store.question_ids[:n_snap_q]
        raw_titles = question_titles or {}
        snap_titles = {
            int(qid): str(raw_titles[int(qid)])
            for qid in snap_qids
            if int(qid) in raw_titles and raw_titles[int(qid)] is not None
        }

        qt_csr = store.qt_matrix[:n_snap_q].tocsr() if n_snap_q > 0 else None
        q_tags_cache: dict[int, tuple[int, ...]] = {}
        if qt_csr is not None:
            indptr = qt_csr.indptr
            indices = qt_csr.indices
            for q_pos in range(n_snap_q):
                q_tags_cache[q_pos] = tuple(int(t) for t in indices[indptr[q_pos] : indptr[q_pos + 1]])

        by_user_question: dict[tuple[int, int], list[_AnswerRecord]] = {}
        by_user: dict[int, list[_AnswerRecord]] = {}

        n_snap_a = int(snapshot.num_answers)
        for i in range(len(ans_idx)):
            a_i = int(ans_idx[i])
            if a_i >= n_snap_a:
                continue
            q_pos = int(store.answer_question_idx[a_i])
            if q_pos < 0 or q_pos >= n_snap_q:
                continue
            u_pos = int(store.answer_user_idx[a_i])
            if u_pos < 0 or u_pos >= len(store.user_ids):
                continue

            uid = int(store.user_ids[u_pos])
            qid = int(snap_qids[q_pos])
            aid = int(store.cum_votes.answer_ids[a_i])
            rec = _AnswerRecord(
                answer_id=aid,
                question_id=qid,
                score_at_snapshot=int(score_m[i]),
                accepted=bool(accepted_m[i]),
                q_tau=float(snapshot.q_tau[a_i]),
                tag_indices=q_tags_cache.get(q_pos, ()),
            )
            by_user_question.setdefault((uid, qid), []).append(rec)
            by_user.setdefault(uid, []).append(rec)

        def _rec_sort_key(r: _AnswerRecord) -> tuple[float, int, int, int]:
            return (-r.q_tau, -r.score_at_snapshot, -int(r.accepted), r.answer_id)

        for recs in by_user_question.values():
            recs.sort(key=_rec_sort_key)
        for recs in by_user.values():
            recs.sort(key=_rec_sort_key)

        return cls(
            snapshot=snapshot,
            tags=store.tags,
            tag_to_idx=store.tag_to_idx,
            user_to_idx=store.user_to_idx,
            expertise_variant=config.quality.expertise_variant,
            question_titles=snap_titles,
            by_user_question=by_user_question,
            by_user=by_user,
            site_base_url=site_base_url,
        )


def _format_summary(
    top_tag_contributions: list[tuple[str, float]],
    evidence_answers: list[PastAnswerEvidence],
    recent_answer_days_ago: int | None,
) -> str:
    parts: list[str] = []
    if top_tag_contributions:
        tag_desc = ", ".join(f"{tag} ({val:.2f})" for tag, val in top_tag_contributions)
        parts.append(f"Top tag expertise: {tag_desc}.")
    if evidence_answers:
        best = evidence_answers[0]
        acc_str = ", accepted" if best.accepted else ""
        sim_str = f", sim {best.similarity:.2f}" if best.similarity > 0.0 else ""
        parts.append(
            f"Best past answer #{best.answer_id} on \"{best.question_title}\" "
            f"(score {best.score_at_snapshot}{acc_str}{sim_str})."
        )
    if recent_answer_days_ago is not None:
        if recent_answer_days_ago == 0:
            parts.append("Active right before snapshot cutoff.")
        elif recent_answer_days_ago == 1:
            parts.append("Last answered 1 day before snapshot.")
        else:
            parts.append(f"Last answered {recent_answer_days_ago} days before snapshot.")
    return " ".join(parts) if parts else "Recommended from candidate pool history."


def explain_recommendation(
    user_id: int,
    query_tag_weights: dict[str, float],
    snapshot: object,
    retrieved_questions: list[tuple[int, float]],
    top_tags: int = 3,
    top_answers: int = 3,
    *,
    explanation_index: SnapshotExplanationIndex | None = None,
    expertise_variant: str | None = None,
    site_base_url: str = DEFAULT_SITE_BASE_URL,
    include_fallback_answers: bool = True,
) -> UserExplanation:
    """Explain why a user was recommended via top pi_t * E(u, t) tags and best past answers."""
    if isinstance(snapshot, SnapshotExplanationIndex):
        idx = snapshot
        snap = idx.snapshot
    else:
        idx = explanation_index
        snap = snapshot  # type: ignore[assignment]

    uid = int(user_id)
    site = (idx.site_base_url if idx is not None else site_base_url).rstrip("/") or DEFAULT_SITE_BASE_URL
    variant = expertise_variant or (idx.expertise_variant if idx is not None else "E_prod")

    u_idx = idx.user_to_idx.get(uid) if idx is not None else None
    top_tag_contribs: list[tuple[str, float]] = []
    if u_idx is not None and idx is not None and top_tags > 0 and query_tag_weights:
        e_mat = snap.expertise.e_sum if variant == "E_sum" else snap.expertise.e_prod
        contribs: list[tuple[str, float]] = []
        for tag, pi_t in query_tag_weights.items():
            w = float(pi_t)
            if w <= 0.0:
                continue
            t_idx = idx.tag_to_idx.get(tag)
            if t_idx is None:
                continue
            val = w * float(e_mat[t_idx, u_idx])
            if val > 0.0:
                contribs.append((tag, val))
        contribs.sort(key=lambda item: (-item[1], item[0]))
        top_tag_contribs = contribs[: int(top_tags)]

    # Best past answers on retrieved questions (deduplicated by question_id)
    evidence: list[PastAnswerEvidence] = []
    seen_qids: set[int] = set()
    max_ans = max(0, int(top_answers))
    if idx is not None and max_ans > 0:
        best_sim_by_qid: dict[int, float] = {}
        for qid, sim in retrieved_questions:
            q_int = int(qid)
            sim_f = float(sim)
            if q_int not in best_sim_by_qid or sim_f > best_sim_by_qid[q_int]:
                best_sim_by_qid[q_int] = sim_f

        matched_candidates: list[tuple[float, _AnswerRecord]] = []
        for qid, sim in best_sim_by_qid.items():
            recs = idx.by_user_question.get((uid, qid))
            if recs:
                matched_candidates.append((sim, recs[0]))

        matched_candidates.sort(
            key=lambda pair: (
                -pair[0],
                -pair[1].q_tau,
                -pair[1].score_at_snapshot,
                -int(pair[1].accepted),
                pair[1].answer_id,
            )
        )
        for sim, rec in matched_candidates[:max_ans]:
            seen_qids.add(rec.question_id)
            title = idx.question_titles.get(rec.question_id, f"Question #{rec.question_id}")
            evidence.append(
                PastAnswerEvidence(
                    answer_id=rec.answer_id,
                    question_id=rec.question_id,
                    question_title=title,
                    score_at_snapshot=rec.score_at_snapshot,
                    accepted=rec.accepted,
                    similarity=sim,
                    answer_url=f"{site}/a/{rec.answer_id}",
                    question_url=f"{site}/q/{rec.question_id}",
                )
            )

        if include_fallback_answers and len(evidence) < max_ans:
            query_tag_idx = {
                idx.tag_to_idx[t]
                for t, w in query_tag_weights.items()
                if float(w) > 0.0 and t in idx.tag_to_idx
            }
            fallback_pool = [
                rec for rec in idx.by_user.get(uid, ()) if rec.question_id not in seen_qids
            ]
            fallback_pool.sort(
                key=lambda rec: (
                    -sum(1 for t_i in rec.tag_indices if t_i in query_tag_idx),
                    -rec.q_tau,
                    -rec.score_at_snapshot,
                    -int(rec.accepted),
                    rec.answer_id,
                )
            )
            for rec in fallback_pool[: max_ans - len(evidence)]:
                seen_qids.add(rec.question_id)
                title = idx.question_titles.get(rec.question_id, f"Question #{rec.question_id}")
                evidence.append(
                    PastAnswerEvidence(
                        answer_id=rec.answer_id,
                        question_id=rec.question_id,
                        question_title=title,
                        score_at_snapshot=rec.score_at_snapshot,
                        accepted=rec.accepted,
                        similarity=0.0,
                        answer_url=f"{site}/a/{rec.answer_id}",
                        question_url=f"{site}/q/{rec.question_id}",
                    )
                )

    recent_days: int | None = None
    if u_idx is not None and hasattr(snap, "user_last_answer_day"):
        last_day = int(np.asarray(snap.user_last_answer_day)[u_idx])
        if last_day >= 0:
            recent_days = int(snap.snapshot_day) - last_day

    summary = _format_summary(top_tag_contribs, evidence, recent_days)
    return UserExplanation(
        user_id=uid,
        top_tag_contributions=top_tag_contribs,
        evidence_answers=evidence,
        user_url=f"{site}/users/{uid}",
        recent_answer_days_ago=recent_days,
        summary=summary,
    )
