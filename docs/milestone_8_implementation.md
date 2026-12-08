# Milestone 8 Implementation Log

This document summarizes **Milestone 8** (online expert recommendation demo with FastAPI, minimal built-in UI, Section 7 Step 4 explanations, and CC BY-SA 4.0 attribution) built from [`stack_overflow_quality_aware_expert_recommendation_v3.md`](stack_overflow_quality_aware_expert_recommendation_v3.md).

---

## 1. What Was Implemented

### 1.1 Recommendation Explanations (`src/so_expert_rec/models/explain.py`)
- **`SnapshotExplanationIndex`**: builds a strictly `< snapshot_day` lookup of past answers, horizon-capped snapshot scores, acceptance flags (via `compute_snapshot_answer_scores`), and initial question titles (never reading post-snapshot votes or `Posts.Score`).
- **`explain_recommendation(...)`**: computes top `pi_t * E(u, t)` tag contributions, assembles up to `top_answers` past answers on the most similar retrieved questions (falling back to tag-matched snapshot history when fewer retrieved matches exist), attaches clickable Stack Overflow / Stack Exchange links (`/q/{id}`, `/a/{id}`, `/users/{id}`), recency (`recent_answer_days_ago`), and a concise `summary` string.
- **`build_cc_by_sa_attribution(...)`**: returns `CC BY-SA 4.0` license metadata, URL (`https://creativecommons.org/licenses/by-sa/4.0/`), and source-site notice.

### 1.2 Online Recommender (`src/so_expert_rec/demo/service.py`)
- **`OnlineRecommender`**: pure-Python/NumPy/SciPy serving engine (no FastAPI dependency) backed by a monthly snapshot (`S_M`), weighted transition graph, shared candidate pool, and cached per-tag PPR vectors (`build_per_tag_user_ppr_cache`, saved under `snapshots_dir/<month>/<graph_cache_key>/per_tag_ppr_d<damping>.npy`).
- Uses `compose_online_ppr(...)` for exact tag-only (**B4w** / **B5**) and mixed tag + question-seed (**B6**) PPR scoring, plus point-in-time BM25 / dense / hybrid retrieval, `TextSim`, deterministic tie-breaking, asker exclusion (guaranteeing the asker never appears in returned `recommendations`), per-stage latency measurements, and Step-4 explanations.
- Supports `list_tags(prefix, limit)` (ordered by snapshot document frequency) and `health()`.

### 1.3 FastAPI App, Minimal UI & Launcher (`src/so_expert_rec/demo/api.py`, `ui.html`, `scripts/09_run_demo.py`)
- **`create_app(...)`** lazily imports `fastapi` / `pydantic` (raising a clear `ImportError` mentioning `--extra demo` when missing) and serves:
  - `GET /`: self-contained HTML + CSS + vanilla JS UI ([`ui.html`](../src/so_expert_rec/demo/ui.html)) with tag autocomplete, system selector (`B6`, `B5`, `B4w`, `B3`), component score pills, evidence answer cards with links, retrieved questions panel, and a persistent CC BY-SA 4.0 attribution footer.
  - `GET /health`: active snapshot metadata, pool size, retrieval variant, and CC BY-SA attribution.
  - `GET /api/tags?q=&limit=`: tag autocomplete suggestions from snapshot vocabulary.
  - `POST /api/recommend`: validates JSON payload (`title`, `body`, `tags`, `top_k`, `system`, `asker_user_id`, `top_evidence_answers`) and returns ranked experts, explanations, retrieved questions, latencies, and attribution.
- **`scripts/09_run_demo.py`**: CLI entrypoint with `--config`, `--month`, `--b5-config`, `--site-url`, `--host`, and `--port`.

---

## 2. How to Run Milestone 8

```bash
uv sync --extra dev --extra demo
# Optional: add `--extra dense` if serving a dense or hybrid retrieval variant
CFG=reports/sample_ds/tables/tuned_milestone4_config.yaml

uv run python scripts/09_run_demo.py --config $CFG --month 2021-12
```

Then open `http://127.0.0.1:8000` in a browser (or query `POST /api/recommend`).

---

## 3. Verification

Added [`tests/test_demo_and_explain.py`](../tests/test_demo_and_explain.py):
- `test_explain_recommendation_tags_answers_and_links`: top tag contributions, retrieved-question evidence ordering, fallback history, snapshot scores/accepts, and `/q/`, `/a/`, `/users/` URLs.
- `test_explain_has_no_point_in_time_leakage`: answers, votes, and acceptances dated `>= YYYY-MM-01` do not change snapshot explanations; temporarily breaking `<` to `<=` in `compute_snapshot_answer_scores` causes this test to fail.
- `test_online_recommender_matches_batched_ppr_exact`: verifies online PPR parity against batched `score_b4_ppr` and `score_b6_ppr_with_text` (`< 1e-10` at tight tolerance, `< 1e-7` at default `ppr_tol=1e-7`), asker exclusion, unseen tags, and CC BY-SA attribution.
- `test_missing_fastapi_gives_clear_error`: verifies `create_app()` raises `ImportError` mentioning `--extra demo` when `fastapi` is absent.
- `test_fastapi_endpoints_and_cc_by_sa_attribution`: exercises `GET /`, `GET /health`, `GET /api/tags`, `POST /api/recommend`, and 400/422 validation via FastAPI `TestClient`.

---

## 4. Handoff

**Done:** Implemented Step-4 recommendation explanations (`src/so_expert_rec/models/explain.py`), pure-Python online recommender (`src/so_expert_rec/demo/service.py`), FastAPI endpoints + self-contained UI (`src/so_expert_rec/demo/api.py`, `src/so_expert_rec/demo/ui.html`), CLI launcher (`scripts/09_run_demo.py`), tests (`tests/test_demo_and_explain.py`), and docs. Added `httpx>=0.27.0` to `[project.optional-dependencies].dev` in `pyproject.toml` for FastAPI `TestClient`.
**Verified:** Full `uv run pytest -q`, `uv run ruff check` on changed/new files, deliberate `<` -> `<=` leakage test check (failed and reverted), and `uv run python scripts/09_run_demo.py --help`.
**Not verified:** Live `uvicorn` launch against the real `so_bq` dataset (`data/` is not present in the isolated worktree).
**Next:** Commit and push `feat/m8-demo-and-explanations`, then launch `uv run python scripts/09_run_demo.py --config reports/so_bq/tables/tuned_milestone4_config.yaml --month 2021-12` in the main workspace once M4/M6 snapshots are ready.
