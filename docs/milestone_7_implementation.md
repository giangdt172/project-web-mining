# Milestone 7 Implementation & Validation Log

This document summarizes **Milestone 7** (**B7**: LightGBM LambdaRank over all components plus availability features) built from Section 7 of [`stack_overflow_quality_aware_expert_recommendation_v3.md`](stack_overflow_quality_aware_expert_recommendation_v3.md).

**Decision: B7 is adopted on `sample_ds`.** On validation months 5–6 it beats the tuned linear fusion (B6) by **+0.0395 NDCG@10**, 95% CI `[+0.0153, +0.0635]`, `p = 0.0006`. The decision holds for B6 with BM25; see [Limitations](#4-limitations) for what must be repeated after Milestone 6.

---

## 1. What Was Implemented

### 1.1 Availability Features (`src/so_expert_rec/features/availability.py`)
Both use only answers in `S_M` (dated before 00:00 UTC on the first day of month `M`). Each function applies that cut-off itself.
- **`compute_hour_of_week_share(...)`**: share of a user's past answers within ±2 h of `t₀`'s hour-of-week. Distances use full UTC timestamps and wrap around the 168 h week. The share is smoothed towards `p₀`, the share of *all* `S_M` answers in the same window:
  $$\mathrm{share}(u) = \frac{\mathrm{hits}(u) + 10\,p_0}{\mathrm{answers}(u) + 10}$$
  so the prior is worth 10 answers (fixed, not tuned), and a user without history gets exactly `p₀`.
- **`compute_days_since_last_answer(...)`**: days from the user's last answer to the first day of `M` (missing if none).

### 1.2 LambdaRank (`src/so_expert_rec/models/ltr.py`)
- Train, predict, feature importance, save and load, plus `B7Artifact` / `load_b7_artifact(...)` to bundle the saved model with `base`, `iterations`, `fallback_seed_gamma`, and `b2_tau_days` from `milestone7_ltr.json`. LightGBM is imported lazily.
- Label gains are `0 / 1 / 3` for relevance `0 / 1 / 2`, matching the `2^rel − 1` gains of the project's NDCG. Training is seeded and deterministic, with 4 threads (`free_raw_data=True` by default to keep memory bounded).

### 1.3 Features, Chunked Memmap & Experiment (`src/so_expert_rec/evaluation/ltr_eval.py`, `scripts/08_train_ltr.py`)
- **Features** for every (query, pool user) pair: B0, B1, B2, B3, B4w, question-seeded PPR, TextSim and both availability features (`assemble_b7_feature_matrix_chunk` is shared with `evaluate_systems_on_batches`). Components and the hour-of-week share are normalized per query as in Section 7, Step 2; the `z+raw` feature set also has their raw values.
- The tuned Milestone 4 config has `γ = 0`, which makes question-seeded PPR identical to B4w. The B7 *feature* therefore uses the spec's starting value `γ = 0.4`. B6 itself still uses the tuned `γ`.
- **Bounded-memory chunking & disk-backed memmaps:** `build_month_features(..., query_chunk_size=256, memmap_dir=...)` computes month features in query chunks and writes `(n_q, n_p, 17)` matrices directly to temporary `np.memmap` files when `memmap_dir` is set (bypassing the 2 GiB in-memory guard for larger clusters such as `so_bq`). `flatten_training_rows` streams chunks via a two-pass preallocated buffer/memmap, `evaluate_model_on_months` scores and ranks in query chunks, and `cross_validate` groups settings by `(base, feature_set, availability)` so each fold's flat training memmap is built once and freed between folds.
- Training rows are the full pool minus the asker, with no sampled negatives. Queries with no relevant user in the pool are left out of training (they give LambdaRank no pairs) but always count in evaluation.
- Text retrieval is isolated in `retrieve_similar_questions(...)`, which uses BM25 itself and Milestone 6's retriever for dense and hybrid variants.

### 1.4 Frozen Test & Segment Evaluation Integration (`tuning.py`, `analysis.py`, `05_evaluate_test.py`, `06_run_ablations_and_analyses.py`)
- `evaluate_systems_on_batches(...)` now accepts `b7_artifact` and evaluates `"B7"` alongside `B0–B6` in query chunks using the shared `assemble_b7_feature_matrix_chunk(...)` helper.
- `run_frozen_test_evaluation(...)` and `evaluate_distribution_shift(...)` accept `b7_artifact` (via `--b7-model` / `--b7-meta` in `scripts/05_evaluate_test.py` and `scripts/06_run_ablations_and_analyses.py`), reporting `B7` metrics, per-month trends, segments, and descriptive `B7_vs_B6` / `B7_vs_B3` / `B7_vs_B5` comparisons in `diagnostics` while keeping the `H1–H4` Holm family unchanged.

---

## 2. How to Run Milestone 7

```bash
uv sync --extra dev --extra ltr
CFG=reports/sample_ds/tables/tuned_milestone4_config.yaml
uv run python scripts/03_build_snapshots.py --config $CFG --split val

# Months 1-4 only; writes nothing
uv run python scripts/08_train_ltr.py --config $CFG --cv-only

# Months 1-4 selection, then the months 5-6 comparison (about 7 minutes)
uv run python scripts/08_train_ltr.py --config $CFG

# Optional: control chunk size or temporary memmap location for larger datasets (e.g. so_bq)
uv run python scripts/08_train_ltr.py --config $CFG --chunk-size 128 --cache-dir /tmp/ltr_cache

# Evaluate frozen test split or validation segment breakdowns with saved B7 artifact
uv run python scripts/05_evaluate_test.py --config $CFG --b7-model reports/sample_ds/tables/milestone7_b7_model.txt
uv run python scripts/06_run_ablations_and_analyses.py --config $CFG --split val_check --b7-model reports/sample_ds/tables/milestone7_b7_model.txt
```

B5 takes its weights from `tuned_milestone3_config.yaml` next to the config, or from `--b5-config`. Outputs in `reports/<run>/tables/`:
- `milestone7_ltr.json`
- `milestone7_b7_model.txt`

---

## 3. Verification & Dev-Sample Results (`datascience.stackexchange.com`)

### Automated Tests
Added [`tests/test_ltr_and_availability.py`](../tests/test_ltr_and_availability.py): month-boundary leakage (functions, full feature matrix, and `evaluate_systems_on_batches(..., systems=("B7",))`), hour-of-week wraparound, users without history, asker exclusion in training and ranking, a toy ranking with determinism, the missing-LightGBM path, setting selection, chunked memmap parity & `> 2 GiB` limit bypass, `evaluate_systems_on_batches` B7 parity vs `ltr_eval`, frozen test evaluation with `B7Artifact`, and an end-to-end run. Breaking the boundary (`<` to `<=`) in `availability.py` makes all three leakage tests fail; removing the wraparound fails its test.

**Reproduction check:** B3, B5 and B6 match `evaluate_systems_on_batches` exactly (largest per-query gap `0.0` over all four metrics) on months 1–4 and 5–6.

### Selection on Months 1–4 (458 queries, pools of 1,267–1,354 users)
Leave-one-month-out cross-validation over 24 configurations (start from zero or from the B6 score; normalized or normalized + raw features; 4/8/16 leaves; 100/500 rows per leaf), each at its best of 9 tree counts up to 200. By the Section 9.4 rule, the simplest configuration whose paired 95% CI does not exclude the best one wins.

| | NDCG@10 |
|---|---:|
| B3 / B5 / B6 | 0.2887 / 0.2881 / 0.2994 |
| Best CV score (from B6, normalized, 16 leaves, 500 rows, 20 trees) | 0.3194 |
| **Chosen (from zero, normalized, 4 leaves, 500 rows, 200 trees)** | **0.3143** |
| Chosen, without availability (CV) | 0.3047 |
| Chosen, scored on its own training data | 0.3699 |

### Comparison on Months 5–6 (225 queries, pools of 1,226 and 1,213 users)
Run once, after all choices were fixed, with no rerun. The ablation was also decided beforehand: same settings, without the availability features.

| System | NDCG@10 | Recall@5 | Recall@10 | MRR@10 | Top-1% Share | Gini (Top-5) |
|---|---:|---:|---:|---:|---:|---:|
| B3 | 0.3317 | 0.3970 | 0.4904 | 0.2991 | 0.918 | 0.992 |
| B5 | 0.3287 | **0.4015** | 0.4815 | 0.2976 | 0.918 | 0.992 |
| B6 (tuned linear fusion) | 0.3313 | 0.3993 | 0.4748 | 0.3027 | 0.887 | 0.990 |
| **B7** | **0.3708** | **0.4015** | **0.5237** | **0.3397** | 0.888 | 0.991 |
| B7 without availability | 0.3463 | 0.3793 | 0.4881 | 0.3192 | **0.862** | 0.990 |

| NDCG@10 comparison | Δ | 95% CI | p |
|---|---:|---|---:|
| **B7 vs. B6 (decision)** | **+0.0395** | **`[+0.0153, +0.0635]`** | **0.0006** |
| B7 vs. B3 | +0.0391 | `[+0.0136, +0.0682]` | 0.0039 |
| B7 vs. B5 | +0.0421 | `[+0.0170, +0.0704]` | 0.0022 |
| B7 vs. B7 without availability | +0.0245 | `[+0.0032, +0.0455]` | 0.0226 |
| B7 without availability vs. B6 | +0.0150 | `[-0.0044, +0.0332]` | 0.1219 |

Only the first row decides; the others are descriptive, with uncorrected p-values.

- **Availability matters.** Without it, the gain over B6 is not significant.
- **It is recency, not time of day.** By share of total gain: B3 42.4%, days since last answer 15.6%, B2 13.7%, question-seeded PPR 7.8%, B0 6.7%, B1 4.7%, TextSim 4.5%, B4w 4.0%, hour-of-week share 0.6%. This reading rests on importance alone; the two features were not ablated separately.
- **The gain is in ordering and depth, not Recall@5**, which barely moves (+0.002). Load concentration is unchanged from B6.

---

## 4. Limitations

- **The size of the gain is uncertain.** CV on months 1–4 suggested about +0.015 over B6, and the two held-out months differ: 2021-11 `0.3403` vs. `0.3224` (+0.018), 2021-12 `0.4057` vs. `0.3416` (+0.064).
- **Labels overlap the check months.** October questions keep collecting answers and votes for up to about 37 days, so labels used to train (and to tune B6) were not all known on 1 November. The spec's split has this property for every tuned system.
- The chosen 200 trees is the edge of the search grid; larger values were not tried.
- These are sample results, not full Stack Overflow results. Chunked memmap building now removes the 2 GiB in-memory limit for larger clusters (such as `so_bq`), though training/CV on `so_bq` has not yet been run end-to-end. Online single-query B7 latency was not measured separately (batch latency is recorded in `evaluate_systems_on_batches`).

---

## 5. Next Steps

1. **After Milestone 6:** if a dense or hybrid variant is selected for B6, run `scripts/08_train_ltr.py` with the tuned Milestone 6 config to retrain on months 1–4 and compare with the new B6. That is a second look at months 5–6 and must be reported as one.
2. When running frozen test evaluation after team sign-off, pass `--b7-model` (and optionally `--b7-meta`) to `scripts/05_evaluate_test.py` if B7 is adopted on validation.

---

## 6. Handoff

**Done:** Added query-chunked and disk-backed `np.memmap` feature construction (`build_month_features`, two-pass `flatten_training_rows`, chunked `score_month`/`evaluate_model_on_months`, grouped `cross_validate`, `--chunk-size`/`--cache-dir` in `08_train_ltr.py`) and wired `B7Artifact` into `evaluate_systems_on_batches`, `run_frozen_test_evaluation`, `evaluate_distribution_shift`, `05_evaluate_test.py`, and `06_run_ablations_and_analyses.py` (`--b7-model`, `--b7-meta`). Added 4 unit/integration tests covering memmap parity, B7 evaluation parity, B7 leakage, and frozen test integration.
**Verified:** Full `uv run pytest -q`, `uv run ruff check` on changed files, deliberate `<` -> `<=` boundary breakage check (all 3 leakage tests failed, then reverted), and `--help` checks for `05_evaluate_test.py`, `06_run_ablations_and_analyses.py`, and `08_train_ltr.py`.
**Not verified:** End-to-end `08_train_ltr.py` or `05_evaluate_test.py` run on the real `so_bq` dataset (no real data in worktree; test split must only be touched once).
**Next:** Commit and push `feat/m7-chunked-ltr-and-test-eval`, then run `08_train_ltr.py --chunk-size 128` on `so_bq` validation after Milestone 6 text selection completes.
