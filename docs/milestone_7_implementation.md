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
- Train, predict, feature importance, save and load. LightGBM is imported lazily.
- Label gains are `0 / 1 / 3` for relevance `0 / 1 / 2`, matching the `2^rel − 1` gains of the project's NDCG. Training is seeded and deterministic, with 4 threads.

### 1.3 Features and Experiment (`src/so_expert_rec/evaluation/ltr_eval.py`, `scripts/08_train_ltr.py`)
- **Features** for every (query, pool user) pair: B0, B1, B2, B3, B4w, question-seeded PPR, TextSim and both availability features. Components and the hour-of-week share are normalized per query as in Section 7, Step 2; the `z+raw` feature set also has their raw values.
- The tuned Milestone 4 config has `γ = 0`, which makes question-seeded PPR identical to B4w. The B7 *feature* therefore uses the spec's starting value `γ = 0.4`. B6 itself still uses the tuned `γ`.
- Training rows are the full pool minus the asker, with no sampled negatives. Queries with no relevant user in the pool are left out of training (they give LambdaRank no pairs) but always count in evaluation.
- Text retrieval is isolated in `retrieve_similar_questions(...)`, which uses BM25 itself and Milestone 6's retriever for dense and hybrid variants.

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
```

B5 takes its weights from `tuned_milestone3_config.yaml` next to the config, or from `--b5-config`. Outputs in `reports/<run>/tables/`:
- `milestone7_ltr.json`
- `milestone7_b7_model.txt`

---

## 3. Verification & Dev-Sample Results (`datascience.stackexchange.com`)

### Automated Tests
Added [`tests/test_ltr_and_availability.py`](../tests/test_ltr_and_availability.py): month-boundary leakage (functions and full feature matrix), hour-of-week wraparound, users without history, asker exclusion in training and ranking, a toy ranking with determinism, the missing-LightGBM path, setting selection, and an end-to-end run. Breaking the boundary (`<` to `<=`) in either availability function makes two tests fail; removing the wraparound fails its test.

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
- These are sample results, not full Stack Overflow results. Each month's feature matrix is held in memory and refused above 2 GiB, so the full dataset needs a chunked version first. B7 latency was not measured.

---

## 5. Next Steps

1. **After Milestone 6:** if a dense or hybrid variant is selected for B6, run `scripts/08_train_ltr.py` with the tuned Milestone 6 config to retrain on months 1–4 and compare with the new B6. That is a second look at months 5–6 and must be reported as one.
2. Add B7 as a system in `evaluate_systems_on_batches` and the frozen test scripts, which do not know it yet.
