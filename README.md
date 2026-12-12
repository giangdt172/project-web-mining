# Quality-Aware Expert Recommendation on Stack Overflow via Heterogeneous Graph Mining

Point-in-time, quality-aware expert recommendation for Stack Overflow using **Absorbing Personalized PageRank (H-PPR)** on a heterogeneous `Tag → Question → User → Tag` graph with BM25 similar-question entry seeds.

See [REPORT.md](REPORT.md) for the full methodology, figures, experimental results, and worked path explanation, and [docs/design_v4_link_analysis.md](docs/design_v4_link_analysis.md) for the technical design specification.

## About the Project

Given a newly posted Stack Overflow question (initial title, body text, and tags at creation time), the system ranks eligible active answerers (`365`-day cluster activity window, excluding the asker) using only strictly historical data predating the question's month (`< YYYY-MM-01 00:00 UTC`):

- **Temporal, Tag-Specific & Answered-Only `Tag → Question` ($P_{TQ}$):** Weights answered historical questions by $\exp(-\Delta t / \tau) / |\mathrm{tags}(q)|$, preventing dead-end probability loss into unanswered questions (`42.3%` in recent months) and focusing walks on active domain experts.
- **Undecayed Intrinsic Quality `Question → User` ($P_{QU}$) + Stationary Leak ($\kappa_0$):** Separates answer quality $q(a; M)$ from recency decay so vote and acceptance signals stay sharp across both recent single-answer questions and multi-year archives.
- **Time-Decayed `User → Tag` ($\tilde{P}_{UT}$):** Row-normalizes decayed user–tag expertise directly without redundant IDF multiplication.
- **BM25 Secondary Entry Seeds ($Q_{\text{ret}}$):** Retrieves top-`50` answered historical questions via point-in-time BM25 to inject targeted question-level evidence directly into the random walk.
- **Exact Online Serving & Path Explainability:** Linear per-tag caching serves single queries in `84.05 ms` median CPU latency (`max_abs_diff = 1.82e-10` vs. batched PPR) and decomposes every score into exact Hop-1, Hop-2, and multi-hop path contributions.

**Headline Test Results (`2022-01`–`2022-08`, `9,687` queries):**
- **Proposed Method (Graph-Centric H-PPR):** **`0.2497` NDCG@10** (`0.2673` NDCG@30, `0.2748` NDCG@50), `0.2859` Recall@5, `0.3315` Recall@10, `0.4438` Recall@50, `0.2299` MRR@10 (`0.2355` MRR@50), `0.7397` Top-1% Load Share.
- **Baselines:** Bayesian User–Tag Quality (`0.2413` NDCG@10, `0.2720` NDCG@50, `0.9282` Top-1% Share), Recency-Weighted Tag Activity (`0.2145` NDCG@10), and Global PageRank (`0.0424` NDCG@10). All rank-weighted gains are Holm-significant ($p = 0.0005$), winning `8/8` test months while cutting Top-1% expert load share by `18.9` percentage points.

## Repository Structure

```text
.
├── REPORT.md                           # Final project report (architecture, setup, results, worked example)
├── pyproject.toml                      # Project metadata and dependencies
├── configs/
│   └── link_analysis_v4.yaml           # Experiment configuration, splits, and tuning grids
├── data/
│   ├── raw/                            # Stack Exchange XML / .7z dumps (gitignored)
│   ├── interim/                        # Filtered Parquet tables (gitignored)
│   ├── processed/                      # Cleaned precomputed matrices & fixed-horizon labels (gitignored)
│   └── snapshots/                      # Dependency-cached monthly graphs & BM25 indexes (gitignored)
├── docs/
│   └── design_v4_link_analysis.md      # Graph-centric link analysis specification
├── results/                            # Committed metrics, tuning logs, and online latency outputs
├── scripts/
│   ├── 01_extract_and_validate.py      # Step 1: XML/Parquet extraction, sanity checks, fixed-horizon labels
│   ├── 02_build_dataset.py             # Step 2: Precompute cumulative votes, tag weights, & eval queries
│   └── run_link_analysis_v4.py         # Step 3: Tune on val_tune, evaluate val_check/test_main, benchmark
├── src/so_expert_rec/
│   ├── config.py                       # Typed YAML config loader & stage cache keys
│   ├── data/                           # Streaming XML parser, tag clustering, cleaning, labels, precompute
│   ├── features/                       # Point-in-time quality, expertise matrices, monthly snapshot builders
│   ├── graph/                          # Block transition builder, absorbing PPR solver, PageRank/HITS/HKPR walks
│   ├── retrieval/                      # Point-in-time BM25 question indexer
│   ├── models/                         # Shared candidate pool & deterministic tie-breaking ranker
│   └── evaluation/                     # Metrics, bootstrap/randomization significance, monthly query/segment loaders
└── tests/                              # Unit and point-in-time leakage tests
```

## Setup

Requires **Python 3.10+** and [uv](https://docs.astral.sh/uv/) (plus `7z` / `p7zip-full` on `PATH` only if extracting `.7z` archives directly):

```bash
uv sync --extra dev
```

## How to Get & Prepare the Data

All data files live under `data/` (gitignored). You can prepare `data/processed/so_bq/` using either raw Stack Exchange XML dumps or pre-exported Parquet tables.

### Option A — From Raw Stack Exchange XML Dump (or `.7z`)

1. Download a Stack Exchange / Stack Overflow data dump (`Posts.xml`, `Votes.xml`, `PostHistory.xml`, `Tags.xml`, and optional `TagSynonyms.xml`, or their `.7z` archives) into `data/raw/`.
2. Run extraction/labeling and precomputation:

```bash
uv run python scripts/01_extract_and_validate.py --config configs/link_analysis_v4.yaml
uv run python scripts/02_build_dataset.py --config configs/link_analysis_v4.yaml
```

### Option B — From Pre-Exported BigQuery Interim Parquet (`data/interim/so_bq/`)

1. Place `questions.parquet`, `answers.parquet`, `votes.parquet`, `post_history.parquet`, and `cluster_tags.json` in `data/interim/so_bq/`.
2. Validate, generate fixed-horizon labels, and precompute snapshot stores:

```bash
uv run python scripts/01_extract_and_validate.py --config configs/link_analysis_v4.yaml --from-interim
uv run python scripts/02_build_dataset.py --config configs/link_analysis_v4.yaml
```

Both options produce `data/processed/so_bq/` (`eval_queries.parquet`, `labels.parquet`, `answers_index.parquet`, `cumulative_votes.npz`, `answer_tag_weights.npz`, `reputation_votes.npz`, `cluster_tags.json`, `vocab.json`).

## How to Reproduce Results

Once `data/processed/so_bq/` is ready, run the full tuning, validation audit, 8-month test evaluation, ablation study, and online latency benchmark:

```bash
uv run python scripts/run_link_analysis_v4.py --config configs/link_analysis_v4.yaml --output-dir results
```

For a quick end-to-end smoke check (1 month per split, $\le 64$ queries/month, skipping hyperparameter sweep):

```bash
uv run python scripts/run_link_analysis_v4.py --config configs/link_analysis_v4.yaml --output-dir /tmp/v4_smoke --smoke --skip-tuning
```

Key result files in `results/`:
- [`results/results.md`](results/results.md) — Formatted summary containing the main baseline comparison and component ablation tables (`@10`, `@30`, `@50`).
- `tuning_val_tune.json` — Staged hyperparameter sweeps (`2021-07`–`2021-10`, `5,378` queries) and selected values.
- `test_main_summary.csv` & `test_main_hypotheses.csv` — Full `2022-01`–`2022-08` (`9,687` queries) metrics (`NDCG@10/30/50`, `Recall@5/10/50`, `MRR@10/50`, load share) and Holm-corrected paired significance tests.
- `online_latency_and_explain.json` — Single-query CPU latency (`p50`/`p95`), exactness verification vs. batched PPR, and the worked path-explainability output.

## Running Tests

```bash
uv run pytest -q
```
