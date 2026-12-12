# Experiment Results Summary

**Evaluation Split:** `2022-01`–`2022-08` (`N = 9,687` unfiltered test queries, expanding monthly point-in-time snapshots, active `365`-day pool mean size `22,194.25` users)  
**Frozen Validation Hyperparameters ([tuning_val_tune.json](tuning_val_tune.json)):** `kappa_multiplier = 1.0`, `damping = 0.5`, `tag_seed_idf_alpha = 0.0`, `eta = 0.0`, `question_seed_tau_days = null`, `bm25_top_k = 50`, `seed_gamma = 0.1`  
**Source Data:** [test_main_summary.csv](test_main_summary.csv), [test_main_hypotheses.csv](test_main_hypotheses.csv), [online_latency_and_explain.json](online_latency_and_explain.json)

## Table 1: Main Baseline Comparison (`N = 9,687` Test Queries)

| Method | NDCG@10 | NDCG@30 | NDCG@50 | Recall@10 | Recall@50 | MRR@10 | MRR@50 | Top-1% Load Share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Global PageRank (ExpertiseRank)** | `0.0424` | `0.0541` | `0.0613` | `0.0797` | `0.1679` | `0.0312` | `0.0350` | `1.0000` |
| **Recency-Weighted Tag Activity** | `0.2145` | `0.2397` | `0.2484` | `0.2951` | `0.4450` | `0.1951` | `0.2024` | `0.9506` |
| **Bayesian User–Tag Quality** | `0.2413` | `0.2645` | `0.2720` | `0.3256` | **`0.4611`** | `0.2214` | `0.2281` | `0.9282` |
| **Proposed Method (Graph-Centric H-PPR)** | **`0.2497`** | **`0.2673`** | **`0.2748`** | **`0.3315`** | `0.4438` | **`0.2299`** | **`0.2355`** | **`0.7397`** |

## Table 2: Component Ablation Study (`N = 9,687` Test Queries)

| Variant / Design Choice | NDCG@10 | NDCG@30 | NDCG@50 | Recall@50 | MRR@50 | Step $\Delta$ NDCG@10 (95% CI) | Holm $p$ |
|---|---:|---:|---:|---:|---:|---|---:|
| **Base Unweighted Graph PPR** ($d = 0.5$, tag-only) | `0.1977` | `0.2174` | `0.2239` | `0.4037` | `0.1808` | — | — |
| **`+` Temporal, Specific & Answered-Only `Tag → Question`** | `0.2274` | `0.2481` | `0.2555` | `0.4387` | `0.2126` | **`+0.0297`** (`[+0.0255, +0.0338]`) | `0.0004` |
| **`+` Undecayed Quality `Question → User`, $\kappa_0$ & Uniform Seed** | `0.2414` | `0.2626` | `0.2698` | `0.4511` | `0.2275` | **`+0.0141`** (`[+0.0117, +0.0161]`) | `0.0004` |
| **`+` Competition `User → User` ($\eta = 0.05$, diagnostic)** | `0.2419` | `0.2627` | `0.2702` | **`0.4518`** | `0.2278` | `+0.0004` (`[+0.0002, +0.0007]`) | `0.0019` |
| **`+` BM25 Similar-Question Seeds ($\gamma = 0.1$, Final Model)** | **`0.2497`** | **`0.2673`** | **`0.2748`** | `0.4438` | **`0.2355`** | **`+0.0078`** *(+$0.0082$ w/o $P_{UU}$)* | `0.0004` |

## Key Takeaways
- **Consistent Rank-Weighted Gains:** The Proposed Method outperforms all baselines across every rank-weighted cutoff (`NDCG@10/30/50`, `MRR@10/50`) and `Recall@5/10` (`0.2859`/`0.3315`), winning `8/8` test months over Bayesian User–Tag Quality (`+0.0084` overall `NDCG@10`, Holm $p = 0.0005$).
- **Load Concentration & Latency:** Top-1% expert load share drops from `92.82%` (Bayesian) to **`73.97%`**, and single-query online CPU inference runs in **`p50 = 84.05 ms` (`p95 = 125.48 ms`)** with `max_abs_diff = 1.82e-10` vs. batched PPR.
- **Validation Parsimony:** Competition `User → User` edges ($\eta = 0.05$) did not pass the validation CI threshold (`p = 0.706`), so $\eta = 0.0$ is kept in the final model (`+0.0082` `NDCG@10` from BM25 seeds alone, $p = 0.0001$).
