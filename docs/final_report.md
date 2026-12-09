# Quality-Aware Expert Recommendation on Stack Overflow via Heterogeneous Graph Mining

**Final Project Report — Methodology, Hypotheses, Experimental Results, and Analysis**

---

## Executive Summary

This report summarizes the design, implementation, and empirical evaluation of a **point-in-time, quality-aware expert recommendation system** for Stack Overflow. Given a newly posted question (its initial title, body, and tags at time $t_0$), the system ranks eligible community members by their likelihood of posting a *useful* answer using only historical data strictly predating $t_0$.

Evaluated on a 346,016-question Machine Learning / Deep Learning Stack Overflow cluster exported from Google BigQuery (`2016-01-01` to `2022-09-25`), with staged validation tuning on `2021-07..2021-12` (`7,947` evaluable queries) and a **single-touch frozen test evaluation** on `2022-01..2022-08` (`9,687` evaluable queries, mean candidate pool `22,194` users):

- **All four pre-registered research hypotheses (H1–H4) are statistically significant** after Holm–Bonferroni correction ($\text{holm\_p} = 0.0004$ for every hypothesis).
- The final system (**B6**: linear fusion of Bayesian-smoothed quality expertise `B3` and BM25 question-seeded absorbing Personalized PageRank `B6_ppr_text`) achieves **`0.2537` NDCG@10** (`0.2871` Recall@5, `0.3422` Recall@10, `0.2326` MRR@10), outperforming pure recency-decayed activity (`B2`, `0.2145`, **+18.3% relative**), quality expertise alone (`B3`, `0.2413`, **+0.0124**), and tag-only graph fusion (`B5`, `0.2461`, **+0.0075**), while winning in **8 out of 8 test months** and reducing top-1% expert load concentration (`0.928 → 0.881`).
- In Milestone 6, comparing lexical BM25 against 768-d dense embeddings (`ibm-granite/granite-embedding-english-r2`) and BM25+dense hybrid retrieval showed that hybrid retrieval improved standalone neighbor similarity (`B6_text_sim` `0.1609 → 0.1704`), but after graph diffusion and `B3` fusion, lexical BM25 matched hybrid within noise (`0.2372` vs. `0.2373` on held-out validation months 5–6) and was retained under the parsimony rule.
- Online single-query inference using exact per-tag PPR linearity achieves **`p50 = 87.2 ms` (`p95 = 125.9 ms`)** per query on a 4-vCPU / 16 GB RAM CPU machine, matching batched PPR to `2.34e-10`.

---

## 1. Introduction

### 1.1 Problem Motivation
Community Question Answering (CQA) platforms such as Stack Overflow depend on routing newly asked questions to knowledgeable, active contributors before the question goes stale. Naive heuristics suffer from three well-known failure modes:

1. **Activity bias:** Ranking users by raw answer count favors prolific or high-reputation generalists rather than contributors who consistently write *useful*, accepted answers in the specific technical sub-domain.
2. **Temporal leakage in offline evaluation:** Many CQA studies accidentally use dump-time snapshot columns (`Users.Reputation`, `Posts.Score`, `AcceptedAnswerId`, or post-edit question text/tags), allowing future votes, edits by answerers, and multi-year search-engine vote accumulation to leak into features and labels.
3. **Load concentration and specialization:** Pure aggregated tag tables concentrate recommendations onto a tiny elite of top-1% veterans while missing emerging or niche specialists who answered closely related past questions.

### 1.2 Problem Formulation & Fixed-Horizon Labels
Given a new question $q^*$ posted at time $t_0$ with its **initial** title, body, and tags (from `PostHistory` types 1/2/3), rank a shared pool of active candidate users $u \in \mathcal{C}_M \setminus \{\text{asker}(q^*)\}$ using only information available strictly before the first day of month $M$ (snapshot $S_M$).

To guarantee that ground-truth labels have an identical meaning regardless of how close a question is to the end of the dataset, we define **fixed-horizon graded relevance**:
- An answer $a$ to question $q^*$ is **eligible** if it is posted within $H_a = 7$ days of $q^*$, is not a self-answer, has a non-null owner, and is not community wiki.
- Its **horizon label score** counts only upvotes ($+1$) and downvotes ($-1$) dated within $H_v = 30$ days of $a$.
- **Graded relevance (`useful` — primary target):**
  - `2` if accepted (`VoteTypeId = 1`) within $H_v = 30$ days;
  - `1` otherwise if horizon label score $\ge 1$;
  - `0` otherwise.
- **Secondary label (`responded`):** `1` for any eligible answer (regardless of votes/acceptance), enabling us to separate *who responds* from *who answers well*.
- **Censoring boundary:** The last usable evaluation question date is $\text{dump\_date} - H_a - H_v = \text{2022-09-25} - 37\text{d} = \text{2022-08-19}$. Questions closed as duplicates (`PostHistoryTypeId = 10`, `Comment ∈ {'1', '101'}`) are retained in historical features but excluded from evaluation queries.

---

## 2. Dataset & Experimental Setup

### 2.1 Domain Cluster & Data Extraction
We study a focused Machine Learning / Deep Learning Stack Overflow cluster exported from `bigquery-public-data.stackoverflow` (`2016-01-01` to `2022-09-25`, frozen in `configs/so_bigquery.yaml`):
- **Seed tags (7):** `pytorch`, `tensorflow`, `keras`, `cuda`, `deep-learning`, `machine-learning`, `scikit-learn`.
- **Co-occurrence expansion:** Tags with $P(\text{any seed} \mid t) \ge 0.10$ and $\text{count}(t) \ge 10$ expand the qualifying cluster to **932 domain tags** (while generic co-occurring tags such as `python` remain as graph/feature tag nodes without qualifying unrelated questions, handled via snapshot IDF weighting).
- **Extracted volume:** `346,016` questions, `342,855` answers, `1,441,254` vote events (`VoteTypeId ∈ {1, 2, 3}`), `213,537` initial/close `PostHistory` events (`>= 2021-07-01`), `63,653` tag records, `15,222` unique observed tags, and `116,055` unique eligible historical answerers.

### 2.2 Data Integrity & Horizon Diagnostics (Milestone 1)
From [milestone1_summary.json](../reports/so_bq/tables/milestone1_summary.json):
- **Vote-reconstructed score sanity check (`688,871` posts):** **`99.990%` exact match** (`100.00%` within $\pm 1$, $\text{MAE} = 0.00010$), confirming that day-level `Votes` accurately reconstruct point-in-time post scores.
- **Empirical horizon capture curves** ([horizon_curves.png](../reports/so_bq/figures/horizon_curves.png)):
  - **Answer delay:** `68.3%` within 1 day, `72.0%` within 3 days, **`75.1%` within $H_a = 7$ days**, `79.6%` within 30 days.
  - **Vote delay:** `37.5%` within 7 days, **`41.0%` within $H_v = 30$ days**, `45.4%` within 90 days — confirming a sharp initial elbow followed by a multi-year search-engine tail that would bias uncapped historical scores toward older answers.
- **Graded label distribution:** `80,215` grade `0`, `48,784` grade `1`, `94,640` grade `2`. Across all useful queries, `90.7%` have 1 useful answerer, `8.1%` have 2, and `1.2%` have 3+.

### 2.3 Chronological Splits & Point-in-Time Guarantees
All evaluations take place **strictly before the November 2022 launch of ChatGPT** to avoid abrupt platform-wide distribution shift in the main experiment ([monthly_volumes.png](../reports/so_bq/figures/monthly_volumes.png)):

| Split | Date Window | Months | Total Questions | Evaluable Useful Queries | Queries with $\ge 2$ Useful | Purpose |
|---|---|---:|---:|---:|---:|---|
| **History** | `2017-01` .. `2021-06` *(plus 2016 warm-up)* | 54 | 241,821 | 96,446 | 8,988 | Historical features only |
| **Val (Tune)** | `2021-07` .. `2021-10` | 4 | 16,317 | **5,378** | 488 | Staged hyperparameter tuning |
| **Val (Check)** | `2021-11` .. `2021-12` | 2 | 9,459 | **2,569** | 188 | Overfitting check & model selection audit |
| **Test (Main)** | `2022-01` .. `2022-09` *(usable thru `2022-08-19`)* | 8 usable | 44,748 | **9,687** | 805 | Single-touch frozen final evaluation |

**Point-in-time single source of truth:** For every evaluation month $M$, snapshot $S_M$ strictly restricts all answers, votes, acceptances, `df_M(t)`, tag priors $\mu_t$, leak threshold $\kappa$, candidate pools, BM25 indexes, and dense embedding prefixes to timestamps `< YYYY-MM-01 00:00 UTC`. Forbidden snapshot fields (`Users.Reputation`, `Posts.Score`, `ViewCount`, `AnswerCount`, `ClosedDate`) are never read as features.

---

## 3. Proposed Methodology

The system combines three complementary, interpretable signals over a shared candidate pool without requiring neural training or graph neural networks:

```mermaid
flowchart LR
    Q["New Question q* (initial title, body, tags)"] --> T["Tag IDF weights π_t"]
    Q --> R["Text Retrieval (BM25 / Dense / Hybrid) -> Top-K past questions"]
    T --> E["B3: User-Tag Quality Expertise E_prod(u, q*)"]
    T --> PPR["Heterogeneous Graph T -> Q -> U -> T Absorbing PPR (κ leak)"]
    R -->|"γ question seeds"| PPR
    R -->|"Direct neighbor quality"| TS["TextSim(u)"]
    E --> F["Per-query log1p + z-score Linear Fusion (B5 / B6)"]
    PPR --> F
    TS --> F
    F --> Out["Ranked Expert Pool (asker excluded, deterministic tie-break)"]
```

### 3.1 Horizon-Capped Answer Quality & Answer-Level Recency Decay
To prevent old answers from accumulating unfair vote advantages, each historical answer $a \in S_M$ is scored using votes strictly within $[t_a, \min(t_a + H_v, M))$:

$$\mathrm{score}_M(a) = \#\text{up} - \#\text{down} \;\text{in}\; [t_a, \min(t_a + H_v, M))$$

$$q(a; M) = \varepsilon + \log\!\bigl(1 + \max(0, \mathrm{score}_M(a))\bigr) + \beta\,\mathbf{1}[a \text{ accepted before } M]$$

Exponential recency decay is applied **once, at the answer level**:

$$w_\tau(a; M) = \exp\!\left(-\frac{t_M - t_a}{\tau}\right), \qquad q_\tau(a; M) = q(a; M)\,w_\tau(a; M)$$

### 3.2 Aggregated User–Tag Expertise Table (`B3`)
Using fractional tag weights $w_{a,t} = \mathbf{1}[t \in \mathrm{tags}(q_a)] / |\mathrm{tags}(q_a)|$, we build sparse $|T| \times |U|$ matrices of decayed quality sums $E_{\mathrm{sum}}(u, t)$, decayed counts $n_\tau(u, t)$, tag-level average quality priors $\mu_t$, and Bayesian-smoothed expertise $E_{\mathrm{prod}}(u, t)$:

$$E_{\mathrm{sum}}(u,t) = \sum_{a \in A(u)} w_{a,t}\, q_\tau(a), \qquad n_\tau(u,t) = \sum_{a \in A(u)} w_{a,t}\, w_\tau(a), \qquad \mu_t = \frac{\sum_u E_{\mathrm{sum}}(u,t)}{\sum_u n_\tau(u,t)}$$

$$\bar{E}(u,t) = \frac{E_{\mathrm{sum}}(u,t) + m\,\mu_t}{n_\tau(u,t) + m}, \qquad E_{\mathrm{prod}}(u,t) = \bar{E}(u,t)\cdot\log\bigl(1 + n_\tau(u,t)\bigr)$$

For a query $q^*$, tags are weighted by snapshot IDF $\pi_t \propto \log(N_{Q,M} / \mathrm{df}_M(t))$ (normalized to sum to 1; unseen tags get 0), yielding $E(u, q^*) = \sum_t \pi_t E_{\mathrm{prod}}(u, t)$.

### 3.3 Heterogeneous Graph & Absorbing Personalized PageRank (`B4w`, `B5`)
Each monthly snapshot constructs a directed, sub-stochastic 3-partite transition graph over Tags $T$, Historical Questions $Q$, and Users $U$:

| Directed Edge | Transition Probability | Design Rationale |
|---|---|---|
| `Tag → Question` | $1 / |Q_t|$ | Uniform over historical questions bearing tag $t$ |
| `Question → User` | $\dfrac{\sum_{a \in A(q), u} q_\tau(a)}{\sum_{a \in A(q)} q_\tau(a) + \kappa}$ | Quality-weighted; remaining mass $\kappa / (\sum q_\tau + \kappa)$ is **absorbed** |
| `User → Tag` | $\dfrac{E_{\mathrm{sum}}(u, t)}{\sum_{t'} E_{\mathrm{sum}}(u, t')}$ | Distributes user walk mass proportionally to tag expertise |

Here $\kappa = c \cdot \mathrm{median}(q_\tau)$ over snapshot answers prevents a lone weak or stale answer from capturing 100% of a question's transition mass. Absorbing leaked mass instead of renormalizing preserves exact per-query ranking while making the Neumann-series PPR solution **strictly linear in the restart vector $s$**:

$$x = (1 - d)\sum_{k=0}^{\infty} (d P^\top)^k s$$

Linearity enables two major algorithmic properties:
1. **Offline evaluation:** Because the standard graph is a 3-partite cycle ($T \to Q \to U \to T$), each Neumann iteration only activates one block ($3\times$ fewer sparse FLOPs and $\sim 4\times$ less memory traffic), parallelized across CPU threads (`~8×` speedup at `0.00e+00` numerical difference).
2. **Online serving:** Caching user entries of per-tag PPR vectors $X_T$ allows exact single-query composition for both tag restarts and question seeds without running iterative PPR at query time:
   $$x_q[U] = d(1-d)P(q,\cdot) + d^2 (P(q,\cdot) P_{UT}) X_T$$

### 3.4 Question-Text Retrieval & 3-Way Fusion (`B6`)
Two leakage-free text views are built from initial `PostHistory`:
- **BM25 view (`bm25_text`):** Title, prose, inline code/identifiers, and the first 3 non-empty lines of each `<pre>` code block or traceback (indexed per snapshot via `bm25s` strictly over questions `< YYYY-MM-01`).
- **Dense view (`dense_text`):** Title plus up to 200 words of prose (`<pre>` blocks stripped), embedded with `ibm-granite/granite-embedding-english-r2` (768-d, L2-normalized, date-sorted memory-mapped `.npy`) and searched via exact prefix cosine similarity $Q_v V[:n_M]^\top$.
- **Hybrid:** Unweighted 1-indexed RRF (`rrf_k = 60`) over BM25 and dense top-$K$ lists.

Retrieved top-$K$ historical questions $N_K$ enter `B6` via:
1. **Question-seeded PPR restart:** $s = (1 - \gamma)\sum_t \pi_t e_t + \gamma \sum_{q \in N_K} \hat{\mathrm{sim}}(q)\, e_q$ (falling back cleanly when either side is empty).
2. **Direct neighbor quality (`TextSim`):** $\mathrm{TextSim}(u) = \sum_{q \in N_K} \mathrm{sim}(q^*, q) \sum_{a \in A(q), u} q_\tau(a)$.

### 3.5 Shared Candidate Pool, Normalization, Fusion & Systems Compared
Every system ranks the **exact same candidate pool** $\mathcal{C}_M$ (users with $\ge 1$ cluster answer within the last $W$ days before $M$, excluding the asker) with identical deterministic per-question random tie-breaking. Each component is normalized per query within $\mathcal{C}_M$ via $z = \mathrm{standardize}(\log(1 + x / \mathrm{median}_{>0}(x)))$ before linear fusion (compared against parameter-free RRF on validation).

| System | Description |
|---|---|
| **B0** | Recent tag answer count within a sliding window |
| **B1** | Point-in-time cluster vote-based reputation proxy (global, tag-agnostic) |
| **B2** | Recency-decayed tag activity $n_\tau(u, t)$ (same $\tau$ and IDF as B3) |
| **B3** | Quality-weighted Bayesian expertise $E_{\mathrm{prod}}(u, t)$ |
| **B4** | Unweighted heterogeneous PPR (edge weights = 1, $\kappa = 0$, same $d$ as B4w) |
| **B4w** | Quality-weighted absorbing PPR with $\kappa$ leak |
| **B4w_1hop** | One-hop diagnostic $\mathrm{PPR}_1(u) = \sum_t \pi_t \sum_q P(t, q) P(q, u)$ |
| **B5** | Linear fusion of `B3` + `B4w` |
| **B6_ppr_text** | Question-seeded absorbing PPR (`γ > 0`) |
| **B6_text_sim** | Direct retrieved-question quality score `TextSim(u)` |
| **B6** | Full fusion of `B3` + `B6_ppr_text` (+ optional `TextSim`) |

---

## 4. Hypotheses & Staged Validation Protocol

Each pre-registered hypothesis isolates **one controlled change**, tested via paired bootstrap 95% confidence intervals (1,000 resamples), two-sided paired randomization tests (10,000 trials), and Holm–Bonferroni correction across H1–H4 ($\alpha = 0.05$):

| ID | Hypothesis | Controlled Comparison | Sole Difference |
|---|---|---|---|
| **H1** | Historical answer quality predicts useful answers better than activity | **B3 vs. B2** (same $\tau$) | Quality weights ($E_{\mathrm{prod}}$) vs. decayed counts ($n_\tau$) |
| **H2** | Heterogeneous link analysis adds value beyond the user–tag table | **B5 vs. B3** | Adding quality-weighted absorbing PPR (`B4w`) |
| **H3** | Quality-weighting and $\kappa$-leak absorption improve link analysis | **B4w vs. B4** (same $d$) | $q_\tau$ edge weights + $\kappa$ leak vs. unweighted, $\kappa = 0$ |
| **H4** | Matching specific question text adds value beyond tags | **B6 vs. B5** | Adding question-text retrieval (selected on validation) |

### Staged Validation Tuning Summary (`2021-07..2021-10`, `N = 5,378` queries)
Hyperparameters were frozen sequentially on validation months 1–4 with bootstrap-CI parsimony checks (default kept unless tuned beat it with CI excluding 0):
- **Stage 0 (Candidate pool $W$):** $W = 90\text{d}$ (`6,767` pool, `61.3%` recall) → $W = 180\text{d}$ (`13,070` pool, `67.7%` recall) → **$W = 365\text{d}$ selected** (`25,194` pool, `72.6%` candidate recall; `22.8%` cold-start share).
- **Stage 1 (`B3` quality table):** Adopted tuned `E_prod` with $\varepsilon = 0.5$, $\beta = 2.0$, $\tau = 180\text{d}$, $m = 10.0$ (`+0.0119` over default, CI `[+0.0090, +0.0150]`). Equal-effort Stage 1b selected `b0_window_days = 90`, `b2_tau_days = 180.0`.
- **Stage 2 (`B4w`, `B4`, `B5`):** Adopted `B4w` with $c = 2.0$ ($\kappa$ multiplier), $d = 0.7$ (`+0.0029`, CI `[+0.0018, +0.0040]`); adopted linear `B5` (`0.8 B3 + 0.2 B4w`) over RRF (`+0.0045`, CI `[+0.0016, +0.0076]`).
- **Stage 3 & Milestone 6 (Text variant & `B6` fusion):** Evaluated BM25, dense Granite R2, and hybrid BM25+Granite R2 on the identical Stage 3 grid ($K \in \{20, 50, 100\}$, $\gamma \in \{0, 0.2, 0.4, 0.6\}$, RRF vs. 3-simplex linear weights):

| Retrieval Variant | Tuned `K`, `γ`, Linear Weights (`exp / ppr / text_sim`) | Val M1–4 NDCG@10 | Gap vs. Best (95% CI) | Val M5–6 `B6` (`B6_text_sim`) |
|---|---|---:|---|---:|
| **`bm25`** *(selected)* | `K=100, γ=0.4`, `0.5 / 0.5 / 0.0` | `0.2335` | `+0.0014 [-0.0010, +0.0036]` | `0.2372` (`0.1609`) |
| `dense_granite_r2` | `K=100, γ=0.4`, `0.7 / 0.3 / 0.0` | `0.2311` | `+0.0039 [+0.0013, +0.0065]` | `0.2308` (`0.1532`) |
| `hybrid_granite_r2` | `K=100, γ=0.6`, `0.6 / 0.4 / 0.0` | `0.2349` | `0.0000` (reference) | `0.2373` (`0.1704`) |

Because `hybrid_granite_r2 − bm25` did not exclude `0` (and tied on held-out months 5–6: `0.2373` vs. `0.2372`), the parsimony rule selected **`bm25`** (`K=100, γ=0.4`, `0.5 B3 + 0.5 B6_ppr_text`, `text_sim = 0.0`) as the single frozen configuration for `test_main`.

---

## 5. Main Experimental Results (Single-Touch Frozen Test)

Evaluated once on **`test_main`** (`2022-01-01` .. `2022-08-19`, **`N = 9,687` useful queries**, mean pool `22,194` users, `72.71%` candidate recall, `22.32%` cold-start share) from [test_evaluation.json](../reports/so_bq/tables/test/test_evaluation.json) and [test_main_systems.csv](../reports/so_bq/tables/test/test_main_systems.csv):

### 5.1 Overall System Performance

| System | NDCG@10 | Recall@5 | Recall@10 | MRR@10 | Top-1% Slot Share | Gini (Top-5) | Batch p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **B1** (vote rep proxy) | 0.0150 | 0.0218 | 0.0306 | 0.0103 | 1.000 | 1.000 | 160.8 |
| **B0** (recent tag activity, 90d) | 0.2064 | 0.2394 | 0.2953 | 0.1842 | 0.922 | 0.992 | 989.2 |
| **B2** (decayed activity, `τ=180`) | 0.2145 | 0.2427 | 0.2951 | 0.1951 | 0.951 | 0.995 | 684.2 |
| **B3** (quality `E_prod`, `τ=180`) | 0.2413 | 0.2741 | 0.3256 | 0.2214 | 0.928 | 0.994 | 685.8 |
| **B4** (unweighted PPR, `d=0.7`) | 0.1960 | 0.2311 | 0.2868 | 0.1730 | 0.796 | 0.979 | 25,778.7 |
| **B4w** (quality PPR + `κ` leak) | 0.2137 | 0.2469 | 0.3036 | 0.1911 | 0.767 | 0.972 | 19,499.0 |
| **B4w_1hop** (one-hop diagnostic) | 0.2127 | 0.2461 | 0.3033 | 0.1901 | 0.758 | 0.970 | 7,413.6 |
| **B5** (linear `0.8 B3 + 0.2 B4w`) | 0.2461 | 0.2782 | 0.3317 | 0.2259 | 0.920 | 0.993 | 21,379.3 |
| **B6_ppr_text** (question-seeded PPR) | 0.2215 | 0.2562 | 0.2912 | 0.2050 | **0.663** | **0.943** | 54,227.8 |
| **B6_text_sim** (`TextSim` alone) | 0.1722 | 0.1952 | 0.2293 | 0.1586 | **0.455** | **0.899** | 16,163.3 |
| **B6** (`0.5 B3 + 0.5 B6_ppr_text`) | **0.2537** | **0.2871** | **0.3422** | **0.2326** | 0.881 | 0.990 | 57,129.4 |

### 5.2 Hypothesis Test Results (Holm–Bonferroni Corrected)
From [test_hypotheses_holm.csv](../reports/so_bq/tables/test/test_hypotheses_holm.csv):

| Hypothesis / Diagnostic | Comparison | Mean A | Mean B | $\Delta$ NDCG@10 | 95% Bootstrap CI | Raw $p$ | Holm $p$ | Outcome |
|---|---|---:|---:|---:|---|---:|---:|---|
| **H1** | **B3 vs. B2** (same $\tau$) | 0.2413 | 0.2145 | **+0.0268** | `[+0.0245, +0.0291]` | `9.999e-05` | **`0.0004`** | **Supported** |
| **H2** | **B5 vs. B3** | 0.2461 | 0.2413 | **+0.0049** | `[+0.0037, +0.0061]` | `9.999e-05` | **`0.0004`** | **Supported** |
| **H3** | **B4w vs. B4** (same $d$) | 0.2137 | 0.1960 | **+0.0177** | `[+0.0154, +0.0201]` | `9.999e-05` | **`0.0004`** | **Supported** |
| **H4** | **B6 vs. B5** | 0.2537 | 0.2461 | **+0.0075** | `[+0.0055, +0.0098]` | `9.999e-05` | **`0.0004`** | **Supported** |
| *Diag.* | **B6 vs. B3** | 0.2537 | 0.2413 | **+0.0124** | `[+0.0100, +0.0150]` | `9.999e-05` | — | Significant |
| *Diag.* | **B4w vs. B4w_1hop** | 0.2137 | 0.2127 | **+0.0009** | `[+0.0003, +0.0015]` | `0.0045` | — | Significant |
| *Diag.* | **B6_ppr_text vs. B4w** | 0.2215 | 0.2137 | **+0.0078** | `[+0.0042, +0.0116]` | `9.999e-05` | — | Significant |

### 5.3 Temporal Stability Across All 8 Test Months
From [test_main_monthly_trends.csv](../reports/so_bq/tables/test/test_main_monthly_trends.csv), **`B6 > B5 > B3` holds monotonically in every single month (`8/8`)**:

| Month | Queries | Pool Size | Candidate Recall | B3 NDCG@10 | B5 NDCG@10 | B6 NDCG@10 | $\Delta$ (B6 − B3) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `2022-01` | 1,261 | 23,182 | 73.83% | 0.2723 | 0.2787 | **0.2789** | `+0.0066` |
| `2022-02` | 1,221 | 22,825 | 73.30% | 0.2700 | 0.2735 | **0.2859** | `+0.0159` |
| `2022-03` | 1,422 | 22,560 | 73.28% | 0.2503 | 0.2563 | **0.2670** | `+0.0167` |
| `2022-04` | 1,203 | 22,273 | 73.15% | 0.2387 | 0.2448 | **0.2564** | `+0.0177` |
| `2022-05` | 1,265 | 21,966 | 71.07% | 0.2256 | 0.2297 | **0.2331** | `+0.0075` |
| `2022-06` | 1,263 | 21,685 | 71.42% | 0.2391 | 0.2432 | **0.2489** | `+0.0098` |
| `2022-07` | 1,240 | 21,589 | 71.94% | 0.2139 | 0.2203 | **0.2293** | `+0.0154` |
| `2022-08` | 812 | 21,474 | 74.14% | 0.2073 | 0.2084 | **0.2154** | `+0.0081` |

*(Note: absolute NDCG@10 gradually declines over 2022 as the candidate pool narrows from `23,182` to `21,474` and active experts churn, yet the relative advantage of `B6` over `B3` remains steady throughout.)*

---

## 6. Deep-Dive Analyses

### 6.1 Ablation Study (`test_main`)
From [ablations_test_main.md](../reports/so_bq/tables/analyses_test_main/ablations_test_main.md), each ablation alters **one design component** from the frozen `full` reference (`B3 = 0.2413`, `B4w = 0.2137`, `B5 = 0.2461`, `B6 = 0.2537`):

| Ablation | $\Delta$ B3 | $\Delta$ B4w | $\Delta$ B5 | $\Delta$ B6 (95% CI) | B6 Top-1% | Key Finding |
|---|---:|---:|---:|---|---:|---|
| `full` (reference) | `0.2413` | `0.2137` | `0.2461` | `0.2537` | 0.881 | Reference system |
| **`no_decay` ($\tau = \infty$)** | **−0.0393** | **−0.0173** | **−0.0425** | **−0.0293** `[-0.0326, -0.0261]` | 0.894 | **Largest impact:** expert activity churn makes recency decay indispensable |
| **`alt_fusion_method` (RRF)** | `0.0000` | `0.0000` | **−0.0073** | **−0.0252** `[-0.0286, -0.0221]` | 0.782 | Magnitude-preserving `log1p`+z-score fusion strongly beats rank-only RRF |
| **`uniform_tag_weights`** | **−0.0347** | `+0.0068` | **−0.0274** | **−0.0144** `[-0.0160, -0.0128]` | 0.926 | IDF prevents broad tags (`python`) from drowning niche tags (`cuda`) |
| **`alt_expertise_variant` ($E_{\mathrm{sum}}$)** | **−0.0311** | `0.0000` | **−0.0240** | **−0.0127** `[-0.0143, -0.0110]` | 0.921 | Bayesian-smoothed $E_{\mathrm{prod}}$ sharply outperforms unsmoothed $E_{\mathrm{sum}}$ |
| **`no_kappa_leak` ($\kappa = 0$)** | `0.0000` | **−0.0156** | `−0.0002` | `−0.0003` `[-0.0013, +0.0008]` | 0.890 | **Drives H3:** removes 88% of `B4w`'s standalone gain over `B4` (`+0.0177`) |
| **`one_hop_ppr`** | `0.0000` | **−0.0009** | **`+0.0025`** | **`+0.0031`** `[+0.0015, +0.0045]` | **0.859** | **Notable finding:** local 1-hop graph signal complements global `B3` even better than multi-hop |
| `no_acceptance_bonus` ($\beta=0$) | `+0.0023` | `+0.0007` | `+0.0004` | `+0.0005` `[-0.0004, +0.0014]` | 0.876 | Upvote quality alone carries almost all signal; acceptance bonus is slightly noisy |
| `uncapped_vote_score` | `+0.0004` | `+0.0002` | `+0.0002` | `+0.0001` `[-0.0003, +0.0005]` | 0.881 | With $\tau = 180\text{d}$, recent answers dominate so vote-capping impact is minimal |
| `asker_answerer_edges` | `0.0000` | `+0.0015` | `−0.0003` | `−0.0002` `[-0.0006, +0.0003]` | 0.886 | Minor standalone graph bump, zero benefit after fusion — keep clean `T→Q→U→T` |
| `no_availability_filter` ($W=\infty$) | `+0.0002` | **−0.0041** | `+0.0018` | `−0.0005` `[-0.0017, +0.0009]` | **0.964** | Without the 365d filter, pool bloats ~5× and Top-1% load jumps `0.881 → 0.964` |

**Three analytical highlights from the ablations:**
1. **Why `no_kappa_leak` destroys standalone `B4w` (`−0.0156`) yet barely moves `B6` (`−0.0003`):** Without $\kappa$, questions with one low-quality answer send 100% of their probability mass to that weak author, severely hurting `B4w` (`0.2137 → 0.1980`, almost erasing the entire H3 gain over `B4 = 0.1960`). Inside `B5`/`B6`, `B3`'s Bayesian prior suppresses low-count noisy users, masking the drop — though $\kappa$ still improves `B6`'s load diversity (`Top-1% 0.890 → 0.881`).
2. **Why `one_hop_ppr` helps *fused* `B5`/`B6` (`+0.0025` / `+0.0031`) while slightly trailing *standalone* `B4w` (`−0.0009`):** Standalone multi-hop PPR recovers global expert authority across tag neighborhoods, helping `B4w`. However, once fused with `B3` (which already models global user–tag authority), higher-hop diffusion (`d = 0.7`) blurs local question-specific matches back toward global hubs, whereas 1-hop (`Tag/Question → User`) stays sharply localized — achieving `0.2567` NDCG@10 with lower concentration (`0.859`) and faster runtime.
3. **Why `uniform_tag_weights` helps standalone `B4w` (`+0.0068`) while hurting `B3` (`−0.0347`):** Because `Tag → Question` transitions already divide by $|Q_t|$, `B4w` inherently normalizes tag frequency once; applying IDF on top double-penalizes popular tags in standalone `B4w`, whereas `B3` has no $|Q_t|$ normalization and critically depends on IDF.

### 6.2 Segment Breakdowns (`test_main`)
From [segments_test_main.json](../reports/so_bq/tables/analyses_test_main/segments_test_main.json):

| Segment Dimension | Bucket | $N$ | Share | B2 | B3 | B4w | B5 | **B6** | B6 vs. B3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Answerer History** | `cold_start` (0 prior answers) | 2,019 | 20.8% | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | — |
| | **`few_history`** | 1,411 | 14.6% | 0.0139 | 0.0188 | **0.0392** | 0.0218 | **0.0302** | **+60.4%** |
| | **`moderate_history`** | 1,564 | 16.1% | 0.0614 | 0.0785 | 0.0926 | 0.0851 | **0.1016** | **+29.4%** |
| | `many_history` | 4,693 | 48.4% | 0.4181 | 0.4662 | 0.3984 | 0.4732 | **0.4807** | **+3.1%** |
| **Answerer Count** | `single_answerer` (1 useful) | 8,882 | 91.7% | 0.2182 | 0.2449 | 0.2171 | 0.2501 | **0.2579** | +5.3% |
| | `multi_answerer` ($\ge 2$ useful) | 805 | 8.3% | 0.1735 | 0.2013 | 0.1759 | 0.2029 | **0.2072** | +2.9% |
| **Tag Frequency** | `head_tags` | 9,678 | 99.9% | 0.2146 | 0.2414 | 0.2137 | 0.2462 | **0.2538** | +5.1% |
| | `tail_tags` | 9 | 0.1% | 0.1481 | 0.1507 | **0.1590** | 0.1507 | 0.1507 | +0.0% |

**Key insight — Where graph & text retrieval create disproportionate value:**
- **Cold-start is the primary absolute ceiling:** `20.8%` of test queries are answered exclusively by users with zero prior cluster history (`0.0000` for every historical model). On the `many_history` half of queries (`48.4%`), `B6` reaches **`0.4807` NDCG@10**, **`0.6259` Recall@10**, and **`0.4478` MRR@10**.
- **Surfacing niche/emerging experts:** On `few_history` answerers, standalone **`B4w` (`0.0392`) more than doubles `B3` (`0.0188`)**, and `B6` beats `B3` by **`+60.4%`** (and **`+29.4%`** on `moderate_history`). Because `E_prod` shrinks low-count users toward the tag prior and multiplies by $\log(1 + n_\tau)$, it systematically under-ranks emerging specialists; question-seeded PPR directly bridges specific questions to those contributors and cuts Top-1% load share from `0.928` (`B3`) to `0.881` (`B6`) and `0.663` (`B6_ppr_text`).

### 6.3 Responded vs. Useful Contrast (H1 Mechanism Check)
From [responded_vs_useful_test_main.json](../reports/so_bq/tables/analyses_test_main/responded_vs_useful_test_main.json):

| Label Target | Evaluable Queries | B0 | B2 | B3 | $\Delta$ (B3 − B2) | 95% CI | $p$-value |
|---|---:|---:|---:|---:|---:|---|---:|
| **`useful`** (primary, graded 0/1/2) | 9,687 | 0.2064 | 0.2145 | **0.2413** | **+0.0268** (+12.5% rel.) | `[+0.0245, +0.0291]` | `9.999e-05` |
| **`responded`** (any eligible answer) | 15,031 | 0.1787 | 0.1829 | **0.2042** | **+0.0213** (+11.6% rel.) | `[+0.0196, +0.0232]` | `9.999e-05` |

Quality weighting (`B3`) yields a **25.8% larger absolute NDCG@10 gain** (`+0.0268` vs. `+0.0213`) when predicting *useful* answers than when merely predicting *who responds*, confirming that historical answer quality captures expertise beyond raw posting volume.

### 6.4 Why Lexical BM25 Matched Dense Embeddings (Milestone 6 Analysis)
Although `hybrid_granite_r2` improved standalone question-neighbor quality (`B6_text_sim` rose from `0.1609` → `0.1704`, `+0.0095` on validation months 5–6), it did not significantly outperform `bm25` after graph diffusion (`0.2373` vs. `0.2372`):
1. **Code & traceback visibility:** `bm25_text` retains inline identifiers and the first 3 lines of `<pre>` code blocks/tracebacks (e.g., exact PyTorch/CUDA API names and stack traces), whereas `dense_text` strips `<pre>` blocks and keeps only 200 words of prose.
2. **Graph smoothing absorbs small retrieval differences:** For all three variants, linear tuning set `text_sim = 0.0` and routed 100% of text signal through question-seeded PPR (`γ = 0.4–0.6`), where 100 retrieved questions diffuse mass over the shared `Q → U → T` graph.
3. **General-domain encoder & equal-weight RRF:** `granite-embedding-english-r2` is a general English model (not code-tuned) combined with BM25 via unweighted RRF (`rrf_k = 60`).

### 6.5 Runtime, Memory & Engineering Optimizations
All experiments (including 346K questions, `~2.25M`-edge graphs, and 15 monthly snapshots) ran end-to-end on a **4-vCPU / 16 GB RAM (0 swap)** CPU VM:
- **Online demo latency** (`2022-08`, `N = 256` queries, `21,474` candidates, `336,917` BM25 docs):
  - BM25 retrieval: `p50 = 16.5 ms`, `p95 = 44.4 ms`
  - Online per-tag cached PPR + question seeds: `p50 = 66.6 ms`, `p95 = 100.1 ms`
  - **Total online B6:** **`p50 = 87.2 ms`**, **`p95 = 125.9 ms`** per query (`max |online − batched| = 2.34e-10`).
- **Systems optimizations implemented:**
  - **3-partite block Neumann PPR + 4-thread chunking** (`src/so_expert_rec/graph/ppr.py`): `7.95×` faster PPR (`33.6s → 4.2s` per 256 queries on `N = 418K` nodes) with `0.00e+00` numerical difference.
  - **Exact Stage-3 PPR linearity:** Reusing tag-only and per-$K$ question-only PPR across all $\gamma$ values cut Stage 3 PPR solves by `3×` (`~24×` combined speedup).
  - **Row-indexed PPR & pool-restricted online tag cache:** Reduced peak memory from `>14 GB` (OOM) to `<3.5 GB`.

---

## 7. Limitations & Future Work

1. **Cold-start ceiling (`22.3%`):** One-fifth of useful answers come from first-time cluster answerers who have no prior activity in $S_M$. Bridging this gap requires cross-domain signals (e.g., user activity outside the ML/DL tag cluster or profile/badge signals available point-in-time).
2. **Pre-Nov-2022 BigQuery freeze:** Because `bigquery-public-data.stackoverflow` ends at `2022-09-25`, the post-ChatGPT distribution-shift split (`2023-07..2024-06`) could not be evaluated on `so_bq`; future work should replicate the frozen model on a 2024+ Stack Exchange dump.
3. **Deleted posts residual:** Posts deleted between $t_0$ and the dump freeze date are absent from public Stack Exchange exports (a standard archival limitation).
4. **Future extensions already scaffolded in the repository:**
   - **Code-aware dense embeddings & tuned hybrid weighting:** Retaining `<pre>` signatures/tracebacks in `dense_text` or using a code-specialized encoder (e.g., `jina-embeddings-v2-base-code`) with weighted hybrid retrieval.
   - **One-hop question-seeded fusion:** Exploring the `one_hop_ppr` ablation finding (`B6 = 0.2567`, lower load concentration, faster inference) on a fresh validation split.
   - **Milestone 7 (`B7` LightGBM LambdaRank + temporal availability):** Chunked memmap training (`scripts/08_train_ltr.py`) adding `days_since_last_answer` and `hour_of_week_share` on top of B0–B6 features.
   - **Milestone 8 (Interactive Demo & Graph Explorer):** Serving real-time recommendations with CC BY-SA answer attributions via `scripts/09_run_demo.py` and interactive graph visualizations in [reports/so_bq/figures/graphs/index.html](../reports/so_bq/figures/graphs/index.html).

---

## 8. Reproducibility & Generated Artifacts

All results reported above are archived under `reports/so_bq/`:
- **Data & Milestone 1 diagnostics:** [milestone1_summary.json](../reports/so_bq/tables/milestone1_summary.json), [score_sanity_check.json](../reports/so_bq/tables/score_sanity_check.json), [horizon_curves.png](../reports/so_bq/figures/horizon_curves.png), [monthly_volumes.png](../reports/so_bq/figures/monthly_volumes.png)
- **Staged validation configs & tables:** [tuned_milestone2_config.yaml](../reports/so_bq/tables/tuned_milestone2_config.yaml), [tuned_milestone3_config.yaml](../reports/so_bq/tables/tuned_milestone3_config.yaml), [tuned_milestone4_config.yaml](../reports/so_bq/tables/tuned_milestone4_config.yaml), [tuned_milestone6_config.yaml](../reports/so_bq/tables/tuned_milestone6_config.yaml), [milestone6_tuning.json](../reports/so_bq/tables/milestone6_tuning.json)
- **Frozen main test tables:** [test_evaluation.json](../reports/so_bq/tables/test/test_evaluation.json), [test_main_systems.csv](../reports/so_bq/tables/test/test_main_systems.csv), [test_hypotheses_holm.csv](../reports/so_bq/tables/test/test_hypotheses_holm.csv), [test_main_monthly_trends.csv](../reports/so_bq/tables/test/test_main_monthly_trends.csv)
- **Ablations, segments & analyses:** [ablations_test_main.md](../reports/so_bq/tables/analyses_test_main/ablations_test_main.md), [segments_test_main.json](../reports/so_bq/tables/analyses_test_main/segments_test_main.json), [responded_vs_useful_test_main.json](../reports/so_bq/tables/analyses_test_main/responded_vs_useful_test_main.json), [latency_test_main.json](../reports/so_bq/tables/analyses_test_main/latency_test_main.json)
- **Interactive graph visualizations:** [reports/so_bq/figures/graphs/index.html](../reports/so_bq/figures/graphs/index.html)
