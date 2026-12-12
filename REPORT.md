# Stack Overflow Expert and Topic Discovery

**Code & Configuration:** [link_analysis_v4.yaml](file:///home/webmining/project-web-mining/configs/link_analysis_v4.yaml), [builder.py](file:///home/webmining/project-web-mining/src/so_expert_rec/graph/builder.py), [ppr.py](file:///home/webmining/project-web-mining/src/so_expert_rec/graph/ppr.py), [walks.py](file:///home/webmining/project-web-mining/src/so_expert_rec/graph/walks.py), [snapshot.py](file:///home/webmining/project-web-mining/src/so_expert_rec/features/snapshot.py), [run_link_analysis_v4.py](file:///home/webmining/project-web-mining/scripts/run_link_analysis_v4.py)  
**Experiment Artifacts:** [results.md](file:///home/webmining/project-web-mining/results/results.md), [test_main_summary.csv](file:///home/webmining/project-web-mining/results/test_main_summary.csv), [test_main_hypotheses.csv](file:///home/webmining/project-web-mining/results/test_main_hypotheses.csv), [tuning_val_tune.json](file:///home/webmining/project-web-mining/results/tuning_val_tune.json), [online_latency_and_explain.json](file:///home/webmining/project-web-mining/results/online_latency_and_explain.json)

---

## 1. Introduction

Community Question Answering (CQA) platforms like Stack Overflow rely on timely, high-quality answers before newly posted questions go stale. Expert recommendation aims to route each incoming question to community members most likely to provide a helpful answer. However, classical expert-finding heuristics suffer from three recurring weaknesses:

1. **Activity & Superstar Concentration:** Flat tag–user frequency tables route most questions to a tiny elite of prolific veterans, overloading top contributors while overlooking emerging or specialized experts.
2. **Temporal Leakage in Evaluation:** Offline benchmarks that read dump-time columns (`Score`, `AcceptedAnswerId`, or post-edit tags) leak multi-year search-engine votes and post-answer edits into training features and labels.
3. **Naïve Graph Construction Traps:** In prior heterogeneous random-walk designs on Stack Overflow, time-blind `Tag → Question` edges flooded into recent unanswered questions (`42.3%` in the recent 180-day window), while mixing exponential time decay into the absorbing quality threshold collapsed quality discrimination on `Question → User` transitions.

In this project, we formulate expert recommendation through a **pure Graph-Centric Link Analysis** lens. Rather than combining neural embeddings, learning-to-rank trees, and score-fusion heuristics, we show that fixing edge semantics inside a 3-partite heterogeneous **Absorbing Personalized PageRank (H-PPR)** walk — decoupling recency from intrinsic answer quality, eliminating unanswered question dead ends, and injecting BM25 similar-question evidence solely as secondary graph entry seeds — significantly outperforms Global PageRank, Recency Activity, Bayesian User–Tag Quality, and Unweighted Graph PPR, while reducing Top-1% expert load concentration (`92.8% → 74.0%`) and providing exact path-based explanations in `84.05 ms` median latency on CPU.

---

## 2. Problem Formulation

### 2.1 Point-in-Time Ranking & Fixed-Horizon Relevance
Given a newly posted question $q^*$ at timestamp $t_0$ in evaluation month $M$ (represented strictly by its initial title, body text, and initial tag set $T(q^*)$ from creation-time `PostHistory`), the task is to rank all eligible active candidate users $u \in \mathcal{C}_M \setminus \{\text{asker}(q^*)\}$ by their likelihood of providing a useful answer.

To guarantee strict temporal validity and consistent ground-truth semantics across all months:
- **Point-in-Time Snapshot ($S_M$):** All historical questions, answers, votes, acceptances, and text indexes used to construct $G_M$ must strictly precede month start (`< YYYY-MM-01 00:00 UTC`).
- **Expanding Monthly Window:** After evaluating month $M$, all questions, answers, and votes from month $M$ are incorporated into the historical snapshot $S_{M+1}$ for month $M+1$.
- **Fixed-Horizon Graded Labels:** An answer $a$ to $q^*$ is eligible if posted within $H_a = 7$ days of $t_0$ (excluding self-answers and community-wiki posts). Its label uses only votes cast within $H_v = 30$ days of $a$:
  $$\text{relevance}(q^*, u) = \begin{cases} 2 & \text{if } u \text{ posted an eligible answer accepted within } H_v = 30\text{ days}, \\ 1 & \text{else if } u \text{ posted an eligible answer with } (\text{upvotes} - \text{downvotes}) \ge 1 \text{ within } H_v = 30\text{ days}, \\ 0 & \text{otherwise.} \end{cases}$$
- **Active Candidate Pool ($\mathcal{C}_M$):** All cluster users who posted at least one eligible answer within the preceding $W = 365$ days (`< YYYY-MM-01`), excluding $\text{asker}(q^*)$ at query time.

```mermaid
flowchart LR
    Hist["Historical Data Before Month M"] --> Snap["Point-in-Time Graph G_M and BM25 Index"]
    Snap --> Pool["Active 365-Day Candidate Pool C_M"]
    Query["New Question q* in Month M (Initial Tags and Text)"] --> Ranker["Graph-Centric Absorbing PPR Ranker"]
    Snap --> Ranker
    Pool --> Ranker
    Ranker --> Eval["Ranked Experts Evaluated vs Fixed-Horizon Labels (7d Answer, 30d Votes)"]
    Eval --> Next["Advance to Month M+1: Add Month M History into S_{M+1}"]
```
**Figure 1:** Overall problem setup and expanding monthly point-in-time evaluation pipeline.

---

## 3. Method

### 3.1 Heterogeneous Graph Architecture
We construct a sub-stochastic heterogeneous graph $G_M = (V, E, W)$ with node ordering `[Tags, Questions, Users]` and an implicit `Absorbing Sink` that captures quality-filtered or dead-end probability mass.

```mermaid
flowchart LR
    Qnew["New Question q* (Tags and Text)"] -- "(1 - gamma) Tag Seed" --> T["Tag Nodes (T)"]
    Qnew -- "gamma BM25 Top-50 Answered Seed" --> Qret["Retrieved Questions Q_ret"]
    T -- "P_TQ: Recency, Tag Specificity, Answered-Only" --> Q["Historical Questions (Q)"]
    Qret --> Q
    Q -- "P_QU: Undecayed Quality q(a; M)" --> U["Answerer Users (U)"]
    Q -. "Stationary Quality Leak kappa_0" .-> Sink(("Absorbing Sink"))
    U -- "P_UT (1 - eta): Time-Decayed Expertise" --> T
    U -. "P_UU (eta): Diagnostic Competition (Loser to Winner)" .-> U
    U --> Out["Final Ranking Score x(u) and Path Explanation"]
```
**Figure 2:** Heterogeneous link-analysis graph architecture with decoupled temporal/quality edges and dual query seeds.

To avoid double time decay and prevent quality-leak collapse across multi-year archives, we define two point-in-time quantities for each historical answer $a$ posted at $t_a < t_M$ (using score $\mathrm{score}_M(a) = \#\mathrm{up}_M(a) - \#\mathrm{down}_M(a)$ observed before $t_M$ within $H_v$):
$$q(a; M) = \varepsilon + \log\!\bigl(1 + \max(0, \mathrm{score}_M(a))\bigr) + \beta\,\mathbf{1}[\text{accepted before } t_M], \qquad q_\tau(a; M) = q(a; M)\cdot\exp\!\left(-\frac{t_M - t_a}{\tau}\right)$$
with $\varepsilon = 0.5$, $\beta = 2.0$, and $\tau = 180\text{ days}$. Using these quantities, the block transition matrix $P$ combines four directed edge blocks:

$$P = \begin{pmatrix}
0 & P_{TQ} & 0 \\
0 & 0 & P_{QU} \\
(1-\eta)\tilde{P}_{UT} & 0 & \eta\tilde{P}_{UU}
\end{pmatrix}$$

1. **`Tag → Question` ($P_{TQ}$):** Defined strictly over historical questions with at least one answer before $t_M$ ($Q_{t, M}^{\text{ans}}$), eliminating dead-end losses into unanswered questions (`42.3%` in the recent 180-day window):
   $$w(t \to q) = \frac{\exp\!\left(-\frac{t_M - t_q}{\tau}\right)}{|\mathrm{tags}(q)|}\cdot\mathbf{1}[q \in Q_{t, M}^{\text{ans}}], \qquad P_{TQ}(t, q) = \frac{w(t \to q)}{\sum_{q' \in Q_{t, M}^{\text{ans}}} w(t \to q')}$$
2. **`Question → User` ($P_{QU}$):** Uses **undecayed** intrinsic quality $q(a; M)$ paired with stationary absorbing leak $\kappa_0 = c \cdot \mathrm{median}_{a \in S_M}(q(a; M))$, preserving vote and acceptance separation across both old and single-answer questions:
   $$P_{QU}(q, u) = \frac{\sum_{a \in A_M(q, u)} q(a; M)}{\sum_{u'} \sum_{a \in A_M(q, u')} q(a; M) + \kappa_0}$$
3. **`User → Tag` ($\tilde{P}_{UT}$):** Row-normalizes time-decayed user–tag expertise $E_{\mathrm{sum}}(u, t) = \sum_{a \in A_M(u, t)} q_\tau(a; M)/|\mathrm{tags}(q_a)|$ directly without multiplying by tag IDF (avoiding redundant penalization of core tags already normalized by $P_{TQ}$).
4. **`User → User` ($\tilde{P}_{UU}$, Diagnostic Ablation):** Constructed over multi-answer questions as directed competition edges $(u_{\text{lose}} \to u_{\text{win}})$ weighted by $\bigl(q(a_{\text{win}}; M) - q(a_{\text{lose}}; M)\bigr)\exp(-(t_M - t_q)/\tau)$ and blended via $\eta \in [0, 1]$ (where users with only one outgoing edge type retain total mass `1.0`).

### 3.2 Dual Seeding, Random Walk Algorithm & Online Serving
For a new query $q^*$, the restart vector $s(q^*) = (1 - \gamma)\,s_{\text{tag}}(q^*) + \gamma\,s_{\text{ret}}(q^*)$ mixes uniform tag seeds over $T(q^*) \cap T_M$ ($\mathrm{IDF}_M(t)^\alpha$ with tuned $\alpha = 0$) and normalized BM25 scores over the top-$K$ (`50`) answered historical questions $Q_{\text{ret}} \subset Q_M^{\text{ans}}$ (with fallbacks to `100%` of the non-empty block if tags or retrieved hits are empty). Scores are computed via **Absorbing Personalized PageRank**:
$$x(q^*) = (1 - d) \sum_{k=0}^{\infty} d^k (P^\top)^k s(q^*)$$

```mermaid
flowchart TD
    subgraph Offline ["Offline Monthly Build (Once per Month M)"]
        G["Build Sparse Blocks P_TQ, P_QU, P_UT and BM25 Index"] --> Cache["Precompute Per-Tag User PPR Cache X_T"]
    end
    subgraph Online ["Online Single-Query Inference (< 100 ms CPU)"]
        In["New Question q* (Tags and Text)"] --> TSeed["Build Tag Restart Vector s_tag(q*)"]
        In --> QRet["BM25 Top-50 Answered Questions s_ret(q*)"]
        TSeed --> LinTag["Lookup Linear Combination s_tag^T X_T"]
        Cache --> LinTag
        QRet --> QStep["Propagate u_eff = (I - d P_UU)^{-1} P_QU^T s_ret"]
        QStep --> Combine["Combine Direct + Tag Return Scores via Linearity"]
        LinTag --> Combine
        Combine --> Rank["Exclude Asker, Rank Pool, and Output Path Breakdown"]
    end
```
**Figure 3:** Two-stage algorithm separating offline per-tag PPR caching from fast online linear inference.

Because every walk starts strictly on Tag and Question nodes ($x^{(0)}(u) = 0$) and propagates linearly, each user's final score $x(u)$ decomposes exactly across path depths into:
$$x(u) = \underbrace{\gamma\, x_{\text{ret}}^{(1)}(u)}_{\text{Hop 1: } Q_{\text{ret}} \to U} + \underbrace{(1 - \gamma)\, x_{\text{tag}}^{(2)}(u)}_{\text{Hop 2: } T \to Q \to U} + \underbrace{\gamma\, x_{\text{ret}}^{(2)}(u)}_{\text{Hop 2: } Q_{\text{ret}} \to U \to U} + \underbrace{x_{\text{higher}}^{(k \ge 3)}(u)}_{\text{Multi-Hop } k \ge 3}$$

---

## 4. Experiment Setup

### 4.1 Dataset & Expanding Chronological Testing Protocol
- **Dataset (`so_bq`):** Machine Learning / Deep Learning cluster extracted from Stack Overflow (`2016-01-01` to `2022-09-25`), containing `346,016` questions, `342,855` answers, `1,441,254` votes, `15,222` tags, `116,055` answerers, and `169,682` historical askers prior to `2022-01`.
- **Chronological Splits & Transparency Note:**
  - **History:** `2016-01`–`2021-06` (feature/graph warm-up only).
  - **Validation Tuning (`2021-07`–`2021-10`, `5,378` queries):** Staged coordinate tuning of graph/seed hyperparameters under a parsimony rule (accepting a parameter addition only if its 95% bootstrap CI excludes zero).
  - **Validation Audit (`2021-11`–`2021-12`, `2,569` queries):** Held-out generalization check before running test.
  - **Test (`2022-01`–`2022-08`, `9,687` queries):** Full unfiltered expanding-month evaluation across all `8` usable test months (`mean_pool_size = 22,194.25`, active-pool `candidate_recall = 72.71%`, `cold_start_share = 22.32%`). Because this v4 graph architecture was designed after inspecting earlier v3 diagnostics on `2022`, this split is reported transparently as a **second-touch post-redesign evaluation** with hyperparameters frozen strictly on validation.
- **Frozen Validation Hyperparameters ([tuning_val_tune.json](file:///home/webmining/project-web-mining/results/tuning_val_tune.json)):** `kappa_multiplier = 1.0`, `damping = 0.5`, `tag_seed_idf_alpha = 0.0` (uniform tag seeds), `eta = 0.0` (competition edges rejected by parsimony CI `[-0.00040, +0.00064]`, $p = 0.706$), `question_seed_tau_days = null` (undecayed BM25 seeds), `bm25_top_k = 50`, and `seed_gamma = 0.1`.
- **Metrics & Significance:** `NDCG@10` (primary), `Recall@5`, `Recall@10`, `MRR@10`, `Top-1% Load Share` (fraction of Top-5 slots assigned to the top 1% most recommended users), `Gini Top-5`, and online latency (`p50`, `p95` ms). Statistical significance uses 1,000 paired bootstrap resamples and 10,000 paired randomization trials with Holm–Bonferroni correction ($\alpha = 0.05$).

### 4.2 Baselines Compared
We compare our **Proposed Method (Graph-Centric H-PPR)** against **3 simple, distinct baselines** under identical candidate pools, asker exclusion, and deterministic tie-breaking:
1. **Global PageRank (ExpertiseRank):** Query-independent PageRank ($d = 0.85$, dangling-node teleportation) computed over the full historical `Asker → Answerer` interaction graph ($U_{\text{ask}, M} \cup U_{\text{ans}, M}$).
2. **Recency-Weighted Tag Activity:** Pure activity-frequency baseline scoring candidates by exponentially decayed answer counts ($\tau = 180\text{d}$) across query tags.
3. **Bayesian User–Tag Quality:** Strong flat non-graph baseline scoring candidates via Bayesian-smoothed user–tag quality (`E_prod` with $\varepsilon = 0.5, \beta = 2.0, \tau = 180\text{d}, m = 10$).

---

## 5. Results and Analysis

### 5.1 Main Baseline Comparison

#### Table 1: Main Test Results (`2022-01`–`2022-08`, `N = 9,687` Unfiltered Queries)

| Method | NDCG@10 | NDCG@30 | NDCG@50 | Recall@10 | Recall@50 | MRR@10 | MRR@50 | Top-1% Load Share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Global PageRank (ExpertiseRank)** | `0.0424` | `0.0541` | `0.0613` | `0.0797` | `0.1679` | `0.0312` | `0.0350` | `1.0000` |
| **Recency-Weighted Tag Activity** | `0.2145` | `0.2397` | `0.2484` | `0.2951` | `0.4450` | `0.1951` | `0.2024` | `0.9506` |
| **Bayesian User–Tag Quality** | `0.2413` | `0.2645` | `0.2720` | `0.3256` | **`0.4611`** | `0.2214` | `0.2281` | `0.9282` |
| **Proposed Method (Graph-Centric H-PPR)** | **`0.2497`** | **`0.2673`** | **`0.2748`** | **`0.3315`** | `0.4438` | **`0.2299`** | **`0.2355`** | **`0.7397`** |

**Key Findings from Table 1:**
- **Pure Link Analysis Leads All Rank-Weighted Metrics & Cutoffs:** Without neural embeddings, LightGBM, or score fusion, the Proposed Method wins **NDCG@10 (`0.2497`), NDCG@30 (`0.2673`), NDCG@50 (`0.2748`), Recall@5 (`0.2859` vs. `0.2741`), Recall@10 (`0.3315`), MRR@10 (`0.2299`), and MRR@50 (`0.2355`)**, beating Global PageRank (`+0.2072` NDCG@10), Recency-Weighted Tag Activity (`+0.0352`), and Bayesian User–Tag Quality (`+0.0084`, 95% CI `[+0.0050, +0.0117]`, all Holm $p = 0.0005$).
- **Top-of-List Precision vs. Deep-Tail Recall Trade-Off at `@50`:** While our method holds a consistent advantage on top-rank quality (`NDCG@10..50` and `MRR@10..50`), Bayesian User–Tag Quality achieves higher `Recall@50` (`0.4611` vs. `0.4438`). This happens because broad tag-level smoothing casts a wider tail across ranks 20–50 for frequent veterans (`many_history` `Recall@50 = 0.8065` vs. `0.7651`), whereas BM25 `top_k = 50` question seeding focuses probability mass sharply into ranks 1–10 (while still winning `few_history` `Recall@50`: `0.1479` vs. `0.1043`).
- **Temporal Consistency & Warm-User Robustness:** Our method beats all three baselines in **`8/8` test months** (`+0.0054` to `+0.0152` NDCG@10 over Bayesian User–Tag Quality) and on the validation audit (`2021-11`–`2021-12`, `N = 2,569`: **`0.2438`** vs. `0.2341`). Across the `7,668` warm queries (excluding `2,019` `cold_start` queries capped at `0.0000`), it reaches **`0.3154` vs. `0.3048` NDCG@10** (`0.3377` vs. `0.3341` NDCG@30, `0.3472` vs. `0.3436` NDCG@50, `0.2975` vs. `0.2881` MRR@50), beating Bayesian User–Tag Quality by **`2.58×`** on low-history contributors (`1–4` answers: `0.0486` vs. `0.0188`) and **`+35.0%`** on moderate-history experts (`5–19` answers: `0.1060` vs. `0.0785`), while matching it on frequent experts ($\ge 20$ answers: `0.4654` vs. `0.4662` NDCG@10; higher MRR@10 `0.4340` vs. `0.4332`).
- **Balanced Recommendation Load & Fast Online Serving:** Flat and global baselines send `92.8%`–`100%` of Top-5 slots to the Top-1% elite contributors, whereas our graph walk cuts `Top-1% Load Share` to **`74.0%`** (`-18.9` percentage points) and reduces `Gini Top-5` from `0.9935` to `0.9637`. Using the precomputed per-tag cache (`150.08 s` offline build on `2022-01`), online single-query CPU inference runs in **`p50 = 84.05 ms` (`p95 = 125.48 ms`)**, matching batched PPR within `max_abs_diff = 1.82e-10`.

![Main Test Comparison Across Cutoffs](results/figures/fig2_main_multi_cutoff.png)
**Figure 4:** Zoomed `×100` grouped bar comparison across the three topic-aware methods (`2022-01`–`2022-08`, `N = 9,687`) on `NDCG@10/30/50` (`A`), `MRR@10/50` (`B`), and `Recall@5/10/50` (`C`), clearly showing every rank-weighted gain and the `@50` tail trade-off without broken axes (Global PageRank values are noted below the panels and in Table 1).

### 5.2 Method Component Breakdown (Ablation Study)

#### Table 2: Step-by-Step Graph Component Ablation (`test_main`, `N = 9,687`)

| Variant / Design Choice | NDCG@10 | NDCG@30 | NDCG@50 | Recall@50 | MRR@50 | Step $\Delta$ NDCG@10 | Holm $p$ |
|---|---:|---:|---:|---:|---:|---|---:|
| **Base Unweighted Graph PPR** ($d = 0.5$, tag-only) | `0.1977` | `0.2174` | `0.2239` | `0.4037` | `0.1808` | — | — |
| **`+` Temporal, Specific & Answered-Only `Tag → Question`** | `0.2274` | `0.2481` | `0.2555` | `0.4387` | `0.2126` | **`+0.0297`** (`[+0.0255, +0.0338]`) | `0.0004` |
| **`+` Undecayed Quality `Question → User`, $\kappa_0$ & Uniform Seed** | `0.2414` | `0.2626` | `0.2698` | `0.4511` | `0.2275` | **`+0.0141`** (`[+0.0117, +0.0161]`) | `0.0004` |
| **`+` Competition `User → User` ($\eta = 0.05$, diagnostic)** | `0.2419` | `0.2627` | `0.2702` | **`0.4518`** | `0.2278` | `+0.0004` (`[+0.0002, +0.0007]`) | `0.0019` |
| **`+` BM25 Similar-Question Seeds ($\gamma = 0.1$, Final Model)** | **`0.2497`** | **`0.2673`** | **`0.2748`** | `0.4438` | **`0.2355`** | **`+0.0078`** *(+$0.0082$ w/o $P_{UU}$)* | `0.0004` |

**Key Findings from Table 2:**
- **Fixing `Tag → Question` Delivers the Largest Gain (`+0.0297` NDCG@10, `+0.0350` Recall@50):** Restricting `Tag → Question` transitions to answered questions weighted by $\exp(-\Delta t / \tau) / |\mathrm{tags}(q)|$ turns an underperforming unweighted walk (`0.1977`) into `0.2274` while slashing Top-1% load concentration to `0.6538`.
- **Decoupled Quality + Stationary $\kappa_0$ + Uniform Seed Matches Bayesian `E_prod` Purely via Walks (`+0.0141` NDCG@10, `+0.0124` Recall@50):** Keeping intrinsic answer quality undecayed on $P_{QU}$ with $\kappa_0 = 1.0 \cdot \mathrm{median}(q)$ preserves discrimination between 0-vote and accepted answers, and setting `tag_seed_idf_alpha = 0.0` eliminates double-IDF over-penalization (`+0.0103` on validation tuning over $\alpha = 1.0$), bringing pure tag-seeded PPR (`0.2414` NDCG@10, `0.4511` Recall@50) up to par with Bayesian User–Tag Quality (`0.2413`).
- **Validation Parsimony Rightly Drops Competition `User → User` ($\eta = 0.0$):** Although $\eta = 0.05$ yields a tiny `+0.0004` gain on test (`9,687` queries), on validation tuning (`5,378` queries) it failed the CI gate (`+0.00010`, CI `[-0.00040, +0.00064]`, $p = 0.706$) while slowing batch PPR by `~3×` (`40.06 ms` vs. `13.05 ms`/query on test). Dropping $\eta = 0.0$ keeps the final system fast and simple.
- **Secondary BM25 Question Seeds Sharpen Top-Rank Accuracy (`+0.0082` NDCG@10 & `+0.0079` MRR@50 over $\eta = 0$):** Injecting $\gamma = 0.1$ restart mass on the top-50 answered BM25 hits lifts NDCG@10 from `0.2414` to `0.2497` (`95% CI [+0.0066, +0.0100]`, $p = 0.0001$), `NDCG@30` to `0.2673`, and `NDCG@50` to `0.2748`, trading a small tail reduction in `Recall@50` (`0.4511 → 0.4438`) for substantially better top-rank expert precision.

---

## 6. Real Worked Example

To make the model's decisions concrete, consider a real test query from `2022-01` in [online_latency_and_explain.json](file:///home/webmining/project-web-mining/results/online_latency_and_explain.json):

- **Query:** Question `#70546468` (posted `2022-01-01`, tags `["tensorflow", "tensor"]`) — *"tensorflow: convert a list of tensor to ragged tensor with a fixed dim in a certain axis"*.
- **Top-1 Recommendation:** **User `#9657861`**, who actually posted the **Accepted Answer** (ground-truth relevance `2`), ranked #1 out of `23,182` candidates with total walk score `0.005757`:
  1. **`72.44%` (`0.004170`) — Direct Tag Expertise (`Tag → Question → User`, Hop 2):** Consistent high-quality recent answers across both `tensor` (`0.004615` unscaled tag contribution) and `tensorflow` (`0.003726`).
  2. **`24.18%` (`0.001392`) — Similar Retrieved Questions (`Question_ret → User`, Hop 1):** User `#9657861` previously answered 4 closely related BM25 hits with strong intrinsic quality $P_{QU} \in [0.677, 0.751]$, notably `#70419275` (*"Apply linear algebra to ragged tensor in tensorflow"*, `2021-12-20`, $P_{QU} = 0.677$) and `#70373342` (*"Error with tensorflow map_fn. Unable to specify output signature"*, `2021-12-16`, $P_{QU} = 0.728$).
  3. **`3.38%` (`0.000195`) — Multi-Hop Reinforcement ($k \ge 3$ hops):** Higher-order diffusion across related TensorFlow tags and co-answered questions.

![Worked Example Top-5 Attribution and Audit Trace for Question #70546468](results/figures/fig5_real_case_study.png)
**Figure 5:** Path-attribution analysis for test query `#70546468`: (`A`) how direct tag paths and BM25 entry seeds rank the Top-5 candidates out of `23,182` (widening Rank `#1`'s lead from `1.15×` to `1.53×` and surfacing specialist `#3` from tag rank `#58`), and (`B`) exact walk-evidence audit trace for Rank `#1` (User `#9657861`, true Accepted Answer).

This example illustrates why the graph-centric design works: tag transitions establish broad domain reliability (`72.4%`), BM25 entry seeds surface fine-grained specialization such as `ragged-tensors` (`24.2%`), and every score comes with a transparent path explanation.

---

## 7. Future Work

A related open problem is **User-to-Topic and Question Recommendation** — recommending new topics or unanswered questions for an expert to tackle next. In principle, the closed `Tag → Question → User → Tag` graph can seed Absorbing PPR on a user node $e_u$ ($x_{\text{topic}}(u) = (1 - d)\sum_{k=0}^{\infty} d^k (P^\top)^k e_u$) to surface related tags or candidate questions without changing the graph structure. However, matching a contributor to **exact** questions or fine-grained topics requires rich semantic understanding beyond tag co-occurrence and lexical BM25: it depends on high-quality neural embeddings and a dedicated semantic retrieval stack (alongside online or debiased evaluation due to historical exposure bias). Because building a full semantic retrieval pipeline lies outside our graph-centric link-analysis scope, we leave topic and question recommendation to future work.
