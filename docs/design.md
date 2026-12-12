# Design: Stack Overflow Expert and Topic Discovery

**Course Scope:** Web Mining — Link Analysis  
**Objective:** Redesign the entire method around a **pure Graph-First** paradigm that is lean and free of over-engineering, where **graph structure, edge semantics, and graph walk algorithms** are the sole core engine producing expert ranking scores. Text-processing components (such as BM25) act strictly as a **secondary entry signal** that opens initial paths into the random walk.

---

## 1. Motivation for Redesign & Diagnostics from the Prior Version (v3)

Based on the v3 experimental results (from the prior `final_report.md` and `ablations_test_main.md` diagnostics) on the `so_bq` dataset (`9,687` test queries), the previous architecture exposed three major issues that made it difficult to explain from a Link Analysis perspective:

1. **The graph was not the centerpiece — the flat `B3` table carried most of the accuracy:**
   - The flat User–Tag table `B3` (`E_prod` with Bayesian shrinkage) achieved `0.2413` NDCG@10 (dropping sharply to `0.2102`, `-0.0311`, when removing shrinkage down to `E_sum`), whereas the standalone graph model `B4w` achieved only `0.2137` (worse than pure activity `B2 = 0.2145`), and `B6_ppr_text` reached only `0.2215`.
   - Segment breakdown analysis showed that `B4w` actually **outperformed `B3` by more than `2×`** on `few_history` queries (`0.0392` vs. `0.0188`) and won on `moderate_history` (`0.0926` vs. `0.0785`), yet trailed heavily on `many_history` (`0.3984` vs. `0.4662`, `48.4%` of queries) because row normalization on the graph lacked sufficient shrinkage/quality signal retention.
   - To reach `0.2537`, v3 had to linearly fuse `0.5 B3 + 0.5 PPR` via `log1p + median + z-score` normalization, stacked with Dense Embeddings (`granite-embedding-english-r2`), Hybrid RRF, `TextSim`, and LightGBM LambdaRank (`B7`). Layering so many modules obscured the true contribution of the graph itself.
2. **Three flaws in the previous graph construction ([`src/so_expert_rec/graph/builder.py`](../src/so_expert_rec/graph/builder.py)):**
   - **Time-blind `Tag → Question` edges flooding into unanswered questions (`1 / |Q_t|`):** Questions from 2016 and questions from the prior week received identical transition probabilities, while `24.1%` of all questions globally (`42.3%` within the most recent `180` days) had zero answers and immediately caused uneven dead-end probability leaks across tags.
   - **Coupling time decay into the $\kappa$-leak (`median(q_tau)` collapsing toward `0`):** On `so_bq` (`2022-01`, $\tau=180\text{d}$), the global median $\mathrm{median}_{a \in S_M}(q_\tau) \approx 0.0046$ (since most historical answers are 2–5 years old). Once `T → Q` directs the walker into recent questions (where `84.1%` have only 1 answer with $q_\tau \in [0.18, 0.50]$), $\kappa = c \cdot 0.0046$ becomes $\sim 100\times$ too small, causing $P_{QU} = q_\tau / (q_\tau + \kappa) \approx 0.99$ for both 0-vote answers and outstanding accepted answers — completely neutralizing quality discrimination on `Q → U`.
   - **Missing on-topic `User → User` competition edges & double-penalizing Tag frequency:** The v3 ablation showed that `uniform_tag_weights` actually **improved standalone `B4w` by `+0.0068`** (`0.2137 → 0.2205`) because `P_TQ` already normalizes by tag scale; meanwhile, `Asker → Answerer` edges inside the walk graph added only `+0.0015` on `B4w` because `76.2%` of candidate experts in the pool never asked a question in the cluster (and when they did, it was often outside their main expertise).

### Simplification Principles (What to Keep vs. What to Cut)

| Component | Decision | Rationale |
|---|---|---|
| `so_bq` dataset, point-in-time snapshots $S_M$, fixed-horizon labels ($H_a=7\text{d}, H_v=30\text{d}$) | **Keep** | Clean, leakage-free, and `99.99%` vote-count verified |
| Shared candidate pool $\mathcal{C}_M$, metrics (`NDCG@10`, `MRR@10`, `Recall@K`), Bootstrap & Holm–Bonferroni | **Keep** | Guarantees fair, statistically rigorous comparisons |
| Sparse CSR infrastructure, per-snapshot BM25 index, Graph Explorer (`viz/`) | **Keep** | Lightweight, fast on CPU, clear graph interpretability |
| **Linear Fusion (`z-score`) with `B3`** (`B5`, `B6`) | **Cut** | Restores `B3` to its proper role as a **non-graph baseline** for direct comparison |
| **Dense Embeddings, Hybrid RRF, `TextSim`** | **Cut** | Outside Link Analysis scope; v3 experiments also showed BM25 matches Hybrid |
| **LightGBM LambdaRank (`B7`) & Availability features** | **Cut** | Over-engineering outside Link Analysis |

---

## 2. Problem Formulation & Data

### 2.1 Task Definition
Given a newly posted question $q^*$ at timestamp $t_0$ (represented strictly by its initial title, body text, and initial tag set from `PostHistory` types 1/2/3 in evaluation month $M$), using **only** the historical graph $G_M$ constructed from data strictly predating `< YYYY-MM-01 00:00 UTC`, rank all eligible candidates $u \in \mathcal{C}_M \setminus \{\text{asker}(q^*)\}$ by their likelihood of providing a **helpful answer**.

### 2.2 Labels, Dataset (`so_bq`), & Statistical Protocol Note
- **Domain:** Machine Learning / Deep Learning cluster on Stack Overflow (`2016-01-01` $\to$ `2022-09-25`: `346,016` questions, `342,855` answers, `1,441,254` votes, `15,222` tags, `116,055` eligible answerers, and `169,682` historical askers prior to `2022-01`).
- **Fixed-Horizon Graded Relevance Labels:**
  - Eligible answers: posted within $H_a = 7$ days after $q^*$, excluding self-answers and community-wiki posts.
  - Label score: counts only upvotes/downvotes cast within $H_v = 30$ days of the answer's creation time.
  - Relevance grade: `2` if accepted within $H_v$ days; `1` if label score $\ge 1$; `0` otherwise.
- **Shared Candidate Pool $\mathcal{C}_M$:** Every user who posted at least one eligible cluster answer within the preceding $W = 365$ days before month $M$ (excluding the asker).
- **Chronological Splits:**
  - **History:** `2016-01` .. `2021-06` (historical graph warm-up only).
  - **Validation (Tune):** `2021-07` .. `2021-10` (`5,378` usable queries) — hyperparameter selection.
  - **Validation (Check):** `2021-11` .. `2021-12` (`2,569` queries) — overfitting audit.
  - **Test (`2022-01` .. `2022-08-19`, `9,687` queries — Second-Touch Post-Redesign Evaluation):**
    > **Statistical Transparency Note:** Because the v4 redesign decisions were motivated by inspecting v3 experimental and ablation tables on `2022-01..2022-08`, this test split is no longer a strict single-touch frozen test and must be reported transparently as a **second-touch post-redesign evaluation** (with all v4 hyperparameters strictly frozen on `Validation` and evaluated once on `Test`). A fresh single-touch check can optionally be run on a later Stack Exchange 2024+ dump.

---

## 3. Core Idea & Heterogeneous Graph Architecture

### 3.1 Core Idea
> Given a new question $q^*$, extract its **tag set** $T(q^*)$ and quickly retrieve **similar historical questions** $Q_{\text{ret}}(q^*)$ via BM25. Place restart probability mass on nodes $T(q^*)$ and $Q_{\text{ret}}(q^*)$ in the historical graph $G_M$, run a **random walk** over edges that cleanly decouple **recency** from **answer quality (intrinsic quality + stationary absorbing leak)**, and rank **Users by their total accumulated walk probability**.

```mermaid
flowchart LR
    Qnew["New Question q* (tags and text)"] -- "(1 - gamma) Tag Seed" --> T["Tag Nodes (T)"]
    Qnew -- "gamma BM25 Top-K x Recency (secondary signal)" --> Qret["Retrieved Questions Q_ret in Q"]
    T -- "P_TQ: recent and tag-specific (answered Q only)" --> Q["Question Nodes (Q)"]
    Qret --> Q
    Q -- "P_QU: quality q(a; M) + stationary kappa_0 leak" --> U["User Nodes (U)"]
    Q -. "leak kappa_0" .-> Sink(("Absorbing Sink"))
    U -- "P_UT (1 - eta): time-decayed expertise q_tau" --> T
    U -- "P_UU (eta): Competition Loser to Winner" --> U
    U --> Rank["Rank Users by Walk Score x(u)"]
```

### 3.2 Node Sets of Graph $G_M = (V, E, W)$
Cleanly separate two graph constructions aligned with `data/processed/so_bq/` and their topological roles:

1. **Primary Heterogeneous Graph $G_M$ for Query-Seeded Walks (`M0`–`M4`):** contains $N = |T| + |Q_M| + |U_{\text{ans}}|$ nodes (plus an implicit absorbing sink $v_{\text{sink}}$ that requires no explicit storage):
   - **Tags ($T$):** Tags from `vocab.json` that appear prior to month $M$.
   - **Historical Questions ($Q_M$):** Questions posted strictly before month $M$.
   - **Answerer Users ($U_{\text{ans}}$):** The `116,055` users who have posted at least one eligible cluster answer (pre-indexed in `vocab.json`). *(Asker-only users with no answers have zero in-degree on both `P_QU` and `P_UU` and therefore can never be visited by any walk starting from `T` or `Q`.)*
2. **Full Global Interaction Graph $G_{UU}^{\text{full}}$ for Global Link Analysis Baselines (`L1`–`L2`):**
   - Built directly from `eval_queries.parquet` (`asker_id`) and `answers_index.parquet` (`owner_user_id`) over the **complete union of all askers and answerers prior to $M$** ($V_{UU} = U_{\text{ask}, M} \cup U_{\text{ans}, M}$, retaining all `169,682` askers rather than truncating `77.1%` via `vocab.json`), ensuring fair evaluation of global ExpertiseRank and HITS before projecting scores onto the active candidate pool $\mathcal{C}_M$.

### 3.3 Four Edge Types & Weight Design (Decoupling Time & Quality)

To prevent **double time decay** and prevent **$\kappa$-leak collapse over multi-year archives**, we define two separate point-in-time quantities for each historical answer $a$ posted at $t_a < t_M$ (using votes cast inside $[t_a, \min(t_a + H_v, t_M))$):

$$\mathrm{score}_M(a) = \#\mathrm{up}_M(a) - \#\mathrm{down}_M(a)$$

- **Undecayed intrinsic quality** (used on `Q → U` edges and stationary `κ₀`):
  $$q(a; M) = \varepsilon + \log\!\bigl(1 + \max(0, \mathrm{score}_M(a))\bigr) + \beta\,\mathbf{1}[\text{accepted before } t_M]$$
- **Time-decayed quality** (used on `U → T` and `U → U` edges):
  $$q_\tau(a; M) = q(a; M) \cdot \exp\!\left(-\frac{t_M - t_a}{\tau}\right)$$

*(Lightweight defaults: $\varepsilon = 0.5$, $\beta = 1.0$, $\tau = 180\text{ days}$; $\beta \in \{0.0, 1.0, 2.0\}$ is tuned on Validation because v3 ablations showed $\beta = 0$ can sometimes reduce noise.)*

From these quantities, four directed edge blocks form the sub-stochastic transition matrix $P$:

#### (1) `Tag → Question` ($P_{TQ}$) — Temporal, Tag-Specific, & Answered-Only
Let $Q_{t, M}^{\text{ans}} = \{q \in Q_{t, M} \mid A_M(q) \neq \emptyset\}$ denote historical questions with tag $t$ that have at least one eligible answer strictly before month $M$:

$$w(t \to q) = \frac{\exp\!\left(-\frac{t_M - t_q}{\tau}\right)}{|\mathrm{tags}(q)|} \cdot \mathbf{1}\bigl[q \in Q_{t, M}^{\text{ans}}\bigr], \qquad P_{TQ}(t, q) = \frac{w(t \to q)}{\sum_{q' \in Q_{t, M}^{\text{ans}}} w(t \to q')}$$

- **Link Analysis Contributions:**
  1. Steers the walker toward **recent** questions relative to $t_M$ (active experts) and questions **specific to tag $t$** ($1/|\mathrm{tags}(q)|$).
  2. **Eliminates dead-end leaks from unanswered questions:** In `so_bq`, the unanswered rate rises from `24.1%` (all-time) to `42.3%` in the recent `180`-day window. Restricting `T → Q` to $Q_{t, M}^{\text{ans}}$ (strictly point-in-time, checking only existence of an answer $< t_M$) prevents losing `42.3%` of recent walk probability mass unevenly across tags, while leaving *quality* filtering cleanly to `P_QU`.

#### (2) `Question → User` ($P_{QU}$) — Intrinsic Quality & Stationary Absorbing Leak ($\kappa_0$)
$$w(q \to u) = \sum_{a \in A_M(q, u)} q(a; M), \qquad P_{QU}(q, u) = \frac{w(q \to u)}{\sum_{u'} w(q \to u') + \kappa_0}$$
with **$\kappa_0 = c \cdot \mathrm{median}_{a \in S_M}\bigl(q(a; M)\bigr)$** ($c \ge 0$, stationary across archive lengths; on `so_bq`, $\mathrm{median}(q) \approx 1.0\text{–}1.5$ rather than $0.0046$).
- **Why this fix is decisive for H2:**
  - Because `84.1%` of recent questions have only **1 answer**, using $q_\tau$ with $\kappa = c \cdot \mathrm{median}(q_\tau) \approx 0.0046$ gives both a 0-vote unaccepted answer ($q_\tau \approx 0.30$) and a +20-vote accepted answer $P_{QU} \approx 0.99$, erasing quality differences.
  - With undecayed $q(a; M)$ and $\kappa_0 \approx 1.5$: a 0-vote single answer ($q = 0.5$) retains $0.5 / (0.5 + 1.5) = \mathbf{0.25}$ (**75% absorbed by Sink**), whereas a +10-vote accepted single answer ($q \approx 3.9$) retains $3.9 / (3.9 + 1.5) = \mathbf{0.72}$ (**~2.9× higher**). Thus answer quality operates consistently across all time periods without double time decay.

#### (3) `User → Tag` ($P_{UT}$) — Time-Decayed Expertise (Without Redundant IDF)
$$w(u \to t) = E_{\mathrm{sum}}(u, t) = \sum_{a \in A_M(u, t)} \frac{q_\tau(a; M)}{|\mathrm{tags}(q_a)|}, \qquad \tilde{P}_{UT}(u, t) = \frac{w(u \to t)}{\sum_{t'} w(u \to t')}$$
- **Why $\mathrm{IDF}_M(t)$ is not multiplied onto `P_UT`:** The v3 ablation (`uniform_tag_weights` lifting `B4w` by `+0.0068`) demonstrated that `P_TQ` row normalization (dividing by total question weight for tag $t$) already penalizes overly frequent tags once. Multiplying $\mathrm{IDF}_M(t)$ onto both seeds and `P_UT` triple-penalizes core tags (`pytorch`, `tensorflow`, `python`) and distorts multi-hop flow. *(Keeping `P_UT` directly on `snapshot.expertise.e_sum.T` reuses precomputed matrices cleanly; an IDF-weighted `P_UT` can be tested separately as an auxiliary ablation if desired.)*

#### (4) `User → User` ($P_{UU}$) — Topic-Preserving Competition Network (`Competition: Loser → Winner`)
Instead of using `Asker → Answerer` edges in the walk graph (where `76.2%` of candidate experts have `out_degree = 0` because they rarely ask questions, and when they do, the topic often differs), v4 uses **shared-question competition edges (`Loser → Winner`)**, a classic CQA Link Analysis mechanism (Liu et al., SIGIR 2011; Aslay et al.):
- On every historical question $q \in Q_M$ with $\ge 2$ distinct answerers, for every ordered pair $(u_{\text{lose}}, u_{\text{win}})$ where quality $q(a_{\text{win}}; M) > q(a_{\text{lose}}; M)$ (or $u_{\text{win}}$ was accepted before $t_M$ while $u_{\text{lose}}$ was not), add a directed edge $(u_{\text{lose}} \to u_{\text{win}})$ with time-decayed edge weight:
  $$\Delta w_q(u_{\text{lose}} \to u_{\text{win}}) = \bigl(q(a_{\text{win}}; M) - q(a_{\text{lose}}; M)\bigr) \cdot \exp\!\left(-\frac{t_M - t_q}{\tau}\right)$$
- **Three clear advantages over `Asker → Answerer` for query-seeded walks:**
  1. **Stays strictly on-topic (On-Topic Authority):** When the walker visits $u_{\text{lose}}$ (who answered a `pytorch`/`cuda` question), $P_{UU}$ routes probability toward $u_{\text{win}}$ — an expert who outperformed $u_{\text{lose}}$ **on that exact technical topic**.
  2. **100% `vocab.json` compatibility:** Both endpoints belong to $U_{\text{ans}}$, avoiding the `77.1%` truncation of asker-only accounts.
  3. **Clean controlled comparison:** `Asker → Answerer` is retained as a **diagnostic ablation baseline** against `Competition` (and serves as the full global graph for `L1`/`L2`).

**Single-parameter blending at User nodes ($\eta \in [0, 1]$):**
When user $u$ has outgoing edges to both Tags and Users:
$$P(u \to t) = (1 - \eta)\,\tilde{P}_{UT}(u, t), \qquad P(u \to u') = \eta\,\tilde{P}_{UU}(u, u')$$
*(If user $u$ has only one non-empty outgoing block, `1.0` of that user's outgoing mass goes to that block.)*

### 3.4 Block Transition Matrix
Ordering vertices as `[Tags, Questions, Users]`, the transition matrix $P \in \mathbb{R}^{N \times N}$ has sparse block CSR structure:

$$P = \begin{pmatrix}
0 & P_{TQ} & 0 \\
0 & 0 & P_{QU} \\
(1-\eta)\tilde{P}_{UT} & 0 & \eta\tilde{P}_{UU}
\end{pmatrix}$$

Every row of $P$ sums to $\le 1$ (strictly $< 1$ on questions with absorbing leak $\kappa_0$ or dangling nodes), guaranteeing strict convergence of the power series $(d P^\top)^k$.

### 3.5 Mini Worked Example
Suppose a new question $q^*$ carries the tag `pytorch`, and BM25 retrieves old question $Q_1$ (10 days old, tagged `pytorch` and `cuda`) alongside $Q_2$ (3 years old, 5 tags):
- **From $Q_1$ (Hop 1, with $\kappa_0 = 1.5$):** $Q_1$ has 2 answers: Alice ($q = 3.5$, Accepted) and Bob ($q = 0.5$, 0 votes).
  - $P_{QU}(Q_1 \to \text{Alice}) = 3.5 / (3.5 + 0.5 + 1.5) = \mathbf{0.636}$, $P_{QU}(Q_1 \to \text{Bob}) = 0.5 / 5.5 = \mathbf{0.091}$, and Sink absorption $= 1.5 / 5.5 = \mathbf{0.273}$.
  - If another recent question $Q_3$ has only **1 low-quality answer** by Dave ($q = 0.5$, 0 votes), Dave receives only $0.5 / (0.5 + 1.5) = \mathbf{0.25}$ (**75% absorbed**), instead of `0.99` under the old $\kappa$ bug.
- **From tag `pytorch` (Hop 2):** `pytorch` links to $Q_1$ ($w = 0.946 / 2 = 0.473$) and $Q_2$ ($w = 0.0023 / 5 = 0.00046$), while skipping unanswered questions.
  - $P_{TQ}(\text{pytorch} \to Q_1) \approx \mathbf{0.999}$, avoiding wasted probability on stale or unanswered questions.
- **Subsequent hops (Hop 2–3+):** From Bob, `P_UU` ($\eta$) routes weight directly to Alice (who outperformed Bob on $Q_1$); from Alice, the walker transitions with weight $1 - \eta$ to neighbor tag `cuda` to surface related cluster experts.

---

## 4. Query-to-Graph Seeding

Given a new question $q^*$, the restart vector $s(q^*) \in \mathbb{R}^{N}$ ($\sum_i s_i = 1$) is a convex combination of two graph entry points:

$$s(q^*) = (1 - \gamma)\, s_{\text{tag}}(q^*) + \gamma\, s_{\text{ret}}(q^*)$$

1. **Tag Entry ($s_{\text{tag}}$ — primary signal, with IDF exponent $\alpha \in \{0, 0.5, 1\}$):**
   $$s_{\text{tag}}(t) = \frac{\bigl(\mathrm{IDF}_M(t)\bigr)^{\alpha}}{\sum_{t' \in T(q^*) \cap T_M} \bigl(\mathrm{IDF}_M(t')\bigr)^{\alpha}} \quad \forall t \in T(q^*) \cap T_M$$
   *(Tags unseen before month $M$ receive weight `0`. Because `P_TQ` already normalizes by tag size, tuning $\alpha \in \{0, 0.5, 1\}$ on Validation controls exact tag-frequency penalization and avoids the v3 double-penalization artifact.)*
2. **Retrieved-Question Entry ($s_{\text{ret}}$ — secondary BM25 + recency signal):**
   Retrieve Top-$K$ **answered** historical questions $Q_{\text{ret}} \subset Q_M^{\text{ans}}$ using the point-in-time BM25 index at snapshot $S_M$ (over creation-time text: title + body + code identifiers / top-3 traceback lines). Because `P_QU` omits time decay, optional recency weighting ($\tau_r \in \{\tau, \infty\}$ selected on Validation) is applied once on retrieved question seeds:
   $$s_{\text{ret}}(q) = \frac{\mathrm{bm25}(q^*, q)\,\exp\!\left(-\frac{t_M - t_q}{\tau_r}\right)}{\sum_{q' \in Q_{\text{ret}}} \mathrm{bm25}(q^*, q')\,\exp\!\left(-\frac{t_M - t_{q'}}{\tau_r}\right)} \quad \forall q \in Q_{\text{ret}}$$
3. **Boundary Fallbacks:**
   - If $T(q^*) \cap T_M = \emptyset$ (all tags unseen): set $s(q^*) = s_{\text{ret}}(q^*)$.
   - If $Q_{\text{ret}} = \emptyset$ or $\gamma = 0$: set $s(q^*) = s_{\text{tag}}(q^*)$.

**Clear Separation of Roles:** BM25 never assigns scores directly to Users — it solely *identifies historical question nodes $Q$ at which to inject random-walk mass*.

---

## 5. Graph Walk & Link Analysis Algorithms

A major strength of this design is **direct head-to-head comparison of classical and modern Link Analysis algorithms on identical point-in-time snapshots**.

### 5.1 Group 1: Global Link Analysis (Query-Independent Baselines)
Executed on the complete `Asker → Answerer` interaction graph $G_{UU}^{\text{full}}$ ($V_{UU} = U_{\text{ask}, M} \cup U_{\text{ans}, M}$, edge weights $q_\tau(a; M)$) to measure global link structure prior to restricting scores to candidate pool $\mathcal{C}_M$:

1. **Global PageRank (`L1` — ExpertiseRank with Dangling-Node Teleportation):**
   Let $\mathcal{D} = \{u \in V_{UU} \mid \text{outdeg}(u) = 0\}$ denote dangling nodes (including most veteran experts who never ask questions). Include dangling-node teleportation to preserve stationary mass ($\|r\|_1 = 1$):
   $$r = (1 - d_{\text{pr}})\frac{\mathbf{1}}{|V_{UU}|} + d_{\text{pr}}\!\left(\tilde{P}_{UU}^{\text{full}\,\top} r + \frac{\mathbf{1}}{|V_{UU}|}\sum_{u \in \mathcal{D}} r_u\right)$$
2. **Normalized HITS (`L2` — Degree-Normalized Authority & Hub Scores Preventing TKC Collapse):**
   On Stack Overflow's sparse `Asker → Answerer` graph, raw HITS on $A_{UU}$ suffers severe **TKC (Tightly-Knit Community / hub-spike collapse)** — measured directly on `so_bq` (`2022-01`), the top-10 hubs/authorities absorb `99.32%` of $L_2^2$ norm while `90.0%` of candidates collapse to `< 10^{-6}`. We therefore apply symmetric degree normalization with log compression (analogous to SALSA / normalized HITS):
   $$\tilde{A}_{UU}(u, v) = \frac{\log\bigl(1 + A_{UU}(u, v)\bigr)}{\sqrt{d_{\text{out}}(u)\, d_{\text{in}}(v)}}$$
   $$a^{(k)} = \frac{\tilde{A}_{UU}^\top h^{(k-1)}}{\|\tilde{A}_{UU}^\top h^{(k-1)}\|_2}, \qquad h^{(k)} = \frac{\tilde{A}_{UU}\, a^{(k)}}{\|\tilde{A}_{UU}\, a^{(k)}\|_2}$$
   Candidates are ranked by Authority score $a$ *(raw HITS can also be logged as a diagnostic illustration of classic Web Mining TKC collapse)*.

*(Group `L1`/`L2` empirically demonstrates why global link analysis lacks topic personalization, motivating Group 2.)*

### 5.2 Group 2: Query-Seeded Graph Walks (Core Method)

Starting from $v^{(0)} = s(q^*)$, probability propagates at step $k$ via $v^{(k)} = P^\top v^{(k-1)}$. Each hop has a concrete semantic interpretation:

| Hop Depth | Main Paths Reaching Users | Expert-Finding Role |
|---|---|---|
| **Hop 1** | `Q_ret → U` | Experts who wrote high-quality answers to closely similar past questions |
| **Hop 2** | `T → Q → U` and `Q_ret → U → U` | Experts answering recent questions on query tags + winners outperforming Hop-1 responders |
| **Hop 3–4** | `Q_ret → U → T → Q → U`, `T → Q → U → U`, `T → Q → U → T → Q → U` | Experts across neighboring tags, related skill clusters, and higher-order authority flow |

Compare **3 walk algorithms** over the exact same matrix $P$ and restart vector $s(q^*)$:

#### Algorithm A: Absorbing Personalized PageRank (H-PPR — Primary)
$$x_{\text{PPR}} = (1 - d) \sum_{k=0}^{\infty} d^k (P^\top)^k s(q^*)$$
- Terminates when $\max_j \|d^k (P^\top)^k s_j\|_1 < 10^{-7}$ (typically converging in ~25–40 iterations).
- Applies geometric step damping $d^k$ ($d \in \{0.3, 0.5, 0.7, 0.85\}$).

#### Algorithm B: Heat-Kernel PageRank (HKPR)
$$x_{\text{HKPR}} = e^{-t} \sum_{k=0}^{\infty} \frac{t^k}{k!} (P^\top)^k s(q^*)$$
- Replaces geometric damping $d^k$ with Poisson kernel weights $\frac{e^{-t} t^k}{k!}$ parameterized by diffusion temperature $t \in \{1.5, 2.5, 3.5, 5.0\}$.
- Terminates when the Poisson tail mass $1 - e^{-t}\sum_{k=0}^{K} \frac{t^k}{k!} < 10^{-7}$ (requiring $\le 25$ steps for $t \le 5$).
- **Theoretical Motivation:** The Poisson distribution peaks around $k \approx t$, concentrating walk energy on natural path lengths `T → Q → U` ($k=2$) and `T → Q → U → U` ($k=3$) without steep early damping.

#### Algorithm C: Truncated $K$-Hop Walk ($K \in \{1, 2, 3, 4\}$)
$$x_{K\text{-hop}} = \sum_{k=1}^{K} d^k (P^\top)^k s(q^*)$$
- Directly measures the **performance curve vs. hop depth $K$**: testing whether deeper walks ($K \ge 3$) sharpen or dilute relevance across segments (`few_history` vs. `many_history`, rare vs. common tags).

### 5.3 Linearity, Sparse Block Structure & Runtime Performance (Exact for both $\eta = 0$ and $\eta > 0$)

All three algorithms take the form $x = f(P^\top)\, s(q^*)$, which is **strictly linear in $s(q^*)$**, unlocking three optimizations:

1. **Instant $\gamma$ Tuning (Offline):** Run walks once for $s_{\text{tag}}$ (producing $x_{\text{tag}}$) and once for $s_{\text{ret}}$ (producing $x_{\text{ret}}$), then linearly interpolate any $\gamma$ instantaneously:
   $$x(q^*) = (1 - \gamma)\, x_{\text{tag}}(q^*) + \gamma\, x_{\text{ret}}(q^*)$$
2. **Offline Block-Sparse Solver:**
   - When $\eta = 0$ (`P_UU = 0`): directly reuse `_ppr_3partite_block_chunk` (`~8×` faster than full-matrix multiplication).
   - When $\eta > 0$ (`P_UU ≠ 0`): iterate explicitly over the 3 split vectors $(t, q, u)$ (`q ← P_TQ^T t`, `u ← P_QU^T q + η P_UU^T u`, `t ← (1-η) P_UT^T u`) instead of materializing zero blocks in a single $(N \times N)$ CSR matrix.
3. **Low-Latency Online Serving (`< 100 ms` CPU, `< 4 GB` RAM):**
   - **For H-PPR (both $\eta = 0$ and $\eta > 0$):** Cache only the per-tag PPR vectors $X_T[t] = x_{\text{PPR}}(e_t)[\mathcal{C}_M]$ (`|T| × |pool|`, never requiring a `20+ GB` `|U| × |pool|` cache). Given retrieved-question seed mass $q_{\text{seed}}$, let $u_0 = P_{QU}^\top q_{\text{seed}}$ and run the lightweight inner $\tilde{P}_{UU}$ loop (converging below $10^{-8}$ in ~8–10 sparse SpMVs since $d\eta \le 0.255$, costing `< 1 ms` per query):
     $$z_u = \sum_{m=0}^{M_{\max}} (d\,\eta\,\tilde{P}_{UU}^\top)^m u_0, \qquad x_q[\mathcal{C}_M] = d(1 - d)\, z_u[\mathcal{C}_M] + d^2 (1 - \eta)\,\bigl(\tilde{P}_{UT}^\top z_u\bigr)^\top X_T$$
     *(When $\eta = 0$, $z_u = u_0$ and the expression reduces identically to `compose_online_ppr` in [`src/so_expert_rec/graph/ppr.py`](../src/so_expert_rec/graph/ppr.py).)*
   - **For HKPR & Truncated $K$-Hop:** Because Poisson weights $\frac{e^{-t} t^k}{k!}$ are not shift-invariant across hops, $x_q$ cannot be composed from $X_T$ like PPR. Instead, for single-query online serving ($B = 1$), executing single-vector sparse SpMV steps directly for `K ≤ 4` hops ($K$-hop) or `~15–20` steps (HKPR) takes `< 20 ms`/query on CPU.

---

## 6. Direct Path-Based Explainability

Without black-box gradient-boosted trees (`LightGBM`) or nonlinear rank/z-score fusion, every recommended user's score $x(u)$ decomposes **100% exactly (component sum equals $x(u)$)** across distinct random-walk path families:

$$x(u) = \underbrace{\gamma\, x_{\text{ret}}^{(1)}(u)}_{\text{Similar Questions (Hop 1: } Q_{\text{ret}} \to U\text{)}} + \underbrace{(1 - \gamma)\, x_{\text{tag}}^{(2)}(u)}_{\text{Direct Tags (Hop 2: } T \to Q \to U\text{)}} + \underbrace{\gamma\, x_{\text{ret}}^{(2)}(u)}_{\text{Hop-2 Authority (} Q_{\text{ret}} \to U \to U\text{)}} + \underbrace{x_{\text{higher}}^{(k \ge 3)}(u)}_{\text{Multi-Hop Diffusion (Hop } k \ge 3\text{)}}$$

*(Note: at $k = 0$, seeds sit strictly on $T$ and $Q$ so $x^{(0)}(u) = 0$; when $\eta = 0$, the Hop-2 term $x_{\text{ret}}^{(2)}(u) \equiv 0$, cleanly reducing the exact decomposition to 3 components.)*

**Illustrative User-Facing Explanation Format (Demo / Report):**
> **Recommended Expert: User #48291** (total walk score $x = 0.0412$)
> - **44% from Similar Questions (Hop 1 — `Q_ret → U`):** Provided a top answer to similar question *#71042188* (`score=12`, Accepted, 24 days ago).
> - **38% from Tags `pytorch`, `cuda` (Hop 2 — `T → Q → U`):** Answered 6 recent high-quality questions across the same query tags.
> - **6% from Direct Peer Authority (Hop 2 — `Q_ret → U → U`):** Outperformed Hop-1 responders on shared past questions.
> - **12% from Multi-Hop Diffusion (Hop 3+):** Active across closely related tags `tensorrt`, `onnx` and neighboring cluster questions.

---

## 7. Experiment Plan, Hypotheses, & Ablations

### 7.1 Four Pure Link-Analysis Hypotheses (Each Isolating EXACTLY ONE Variable)
Evaluated on Validation (`2021-07..12`) and verified on Test (`2022-01..2022-08`, `N = 9,687`, disclosed transparently as a *second-touch evaluation*) using 1,000-resample Paired Bootstrap 95% CIs + 10,000-trial Paired Randomization Tests + Holm–Bonferroni correction ($\alpha = 0.05$):

| ID | Hypothesis | Controlled Comparison | Sole Difference |
|---|---|---|---|
| **H1** | Temporal, tag-specific, and answered-only `T → Q` edges substantially improve random walks | `M1` vs. `M0` | New `P_TQ` ($e^{-\Delta t/\tau}/|\mathrm{tags}(q)|$ over $Q_t^{\text{ans}}$) vs. uniform $1/|Q_t|$ |
| **H2** | Intrinsic quality `q(a; M)` on `Q → U` with stationary leak $\kappa_0$ improves ranking accuracy | `M2` vs. `M1` | Undecayed $q(a; M)$ + $\kappa_0$ (plus `P_UT` $q_\tau$) vs. unweighted edges, $\kappa_0 = 0$ |
| **H3** | Topic-preserving `U → U` competition edges (`Loser → Winner`) improve authority propagation | `M3` vs. `M2` | Adding `P_UU` ($\eta > 0$) over the exact same `P_TQ`, `P_QU`, `P_UT` |
| **H4** | Secondary BM25 entry seeds (`Q_ret`) clearly outperform tag-only restarts | `M4` vs. `M3` | Injecting `Q_ret` seeds ($\gamma > 0$) onto the same `M3` graph |

*Key Reference Diagnostics (Reported Neutrally Without Pre-Assuming Outcomes):*
- **`M4` (pure graph) vs. `B3` (Bayesian `E_prod` flat table):** Compare both accuracy (`NDCG@10`, `MRR@10`) overall and across history segments (`few_history`, `moderate_history`, `many_history`) alongside load balance (`Top-1% Share`, `Gini`). If `B3` remains competitive on `many_history` due to Bayesian volume shrinkage while `M4` excels on lower-history contributors and cuts overload concentration, report this trade-off transparently from a Link Analysis perspective.
- **`M4` vs. `L1/L2` (Global ExpertiseRank / Normalized HITS):** Quantify the value of query personalization.
- **Auxiliary Edge Diagnostics for H3 & Edge Design:** Compare `Competition (Loser → Winner)` vs. `Asker → Answerer` on `P_UU`, `P_UT` without IDF vs. with IDF, and `P_QU` using undecayed $\kappa_0$ vs. legacy decayed $\kappa$ (`median(q_tau)`).

### 7.2 Complete System Comparison Matrix

| Group | ID | Description | Purpose |
|---|---|---|---|
| **Non-Graph Baselines** | `B2` | Recency-decayed Tag Activity ($n_\tau$) | Pure frequency baseline |
| | `B3` | Bayesian User–Tag Quality (`E_prod`) | Strongest flat non-graph baseline |
| **Global Link Analysis** | `L1` | Global PageRank on $G_{UU}^{\text{full}}$ (with dangling teleport) | Global ExpertiseRank |
| | `L2` | Normalized HITS Authority on $G_{UU}^{\text{full}}$ *(+ raw HITS diagnostic)* | Global Hub/Authority & TKC demonstration |
| **Graph Construction Ladder** | `M0` | Unweighted Hetero-PPR (`T→Q→U→T`, $\kappa_0=0$, tags only) | Pure unweighted graph topology |
| | `M1` | `M0` + Temporal & Specific `T → Q` on $Q_t^{\text{ans}}$ | Isolates `T → Q` edge design (H1) |
| | `M2` | `M1` + Intrinsic $q(a;M)$ on `Q → U` & $\kappa_0$-leak + `P_UT` ($E_{\text{sum}}$) | Isolates edge quality + $\kappa_0$ (H2) |
| | `M3` | `M2` + Competition `U → U` (`Loser → Winner`, $\eta > 0$) | Isolates `U → U` contribution (H3) |
| **Secondary Entry Signal** | `M4` | `M3` + BM25 Question-Seed ($\gamma > 0$) | Complete proposed walk system (H4) |
| **Walk Algorithm Study** | `M4-HKPR` | Heat-Kernel PageRank on the `M4` graph | Compares Poisson vs. geometric step decay |
| | `M4-Khop` | Truncated Walk ($K = 1, 2, 3, 4$) on the `M4` graph | Analyzes contribution by hop depth |

### 7.3 Lightweight Hyperparameter Grid (Tuned on Validation `2021-07..10`)
Keep search spaces small, interpretable, and governed by a parsimony rule (accepting a new parameter only if its 95% Bootstrap CI excludes `0`):
- **Graph edges (`M1`–`M3`):** $\tau \in \{90, 180, 365\}$ days; $\beta \in \{0.0, 1.0, 2.0\}$; $c \in \{0.5, 1.0, 2.0, 4.0\}$ (multiplier for $\kappa_0 = c \cdot \mathrm{median}(q)$); $\eta \in \{0.0, 0.05, 0.1, 0.2, 0.3\}$ (`U → U` blend weight).
- **Tag & BM25 seeding (`M4`):** tag seed IDF exponent $\alpha \in \{0.0, 0.5, 1.0\}$; $K \in \{20, 50, 100\}$ BM25 hits; question seed recency $\tau_r \in \{\tau, \infty\}$; $\gamma \in \{0.1, 0.2, 0.3, 0.4, 0.5\}$.
- **Walk algorithms:** PPR $d \in \{0.3, 0.5, 0.7, 0.85\}$; HKPR $t \in \{1.5, 2.5, 3.5, 5.0\}$.

### 7.4 Supporting Analyses for the Report
1. **User History Segment Breakdown (`cold_start`, `few_history`, `moderate_history`, `many_history`):** Clearly characterize where graph propagation shines (`few_history`, `moderate_history`) versus where flat Bayesian shrinkage helps (`many_history`).
2. **Load Concentration:** Compare `Top-1% Slot Share` and `Gini` between `B3` and `M4` (demonstrating fairer load distribution and reduced veteran overload).
3. **Walk Depth Analysis ($K=1..4$ & Hop Attribution):** Probability mass by hop depth and direct comparison of `M4-PPR` vs. `M4-HKPR`.
4. **Runtime & Latency:** Monthly snapshot build timing and online single-query latency (`p50`, `p95`), verifying exact equivalence (`max_abs_diff < 1e-9`) between online composition `z_u + X_T` and batched PPR.

---

## 8. Implementation Plan on the Current Codebase

All precomputed artifacts in `data/processed/so_bq/` (`qt_matrix`, `question_days`, `cumulative_votes.npz`, `answer_tag_weights.npz`, `answers_index.parquet`, `eval_queries.parquet`, `vocab.json`) **already contain everything needed** to construct both the v4 graph and the full global interaction graph $G_{UU}^{\text{full}}$ for `L1/L2` without re-parsing XML or BigQuery exports.

*(Point-in-time technical note on `qt_matrix`: currently [`precompute.py`](../src/so_expert_rec/data/precompute.py) reads the `Tags` column from `questions.parquet` for historical questions because `PostHistory` was extracted starting `2021-07-01`. When building snapshots for `2021-08..2022-08`, rows corresponding to `eval_queries.parquet` can optionally be overridden with `initial_tags`, while `< 2021-07` serves as the standard archive baseline.)*

### Modules Kept Intact
- `src/so_expert_rec/data/` (extraction, cleaning, labeling, precomputation)
- `src/so_expert_rec/retrieval/bm25.py` (point-in-time BM25 indexing)
- `src/so_expert_rec/evaluation/metrics.py`, `significance.py`
- `src/so_expert_rec/viz/` (minor updates for optional `U → U` edges and 4-way path decomposition)

### Modules to Update / Add
1. [`src/so_expert_rec/graph/builder.py`](../src/so_expert_rec/graph/builder.py):
   - Add time-decayed `T → Q` weights via `question_days` ($e^{-\Delta t / \tau}$), specificity $1/|\mathrm{tags}(q)|$, and answered-only filtering $Q_t^{\text{ans}}$.
   - Support undecayed quality $q(a; M)$ on `Q → U` with stationary $\kappa_0 = c \cdot \mathrm{median}(q(a; M))$ (eliminating the `median(q_tau) ≈ 0.0046` collapse).
   - Support blending parameter $\eta$ between `P_UT` and `P_UU` (defaulting to `Competition: Loser → Winner`, with optional `Asker → Answerer` ablation).
2. [`src/so_expert_rec/graph/ppr.py`](../src/so_expert_rec/graph/ppr.py) *(with optional `walks.py` module)*:
   - Extend the block-iterative solver to support both $\eta = 0$ and $\eta > 0$ without multiplying zero blocks.
   - Update `compose_online_ppr` with the inner `z_u = sum (d η P_UU^T)^m u_0` loop for exact online inference when $\eta > 0$ using only the per-tag cache $X_T$.
   - Implement **Heat-Kernel PageRank (`hkpr_batch`)**, **Truncated $K$-Hop Walk (`khop_batch`)**, **Global PageRank with dangling teleportation (`global_pagerank`)**, and **Normalized HITS (`hits_scores`)**.
   - Implement exact 4-component path attribution for Path-Based Explainability (Section 6).
3. [`src/so_expert_rec/features/snapshot.py`](../src/so_expert_rec/features/snapshot.py):
   - Add builders for `question_user_qraw` (undecayed $q(a; M)$), `competition_uu_adj` (`Loser → Winner` over multi-answer questions in $S_M$), and `full_asker_answerer_graph` (over full `U_ask ∪ U_ans` for `L1`/`L2`, untruncated by `vocab.json`).
   - Update stage cache keys in [`src/so_expert_rec/config.py`](../src/so_expert_rec/config.py) to cover v4 graph hyperparameters (`tq_temporal`, `qu_undecayed`, `uu_mode`, `eta`).
4. `configs/link_analysis_v4.yaml` & benchmark runner (`scripts/run_link_analysis_v4.py`):
   - Execute the full ladder `B2, B3, L1, L2, M0..M4, M4-HKPR, M4-Khop` across validation and test splits, exporting Markdown/CSV tables and report figures.
