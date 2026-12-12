# Thiết kế v4: Tìm kiếm Chuyên gia Stack Overflow lấy Đồ thị làm Trung tâm (Graph-Centric Link Analysis)

**Phạm vi môn học:** Web Mining — Link Analysis  
**Mục tiêu:** Thiết kế lại toàn bộ phương pháp theo hướng **thuần đồ thị (Graph-First)**, tinh gọn, không over-engineering, trong đó **cấu trúc đồ thị, dữ kiện trên cạnh và thuật toán duyệt/walk** là trung tâm duy nhất tạo ra điểm xếp hạng chuyên gia. Các thành phần xử lý văn bản (như BM25) chỉ đóng vai trò **tín hiệu phụ (secondary signal)** tạo cửa vào cho quá trình duyệt.

---

## 1. Động lực Tái thiết kế & Chẩn đoán Phiên bản cũ (v3)

Dựa trên kết quả thực nghiệm phiên bản v3 ([`docs/final_report.md`](final_report.md) và [`ablations_test_main.md`](../reports/so_bq/tables/analyses_test_main/ablations_test_main.md)) trên tập dữ liệu `so_bq` (`9,687` truy vấn test), hệ thống cũ bộc lộ 3 vấn đề khiến khó giải thích dưới góc độ Link Analysis:

1. **Đồ thị không phải trung tâm — bảng phẳng `B3` mới gánh điểm chính:**
   - Bảng User–Tag phẳng `B3` (`E_prod`, có Bayesian shrinkage) đạt `0.2413` NDCG@10 (nhưng khi bỏ shrinkage về `E_sum` thì rơi mạnh xuống `0.2102`, giảm `-0.0311`), trong khi đồ thị đứng độc lập `B4w` chỉ đạt `0.2137` (thua cả hoạt động thuần `B2 = 0.2145`), và `B6_ppr_text` chỉ đạt `0.2215`.
   - Phân tích phân khúc cho thấy `B4w` thực ra **thắng gấp đôi `B3`** ở nhóm ít lịch sử `few_history` (`0.0392` vs. `0.0188`) và thắng ở `moderate_history` (`0.0926` vs. `0.0785`), nhưng thua đậm ở nhóm `many_history` (`0.3984` vs. `0.4662`, chiếm `48.4%` truy vấn) do chuẩn hóa bậc hàng trên đồ thị không có cơ chế co cụm/giữ tín hiệu chất lượng đủ mạnh.
   - Để đạt `0.2537`, v3 phải cộng tuyến tính `0.5 B3 + 0.5 PPR` qua chuẩn hóa `log1p + median + z-score`, kèm theo Dense Embeddings (`granite-embedding-english-r2`), Hybrid RRF, `TextSim`, và LightGBM LambdaRank (`B7`). Việc lồng ghép quá nhiều lớp khiến đóng góp riêng của đồ thị bị lu mờ.
2. **Ba lỗ hổng trong cách dựng đồ thị cũ ([`src/so_expert_rec/graph/builder.py`](../src/so_expert_rec/graph/builder.py)):**
   - **Cạnh `Tag → Question` mù thời gian & tràn vào câu hỏi chưa có trả lời (`1 / |Q_t|`):** Câu hỏi từ năm 2016 và câu hỏi tuần trước nhận xác suất chuyển bằng nhau, đồng thời `24.1%` câu hỏi toàn cục (`42.3%` trong 180 ngày gần nhất) chưa hề có câu trả lời và lập tức tạo rò rỉ chết (dead-end leak) không đồng đều giữa các tag.
   - **Trộn lẫn suy giảm thời gian vào $\kappa$-leak (`median(q_tau)` trôi về `0`):** Trên `so_bq` (`2022-01`, $\tau=180\text{d}$), trung vị toàn cục $\mathrm{median}_{a \in S_M}(q_\tau) \approx 0.0046$ (vì phần lớn câu trả lời đã cũ 2–5 năm). Nếu `T → Q` đã đưa walker vào câu hỏi mới (nơi `84.1%` câu hỏi chỉ có 1 câu trả lời với $q_\tau \in [0.18, 0.50]$), thì $\kappa = c \cdot 0.0046$ trở nên quá nhỏ ($\sim 100\times$), làm $P_{QU} = q_\tau / (q_\tau + \kappa) \approx 0.99$ cho cả câu trả lời 0 vote lẫn câu trả lời xuất sắc — vô hiệu hóa hoàn toàn tín hiệu chất lượng ở cạnh `Q → U`.
   - **Thiếu cạnh cạnh tranh chuyên môn `User → User` giữ đúng chủ đề & phạt lặp tần suất Tag:** Ablation v3 cho thấy `uniform_tag_weights` thực ra giúp `B4w` độc lập **tăng `+0.0068`** (`0.2137 → 0.2205`) vì `P_TQ` đã chuẩn hóa theo quy mô tag; trong khi cạnh `Asker → Answerer` trong đồ thị walk chỉ tăng `+0.0015` trên `B4w` vì `76.2%` chuyên gia trong pool không đặt câu hỏi trong cụm (và khi có đặt câu hỏi, thường là ngoài chuyên môn).

### Nguyên tắc Tinh gọn (Giữ gì — Cắt gì)

| Thành phần | Quyết định | Lý do |
|---|---|---|
| Dữ liệu `so_bq`, point-in-time snapshots $S_M$, nhãn fixed-horizon ($H_a=7\text{d}, H_v=30\text{d}$) | **Giữ nguyên** | Đã sạch, không rò rỉ thời gian (leakage-free), xác thực `99.99%` điểm vote |
| Shared candidate pool $\mathcal{C}_M$, metrics (NDCG@10, MRR@10, Recall@K), Bootstrap & Holm–Bonferroni | **Giữ nguyên** | Đảm bảo so sánh công bằng, chặt chẽ về mặt thống kê |
| Hạ tầng CSR sparse, BM25 per-snapshot, Interactive Graph Explorer (`viz/`) | **Giữ nguyên** | Nhẹ, nhanh trên CPU, trực quan hóa đồ thị tốt |
| **Linear Fusion (`z-score`) với `B3`** (`B5`, `B6`) | **Cắt bỏ** | `B3` quay về đúng vai trò **non-graph baseline** để đối chiếu trực tiếp với đồ thị thuần |
| **Dense Embeddings, Hybrid RRF, `TextSim`** | **Cắt bỏ** | Không thuộc trọng tâm Link Analysis; thực nghiệm v3 cũng cho thấy BM25 ngang ngửa Hybrid |
| **LightGBM LambdaRank (`B7`) & Availability features** | **Cắt bỏ** | Over-engineering ngoài phạm vi Link Analysis |

---

## 2. Phát biểu Bài toán & Dữ liệu

### 2.1 Bài toán
Cho một câu hỏi mới $q^*$ đăng tại thời điểm $t_0$ (gồm tiêu đề, nội dung và tập tag ban đầu từ `PostHistory` loại 1/2/3 thuộc tháng $M$). Sử dụng **duy nhất** đồ thị lịch sử $G_M$ xây dựng từ dữ liệu có mốc thời gian chặt `< YYYY-MM-01 00:00 UTC`, hãy xếp hạng tập ứng viên hợp lệ $u \in \mathcal{C}_M \setminus \{\text{asker}(q^*)\}$ theo khả năng đưa ra **câu trả lời hữu ích**.

### 2.2 Nhãn, Tập dữ liệu (`so_bq`) & Lưu ý Quy trình Thống kê
- **Miền dữ liệu:** Cụm Machine Learning / Deep Learning trên Stack Overflow (`2016-01-01` → `2022-09-25`, `346,016` câu hỏi, `342,855` câu trả lời, `1,441,254` lượt vote, `15,222` tag, `116,055` người trả lời hợp lệ, `169,682` người đặt câu hỏi trước `2022-01`).
- **Nhãn cố định theo khung thời gian (Fixed-Horizon Graded Relevance):**
  - Câu trả lời hợp lệ: đăng trong vòng $H_a = 7$ ngày sau $q^*$, không tự trả lời, không community wiki.
  - Điểm nhãn: chỉ tính upvote/downvote trong vòng $H_v = 30$ ngày kể từ lúc trả lời.
  - Mức độ liên quan: `2` nếu được Accept trong $H_v$ ngày; `1` nếu điểm nhãn $\ge 1$; `0` trong các trường hợp còn lại.
- **Tập ứng viên chung $\mathcal{C}_M$:** Mọi user có ít nhất 1 câu trả lời trong cụm trong vòng $W = 365$ ngày trước thời điểm $M$ (trừ người đặt câu hỏi).
- **Phân chia theo thời gian (Chronological Splits):**
  - **History:** `2016-01` .. `2021-06` (chỉ dùng dựng đồ thị lịch sử).
  - **Validation (Tune):** `2021-07` .. `2021-10` (`5,378` truy vấn hữu ích) — chọn siêu tham số.
  - **Validation (Check):** `2021-11` .. `2021-12` (`2,569` truy vấn) — kiểm tra quá khớp.
  - **Test (`2022-01` .. `2022-08-19`, `9,687` truy vấn — Second-Touch Post-Redesign Evaluation):**
    > **Ghi chú minh bạch thống kê:** Vì các quyết định tái thiết kế v4 được hình thành sau khi phân tích kết quả và bảng ablation của v3 trên tập `2022-01..2022-08`, tập này **không còn là single-touch frozen test tuyệt đối** mà phải được báo cáo rõ là **đánh giá lặp lần hai sau tái thiết kế (second-touch evaluation)** (với toàn bộ siêu tham số v4 vẫn được cố định hoàn toàn trên `Validation` và chỉ chạy đúng một lần trên `Test`). Nếu cần kiểm định single-touch hoàn toàn mới, có thể bổ sung đánh giá trên bản dump Stack Exchange 2024+.

---

## 3. Ý tưởng Cốt lõi & Kiến trúc Đồ thị Dị thể

### 3.1 Ý tưởng trung tâm
> Từ câu hỏi mới $q^*$, trích xuất **tập Tag** $T(q^*)$ và truy xuất nhanh **các câu hỏi cũ liên quan** $Q_{\text{ret}}(q^*)$ bằng BM25. Đặt xác suất khởi đầu lên các đỉnh $T(q^*)$ và $Q_{\text{ret}}(q^*)$ trong đồ thị lịch sử $G_M$, tiến hành **duyệt (random walk)** theo các cạnh tách bạch rõ **thời gian (recency)** và **chất lượng câu trả lời (quality + absorbing leak)**, và xếp hạng các **User theo tổng xác suất liên kết nhận được**.

```mermaid
flowchart LR
    Qnew["Câu hỏi mới q* (tags + text)"] -- "(1 - γ) Tag Seed" --> T["Đỉnh Tag (T)"]
    Qnew -- "γ · BM25 Top-K × Recency (signal phụ)" --> Qret["Đỉnh Câu hỏi liên quan Q_ret ⊂ Q"]
    T -- "P_TQ: mới + đặc thù (chỉ Q đã trả lời)" --> Q["Đỉnh Câu hỏi (Q)"]
    Qret --> Q
    Q -- "P_QU: chất lượng q(a;M) + κ₀-leak" --> U["Đỉnh User (U)"]
    Q -. "rò rỉ κ₀" .-> Sink(("Absorbing Sink"))
    U -- "P_UT (1 - η): chuyên môn suy giảm q_τ" --> T
    U -- "P_UU (η): Competition Loser → Winner" --> U
    U --> Rank["Xếp hạng User theo điểm duyệt x(u)"]
```

### 3.2 Tập đỉnh của Đồ thị $G_M = (V, E, W)$
Tách bạch rõ hai đồ thị theo đúng cấu trúc dữ liệu `data/processed/so_bq/` và ý nghĩa tô-pô:

1. **Đồ thị Dị thể chính $G_M$ cho Query-Seeded Walks (`M0`–`M4`):** gồm $N = |T| + |Q_M| + |U_{\text{ans}}|$ đỉnh (cùng đỉnh hấp thụ ảo $v_{\text{sink}}$ không cần lưu tường minh):
   - **Tags ($T$):** Các tag trong `vocab.json` xuất hiện trước thời điểm $M$.
   - **Historical Questions ($Q_M$):** Các câu hỏi đăng trước thời điểm $M$.
   - **Answerer Users ($U_{\text{ans}}$):** Tập `116,055` người dùng từng có câu trả lời hợp lệ trong cụm (đã đánh chỉ mục sẵn trong `vocab.json`). *(Người chỉ đặt câu hỏi chưa từng trả lời có bậc vào bằng `0` trên cả `P_QU` lẫn `P_UU` nên không thể được bất kỳ bước duyệt nào từ `T` hoặc `Q` ghé thăm.)*
2. **Đồ thị Tương tác Toàn cục $G_{UU}^{\text{full}}$ cho Global Link Analysis Baselines (`L1`–`L2`):**
   - Xây dựng trực tiếp từ `eval_queries.parquet` (`asker_id`) và `answers_index.parquet` (`owner_user_id`) trên **hợp đầy đủ của mọi người hỏi và người trả lời trước $M$** ($V_{UU} = U_{\text{ask}, M} \cup U_{\text{ans}, M}$, giữ trọn `169,682` người hỏi thay vì cắt mất `77.1%` như `vocab.json`), để đánh giá công bằng các thuật toán ExpertiseRank và HITS toàn cục trước khi chiếu điểm lên tập ứng viên $\mathcal{C}_M$.

### 3.3 Thiết kế 4 Loại Cạnh & Trọng số (Tách bạch Thời gian và Chất lượng)

Để tránh lỗi **suy giảm thời gian hai lần (double time-decay)** và lỗi **$\kappa$-leak bị vô hiệu hóa khi kho lưu trữ kéo dài nhiều năm**, định nghĩa hai đại lượng point-in-time riêng biệt cho mỗi câu trả lời lịch sử $a$ đăng tại $t_a < t_M$ (tính từ vote trong $[t_a, \min(t_a + H_v, t_M))$):

$$\mathrm{score}_M(a) = \#\mathrm{up}_M(a) - \#\mathrm{down}_M(a)$$

- **Chất lượng nội tại không suy giảm thời gian** (dùng cho cạnh `Q → U` và `κ₀` dừng theo thời gian):
  $$q(a; M) = \varepsilon + \log\!\bigl(1 + \max(0, \mathrm{score}_M(a))\bigr) + \beta\,\mathbf{1}[\text{accepted trước } t_M]$$
- **Chất lượng suy giảm theo thời gian** (dùng cho cạnh `U → T` và `U → U`):
  $$q_\tau(a; M) = q(a; M) \cdot \exp\!\left(-\frac{t_M - t_a}{\tau}\right)$$

*(Mặc định gọn nhẹ: $\varepsilon = 0.5$, $\beta = 1.0$, $\tau = 180\text{ ngày}$; tham số $\beta \in \{0.0, 1.0, 2.0\}$ được tinh chỉnh trên Validation vì ablation v3 cho thấy $\beta = 0$ đôi khi ít nhiễu hơn.)*

Từ đó xây dựng 4 khối cạnh có hướng tạo nên ma trận chuyển dưới-ngẫu nhiên (sub-stochastic) $P$:

#### (1) Cạnh `Tag → Question` ($P_{TQ}$) — Nhận biết Thời gian, Độ đặc thù & Chỉ câu hỏi đã có trả lời
Gọi $Q_{t, M}^{\text{ans}} = \{q \in Q_{t, M} \mid A_M(q) \neq \emptyset\}$ là tập các câu hỏi mang tag $t$ đã có ít nhất 1 câu trả lời hợp lệ trước thời điểm $M$:

$$w(t \to q) = \frac{\exp\!\left(-\frac{t_M - t_q}{\tau}\right)}{|\mathrm{tags}(q)|} \cdot \mathbf{1}\bigl[q \in Q_{t, M}^{\text{ans}}\bigr], \qquad P_{TQ}(t, q) = \frac{w(t \to q)}{\sum_{q' \in Q_{t, M}^{\text{ans}}} w(t \to q')}$$

- **Đóng góp Link Analysis:**
  1. Dẫn walker tập trung vào các câu hỏi **gần thời điểm $t_M$** (chuyên gia còn hoạt động) và **đặc thù cho tag $t$** ($1/|\mathrm{tags}(q)|$).
  2. **Loại bỏ rò rỉ dead-end từ câu hỏi chưa trả lời:** Trong `so_bq`, tỷ lệ câu hỏi chưa trả lời tăng từ `24.1%` (toàn thời gian) lên `42.3%` trong 180 ngày gần nhất. Chỉ dẫn `T → Q` tới $Q_{t, M}^{\text{ans}}$ (hoàn toàn point-in-time vì chỉ kiểm tra sự tồn tại của câu trả lời $< t_M$) giúp không làm mất `42.3%` khối lượng duyệt một cách lệch lạc giữa các tag, đồng thời vẫn giao toàn bộ việc lọc *chất lượng* câu trả lời cho `P_QU`.

#### (2) Cạnh `Question → User` ($P_{QU}$) — Chất lượng Nội tại & Absorbing Leak dừng ($\kappa_0$)
$$w(q \to u) = \sum_{a \in A_M(q, u)} q(a; M), \qquad P_{QU}(q, u) = \frac{w(q \to u)}{\sum_{u'} w(q \to u') + \kappa_0}$$
với **$\kappa_0 = c \cdot \mathrm{median}_{a \in S_M}\bigl(q(a; M)\bigr)$** ($c \ge 0$, độc lập với độ dài kho lịch sử; trên `so_bq`, $\mathrm{median}(q) \approx 1.0\text{–}1.5$ thay vì $0.0046$).
- **Vì sao sửa lỗi này có tính quyết định cho H2:**
  - Vì `84.1%` câu hỏi gần đây chỉ có **1 câu trả lời**, nếu dùng $q_\tau$ với $\kappa = c \cdot \mathrm{median}(q_\tau) \approx 0.0046$, cả câu trả lời 0 vote ($q_\tau \approx 0.30$) lẫn câu trả lời +20 vote Accepted đều nhận $P_{QU} \approx 0.99$, xóa sạch tín hiệu chất lượng.
  - Với $q(a; M)$ và $\kappa_0 \approx 1.5$: câu trả lời đơn lẻ 0 vote ($q = 0.5$) chỉ giữ lại $0.5 / (0.5 + 1.5) = \mathbf{0.25}$ (**75% bị hấp thụ vào Sink**), còn câu trả lời đơn lẻ +10 vote Accepted ($q \approx 3.9$) giữ lại $3.9 / (3.9 + 1.5) = \mathbf{0.72}$ (**gấp ~2.9×**). Nhờ vậy, chất lượng câu trả lời hoạt động nhất quán trên mọi thời điểm mà không bị suy giảm hai lần.

#### (3) Cạnh `User → Tag` ($P_{UT}$) — Chuyên môn Suy giảm Thời gian (Không nhân lặp IDF)
$$w(u \to t) = E_{\mathrm{sum}}(u, t) = \sum_{a \in A_M(u, t)} \frac{q_\tau(a; M)}{|\mathrm{tags}(q_a)|}, \qquad \tilde{P}_{UT}(u, t) = \frac{w(u \to t)}{\sum_{t'} w(u \to t')}$$
- **Lý do không nhân thêm $\mathrm{IDF}_M(t)$ trên `P_UT`:** Thực nghiệm ablation v3 (`uniform_tag_weights` tăng `B4w` `+0.0068`) chứng minh bản thân bước chuẩn hóa `P_TQ` (chia theo tổng trọng số câu hỏi của tag $t$) đã tự phạt các tag quá phổ biến một lần. Nhân thêm $\mathrm{IDF}_M(t)$ trên cả seed lẫn `P_UT` sẽ phạt gấp 3 lần các tag cốt lõi (`pytorch`, `tensorflow`, `python`) và bóp méo luồng duyệt đa bước. *(Giữ `P_UT` dùng trực tiếp `snapshot.expertise.e_sum.T` đã có sẵn; việc thêm IDF trên `P_UT` nếu muốn chỉ làm ablation phụ chứ không gộp vào mô hình chính.)*

#### (4) Cạnh `User → User` ($P_{UU}$) — Mạng Cạnh tranh Chuyên môn (`Competition: Loser → Winner`)
Thay vì dùng `Asker → Answerer` trong đồ thị walk (nơi `76.2%` chuyên gia trong pool có `out_degree = 0` vì ít đặt câu hỏi, và khi có đặt câu hỏi thường lệch chủ đề), v4 sử dụng **cạnh cạnh tranh cùng câu hỏi (`Loser → Winner`)** đặc trưng của Link Analysis trong CQA (Liu et al., SIGIR 2011; Aslay et al.):
- Trên mỗi câu hỏi lịch sử $q \in Q_M$ có $\ge 2$ người trả lời khác nhau, với mọi cặp $(u_{\text{lose}}, u_{\text{win}})$ sao cho chất lượng $q(a_{\text{win}}; M) > q(a_{\text{lose}}; M)$ (hoặc $u_{\text{win}}$ được Accept trước $t_M$ còn $u_{\text{lose}}$ thì không), tạo cạnh có hướng $(u_{\text{lose}} \to u_{\text{win}})$ với trọng số suy giảm thời gian:
  $$\Delta w_q(u_{\text{lose}} \to u_{\text{win}}) = \bigl(q(a_{\text{win}}; M) - q(a_{\text{lose}}; M)\bigr) \cdot \exp\!\left(-\frac{t_M - t_q}{\tau}\right)$$
- **Ba ưu điểm vượt trội so với `Asker → Answerer` trong query-seeded walk:**
  1. **Giữ chặt chủ đề (On-Topic Authority):** Nếu walker đang ở $u_{\text{lose}}$ (người từng trả lời câu hỏi về `pytorch`/`cuda`), cạnh $P_{UU}$ chuyển xác suất sang $u_{\text{win}}$ — chuyên gia đã đánh bại $u_{\text{lose}}$ **trên cùng chủ đề kỹ thuật đó**.
  2. **100% tương thích `vocab.json`:** Cả hai đầu cạnh đều là answerer thuộc $U_{\text{ans}}$, không bị rớt `77.1%` người dùng thuần đặt câu hỏi.
  3. **Kiểm chứng rõ ràng:** Cạnh `Asker → Answerer` vẫn được giữ lại làm **ablation so sánh đối chứng** với `Competition` (và làm đồ thị nền đầy đủ cho `L1`/`L2`).

**Pha trộn tại đỉnh User bằng một tham số duy nhất $\eta \in [0, 1]$:**
Nếu user $u$ có cả cạnh ra sang Tag và sang User:
$$P(u \to t) = (1 - \eta)\,\tilde{P}_{UT}(u, t), \qquad P(u \to u') = \eta\,\tilde{P}_{UU}(u, u')$$
*(Nếu user $u$ chỉ có một trong hai khối khác rỗng, toàn bộ xác suất `1.0` dồn sang khối đó.)*

### 3.4 Ma trận Chuyển Khối (Block Transition Matrix)
Sắp xếp các đỉnh theo thứ tự `[Tags, Questions, Users]`, ma trận chuyển $P \in \mathbb{R}^{N \times N}$ có dạng khối thưa (CSR):

$$P = \begin{pmatrix}
0 & P_{TQ} & 0 \\
0 & 0 & P_{QU} \\
(1-\eta)\tilde{P}_{UT} & 0 & \eta\tilde{P}_{UU}
\end{pmatrix}$$

Mọi hàng của $P$ đều có tổng $\le 1$ (nhỏ hơn `1` tại các câu hỏi có absorbing leak $\kappa_0$ hoặc đỉnh không có cạnh ra), đảm bảo chuỗi lũy thừa $(d P^\top)^k$ luôn hội tụ chặt.

### 3.5 Ví dụ Minh họa Nhỏ (Worked Example)
Giả sử câu hỏi mới $q^*$ có tag `pytorch` và BM25 tìm được câu hỏi cũ $Q_1$ (mới 10 ngày, gắn 2 tag `pytorch`, `cuda`) cùng câu hỏi $Q_2$ (cũ 3 năm, gắn 5 tag):
- **Từ $Q_1$ (Hop 1, với $\kappa_0 = 1.5$):** $Q_1$ có 2 câu trả lời: Alice ($q = 3.5$, Accepted) và Bob ($q = 0.5$, 0 vote).
  - $P_{QU}(Q_1 \to \text{Alice}) = 3.5 / (3.5 + 0.5 + 1.5) = \mathbf{0.636}$, $P_{QU}(Q_1 \to \text{Bob}) = 0.5 / 5.5 = \mathbf{0.091}$, rò rỉ vào Sink = $1.5 / 5.5 = \mathbf{0.273}$.
  - Nếu một câu hỏi mới khác $Q_3$ chỉ có **1 câu trả lời kém** của Dave ($q = 0.5$, 0 vote), Dave chỉ nhận $0.5 / (0.5 + 1.5) = \mathbf{0.25}$ (**75% bị hấp thụ**), thay vì `0.99` như lỗi $\kappa$-cũ.
- **Từ tag `pytorch` (Hop 2):** `pytorch` nối tới $Q_1$ ($w = 0.946 / 2 = 0.473$) và $Q_2$ ($w = 0.0023 / 5 = 0.00046$), bỏ qua các câu hỏi chưa có trả lời.
  - $P_{TQ}(\text{pytorch} \to Q_1) \approx \mathbf{0.999}$, tránh lãng phí xác suất vào câu hỏi cũ hay câu hỏi chưa trả lời.
- **Bước tiếp theo (Hop 2–3+):** Từ Bob, cạnh cạnh tranh `P_UU` ($\eta$) đẩy trực tiếp xác suất sang Alice (người thắng Bob trên $Q_1$); từ Alice, walker đi tiếp với xác suất $1-\eta$ sang tag `cuda` để tìm thêm chuyên gia trong cùng cụm kỹ thuật.

---

## 4. Gắn Câu hỏi Mới vào Đồ thị (Query-to-Graph Seeding)

Cho câu hỏi mới $q^*$, vector phân bố khởi đầu $s(q^*) \in \mathbb{R}^{N}$ ($\sum_i s_i = 1$) là tổ hợp lồi của hai cửa vào:

$$s(q^*) = (1 - \gamma)\, s_{\text{tag}}(q^*) + \gamma\, s_{\text{ret}}(q^*)$$

1. **Cửa vào Tag ($s_{\text{tag}}$ — tín hiệu chính, có tham số mũ IDF $\alpha \in \{0, 0.5, 1\}$):**
   $$s_{\text{tag}}(t) = \frac{\bigl(\mathrm{IDF}_M(t)\bigr)^{\alpha}}{\sum_{t' \in T(q^*) \cap T_M} \bigl(\mathrm{IDF}_M(t')\bigr)^{\alpha}} \quad \forall t \in T(q^*) \cap T_M$$
   *(Các tag chưa từng xuất hiện trước $M$ có trọng số 0. Vì `P_TQ` đã chuẩn hóa theo kích thước tag, chọn $\alpha \in \{0, 0.5, 1\}$ trên Validation giúp kiểm soát chính xác mức phạt tần suất tag, khắc phục hiện tượng double-penalization phát hiện ở v3.)*
2. **Cửa vào Câu hỏi cũ ($s_{\text{ret}}$ — tín hiệu phụ từ BM25 kết hợp độ mới):**
   Truy xuất Top-$K$ câu hỏi lịch sử **đã có trả lời** $Q_{\text{ret}} \subset Q_M^{\text{ans}}$ bằng chỉ mục BM25 tại snapshot $S_M$ (trên văn bản gốc lúc mới đăng: tiêu đề + nội dung + định danh code / 3 dòng đầu traceback). Vì `P_QU` không chứa suy giảm thời gian, áp dụng suy giảm thời gian một lần tại trọng số seed câu hỏi (với $\tau_r \in \{\tau, \infty\}$ chọn trên Validation):
   $$s_{\text{ret}}(q) = \frac{\mathrm{bm25}(q^*, q)\,\exp\!\left(-\frac{t_M - t_q}{\tau_r}\right)}{\sum_{q' \in Q_{\text{ret}}} \mathrm{bm25}(q^*, q')\,\exp\!\left(-\frac{t_M - t_{q'}}{\tau_r}\right)} \quad \forall q \in Q_{\text{ret}}$$
3. **Xử lý trường hợp biên:**
   - Nếu $T(q^*) \cap T_M = \emptyset$ (toàn tag mới): đặt $s(q^*) = s_{\text{ret}}(q^*)$.
   - Nếu $Q_{\text{ret}} = \emptyset$ hoặc $\gamma = 0$: đặt $s(q^*) = s_{\text{tag}}(q^*)$.

**Ranh giới rõ ràng:** BM25 không bao giờ xuất điểm trực tiếp cho User — nó chỉ làm nhiệm vụ *tìm đỉnh $Q$ để thả walker vào đồ thị*.

---

## 5. Thuật toán Duyệt & Link Analysis trên Đồ thị

Điểm mạnh của thiết kế mới là **so sánh trực tiếp các thuật toán Link Analysis kinh điển và hiện đại trên cùng dữ liệu point-in-time**.

### 5.1 Nhóm 1: Global Link Analysis (Query-Independent Baselines)
Chạy trên đồ thị tương tác `Asker → Answerer` đầy đủ $G_{UU}^{\text{full}}$ ($V_{UU} = U_{\text{ask}, M} \cup U_{\text{ans}, M}$, trọng số cạnh $q_\tau(a; M)$) để đo đúng sức mạnh của cấu trúc liên kết toàn cục trước khi chiếu sang tập ứng viên $\mathcal{C}_M$:

1. **Global PageRank (`L1` — ExpertiseRank có xử lý Dangling Nodes):**
   Gọi $\mathcal{D} = \{u \in V_{UU} \mid \text{outdeg}(u) = 0\}$ là tập các đỉnh treo (bao gồm phần lớn chuyên gia kỳ cựu không đặt câu hỏi). Bổ sung thành phần dịch chuyển đỉnh treo để bảo toàn phân phối dừng ($\|r\|_1 = 1$):
   $$r = (1 - d_{\text{pr}})\frac{\mathbf{1}}{|V_{UU}|} + d_{\text{pr}}\!\left(\tilde{P}_{UU}^{\text{full}\,\top} r + \frac{\mathbf{1}}{|V_{UU}|}\sum_{u \in \mathcal{D}} r_u\right)$$
2. **Normalized HITS (`L2` — Authority & Hub Scores chống suy biến TKC):**
   Trên đồ thị thưa `Asker → Answerer` của Stack Overflow, HITS thô trên $A_{UU}$ dễ gặp **hiệu ứng suy biến TKC (Tightly-Knit Community / hub-spike collapse)** — đo thực tế trên `so_bq` (`2022-01`), top-10 đỉnh chiếm `99.32%` chuẩn $L_2^2$ và `90.0%` ứng viên suy biến về `< 10^{-6}`. Do đó sử dụng ma trận chuẩn hóa bậc kết hợp nén log (tương đương SALSA/degree-normalized HITS):
   $$\tilde{A}_{UU}(u, v) = \frac{\log\bigl(1 + A_{UU}(u, v)\bigr)}{\sqrt{d_{\text{out}}(u)\, d_{\text{in}}(v)}}$$
   $$a^{(k)} = \frac{\tilde{A}_{UU}^\top h^{(k-1)}}{\|\tilde{A}_{UU}^\top h^{(k-1)}\|_2}, \qquad h^{(k)} = \frac{\tilde{A}_{UU}\, a^{(k)}}{\|\tilde{A}_{UU}\, a^{(k)}\|_2}$$
   Xếp hạng ứng viên theo điểm **Authority** $a$ *(báo cáo thêm cả raw HITS làm minh họa thực nghiệm cho hiệu ứng TKC kinh điển trong Web Mining)*.

*(Nhóm `L1`/`L2` chứng minh thực nghiệm vì sao Global Link Analysis thiếu tính cá nhân hóa theo chủ đề, tạo cơ sở khoa học cho Nhóm 2.)*

### 5.2 Nhóm 2: Query-Seeded Graph Walks (Phương pháp Trung tâm)

Bắt đầu từ $v^{(0)} = s(q^*)$, ở mỗi bước duyệt $k$, phân bố xác suất lan truyền theo $v^{(k)} = P^\top v^{(k-1)}$. Ý nghĩa vật lý theo từng bước (hop):

| Bước (Hop) | Các đường đi chính dẫn tới User | Vai trò tìm chuyên gia |
|---|---|---|
| **Hop 1** | `Q_ret → U` | Chuyên gia từng trả lời tốt câu hỏi cũ rất giống $q^*$ |
| **Hop 2** | `T → Q → U` và `Q_ret → U → U` | Chuyên gia trả lời tốt các câu hỏi mới cùng Tag + chuyên gia thắng cạnh tranh ở Hop 1 |
| **Hop 3–4** | `Q_ret → U → T → Q → U`, `T → Q → U → U`, `T → Q → U → T → Q → U` | Chuyên gia ở các tag lân cận, cụm chuyên môn liên đới và lan truyền thẩm quyền bậc cao |

So sánh **3 thuật toán duyệt** trên cùng ma trận $P$ và cùng seed $s(q^*)$:

#### Thuật toán A: Absorbing Personalized PageRank (H-PPR — chính)
$$x_{\text{PPR}} = (1 - d) \sum_{k=0}^{\infty} d^k (P^\top)^k s(q^*)$$
- Dừng lặp khi $\max_j \|d^k (P^\top)^k s_j\|_1 < 10^{-7}$ (thường hội tụ sau ~25–40 bước).
- Trọng số giảm dần theo cấp số nhân $d^k$ ($d \in \{0.3, 0.5, 0.7, 0.85\}$).

#### Thuật toán B: Heat-Kernel PageRank (HKPR)
$$x_{\text{HKPR}} = e^{-t} \sum_{k=0}^{\infty} \frac{t^k}{k!} (P^\top)^k s(q^*)$$
- Thay suy giảm hình học $d^k$ bằng trọng số Poisson $\frac{e^{-t} t^k}{k!}$ với tham số nhiệt $t \in \{1.5, 2.5, 3.5, 5.0\}$.
- Dừng lặp khi phần dư đuôi Poisson $1 - e^{-t}\sum_{k=0}^{K} \frac{t^k}{k!} < 10^{-7}$ (với $t \le 5$, chỉ cần $\le 25$ bước).
- **Ưu thế lý thuyết:** Đỉnh phân bố Poisson nằm quanh $k \approx t$, cho phép tập trung năng lượng duyệt vào đúng độ sâu tự nhiên của đường đi `T → Q → U` ($k=2$) và `T → Q → U → U` ($k=3$) mà không bị suy giảm quá gắt từ bước đầu như PPR.

#### Thuật toán C: Truncated $K$-Hop Walk ($K \in \{1, 2, 3, 4\}$)
$$x_{K\text{-hop}} = \sum_{k=1}^{K} d^k (P^\top)^k s(q^*)$$
- Dùng để phân tích trực tiếp **đường cong hiệu năng theo độ sâu duyệt $K$**: kiểm chứng xem duyệt sâu ($K \ge 3$) giúp ích hay làm mờ tín hiệu ở từng phân khúc (`few_history` vs. `many_history`, tag hiếm vs. tag phổ biến).

### 5.3 Tính Tuyến tính, Khối thưa & Hiệu năng Thực thi (Chính xác cho cả $\eta = 0$ và $\eta > 0$)

Mọi thuật toán trên đều có dạng $x = f(P^\top)\, s(q^*)$ **tuyến tính chặt theo $s(q^*)$**, cho phép:

1. **Tuning $\gamma$ tức thì (Offline):** Chỉ cần chạy walk một lần cho $s_{\text{tag}}$ (ra $x_{\text{tag}}$) và một lần cho $s_{\text{ret}}$ (ra $x_{\text{ret}}$), sau đó tổ hợp tức thì cho mọi $\gamma$:
   $$x(q^*) = (1 - \gamma)\, x_{\text{tag}}(q^*) + \gamma\, x_{\text{ret}}(q^*)$$
2. **Tối ưu Offline theo khối (Block Solver):**
   - Khi $\eta = 0$ (`P_UU = 0`): dùng lại trực tiếp `_ppr_3partite_block_chunk` (`~8×` nhanh hơn full matrix).
   - Khi $\eta > 0$ (`P_UU ≠ 0`): không lắp ma trận đầy đủ $(N \times N)$ chứa các khối 0, mà chạy lặp theo 3 vector khối $(t, q, u)$ tách riêng (`q ← P_TQ^T t`, `u ← P_QU^T q + η P_UU^T u`, `t ← (1-η) P_UT^T u`), tránh toàn bộ chi phí khối 0 trong CSR.
3. **Online Serving độ trễ thấp (`< 100 ms` trên CPU, RAM `< 4 GB`):**
   - **Với H-PPR (cả $\eta = 0$ lẫn $\eta > 0$):** Chỉ cần lưu cache kết quả theo từng tag đơn $X_T[t] = x_{\text{PPR}}(e_t)[\mathcal{C}_M]$ (`|T| × |pool|`, không bao giờ cần lưu cache `|U| × |pool|` nặng `20+ GB`). Với cửa vào câu hỏi $q_{\text{seed}}$, gọi $u_0 = P_{QU}^\top q_{\text{seed}}$. Khai triển chính xác vòng lặp nội bộ trên khối thưa $\tilde{P}_{UU}$ (hội tụ dưới $10^{-8}$ chỉ sau ~8–10 phép nhân vector thưa vì $d\eta \le 0.255$, tốn `< 1 ms` cho 1 truy vấn):
     $$z_u = \sum_{m=0}^{M_{\max}} (d\,\eta\,\tilde{P}_{UU}^\top)^m u_0, \qquad x_q[\mathcal{C}_M] = d(1 - d)\, z_u[\mathcal{C}_M] + d^2 (1 - \eta)\,\bigl(\tilde{P}_{UT}^\top z_u\bigr)^\top X_T$$
     *(Khi $\eta = 0$, $z_u = u_0$ và công thức thu gọn chính xác về `compose_online_ppr` hiện có trong [`src/so_expert_rec/graph/ppr.py`](../src/so_expert_rec/graph/ppr.py).)*
   - **Với HKPR & Truncated $K$-Hop:** Vì trọng số Poisson $\frac{e^{-t} t^k}{k!}$ không bất biến tịnh tiến theo bước nên không ghép $x_q$ từ $X_T$ như PPR. Thay vào đó, ở chế độ online đơn truy vấn ($B = 1$), chạy trực tiếp 1 vector thưa (SpMV) theo từng bước khối trong `K ≤ 4` bước ($K$-hop) hoặc `~15–20` bước (HKPR) chỉ tốn `< 20 ms`/truy vấn trên CPU.

---

## 6. Giải thích Trực tiếp từ Đường đi Đồ thị (Path-Based Explainability)

Nhờ không sử dụng hộp đen (LightGBM) hay biến đổi phi tuyến (`z-score` fusion), điểm của mỗi chuyên gia $u$ được phân rã **chính xác 100% (tổng các thành phần bằng đúng $x(u)$)** thành đóng góp của từng nhóm đường đi:

$$x(u) = \underbrace{\gamma\, x_{\text{ret}}^{(1)}(u)}_{\text{Câu hỏi tương tự (Hop 1: } Q_{\text{ret}} \to U\text{)}} + \underbrace{(1 - \gamma)\, x_{\text{tag}}^{(2)}(u)}_{\text{Tag trực tiếp (Hop 2: } T \to Q \to U\text{)}} + \underbrace{\gamma\, x_{\text{ret}}^{(2)}(u)}_{\text{Thẩm quyền Hop 2 (} Q_{\text{ret}} \to U \to U\text{)}} + \underbrace{x_{\text{higher}}^{(k \ge 3)}(u)}_{\text{Lan truyền bậc cao (Hop } k \ge 3\text{)}}$$

*(Lưu ý: với $k = 0$, seed chỉ đặt trên $T$ và $Q$ nên $x^{(0)}(u) = 0$; khi $\eta = 0$, thành phần Hop-2 $x_{\text{ret}}^{(2)}(u) \equiv 0$, phương trình tự động thu gọn về 3 thành phần mà vẫn chính xác tuyệt đối.)*

**Ví dụ giải thích hiển thị cho người dùng (Demo / Báo cáo):**
> **Chuyên gia đề xuất: User #48291** (tổng xác suất duyệt $x = 0.0412$)
> - **44% từ câu hỏi tương tự (Hop 1 — `Q_ret → U`):** Đã trả lời xuất sắc câu hỏi *#71042188* (`score=12`, Accepted, 24 ngày trước) tương đồng cao với $q^*$.
> - **38% từ Tag `pytorch`, `cuda` (Hop 2 — `T → Q → U`):** Trả lời 6 câu hỏi gần đây trong cùng cụm tag với chất lượng cao.
> - **6% từ thẩm quyền trực tiếp (Hop 2 — `Q_ret → U → U`):** Từng thắng cạnh tranh trên câu hỏi cùng cụm với người trả lời ở Hop 1.
> - **12% từ lan truyền bậc cao (Hop 3+):** Hoạt động mạnh ở các tag lân cận `tensorrt`, `onnx` và cụm chuyên môn liên đới.

---

## 7. Kế hoạch Thực nghiệm, Giả thuyết & Ablation

### 7.1 Bốn Giả thuyết Nghiên cứu Thuần Link Analysis (Mỗi giả thuyết cô lập ĐÚNG 1 biến)
Kiểm định trên Validation (`2021-07..12`) và chốt đánh giá trên tập Test (`2022-01..2022-08`, `N = 9,687`, ghi chú rõ là *second-touch evaluation*) bằng Paired Bootstrap 95% CI (1,000 lần) + Paired Randomization Test (10,000 lần) + hiệu chỉnh Holm–Bonferroni ($\alpha = 0.05$):

| Mã | Giả thuyết | So sánh kiểm soát | Khác biệt duy nhất |
|---|---|---|---|
| **H1** | Cạnh `T → Q` nhận biết thời gian, độ đặc thù và lọc câu hỏi đã trả lời cải thiện mạnh random walk | `M1` vs. `M0` | `P_TQ` mới ($e^{-\Delta t/\tau}/|\mathrm{tags}(q)|$ trên $Q_t^{\text{ans}}$) vs. đều $1/|Q_t|$ |
| **H2** | Chất lượng nội tại `q(a; M)` trên cạnh `Q → U` cùng absorbing leak dừng $\kappa_0$ nâng cao độ chính xác | `M2` vs. `M1` | Trọng số $q(a; M)$ + $\kappa_0$ (cùng `P_UT` $q_\tau$) vs. cạnh đều, $\kappa_0 = 0$ |
| **H3** | Mạng cạnh tranh cùng chủ đề `U → U` (`Loser → Winner`) giúp lan truyền thẩm quyền hiệu quả hơn | `M3` vs. `M2` | Thêm khối `P_UU` ($\eta > 0$) trên cùng `P_TQ`, `P_QU`, `P_UT` |
| **H4** | Tín hiệu phụ BM25 làm cửa vào đồ thị (`Q_ret`) cải thiện rõ so với chỉ bắt đầu từ Tag | `M4` vs. `M3` | Thêm seed `Q_ret` ($\gamma > 0$) vào cùng đồ thị `M3` |

*Các kiểm chứng tham chiếu quan trọng (Diagnostics — không giả định trước kết quả):*
- **`M4` (thuần đồ thị) vs. `B3` (bảng phẳng Bayesian `E_prod`):** So sánh trực tiếp cả độ chính xác (`NDCG@10`, `MRR@10`) trên toàn tập lẫn theo phân khúc (`few_history`, `moderate_history`, `many_history`) và độ phân tán tải (`Top-1% Share`, `Gini`). Nếu `B3` vẫn nhỉnh hơn ở nhóm `many_history` nhờ Bayesian volume shrinkage trong khi `M4` vượt trội ở nhóm ít lịch sử và giảm tải tập trung, báo cáo thẳng sự đánh đổi này dưới góc nhìn Link Analysis.
- **`M4` vs. `L1/L2` (Global ExpertiseRank / Normalized HITS):** Đo giá trị của cá nhân hóa theo truy vấn.
- **Ablation phụ cho H3 & thiết kế cạnh:** So sánh `Competition (Loser → Winner)` vs. `Asker → Answerer` trên `P_UU`, so sánh `P_UT` không IDF vs. có IDF, và so sánh `P_QU` dùng $\kappa_0$ (undecayed) vs. $\kappa$ cũ (`median(q_tau)`).

### 7.2 Bảng Hệ thống So sánh Đầy đủ

| Nhóm | Mã | Mô tả | Mục đích |
|---|---|---|---|
| **Non-Graph Baselines** | `B2` | Recency-decayed Tag Activity ($n_\tau$) | Baseline tần suất thuần |
| | `B3` | Bayesian User–Tag Quality (`E_prod`) | Baseline bảng phẳng mạnh nhất |
| **Global Link Analysis** | `L1` | Global PageRank trên $G_{UU}^{\text{full}}$ (có dangling teleport) | ExpertiseRank toàn cục |
| | `L2` | Normalized HITS Authority trên $G_{UU}^{\text{full}}$ *(+ diag. raw HITS)* | Hub/Authority toàn cục & minh họa TKC |
| **Graph Construction Ladder** | `M0` | Unweighted Hetero-PPR (`T→Q→U→T`, $\kappa_0=0$, chỉ Tag) | Đồ thị tô-pô thuần |
| | `M1` | `M0` + Temporal & Specificity `T → Q` trên $Q_t^{\text{ans}}$ | Cô lập đóng góp cạnh `T → Q` (H1) |
| | `M2` | `M1` + Quality $q(a;M)$ trên `Q → U` & $\kappa_0$-leak + `P_UT` ($E_{\text{sum}}$) | Cô lập chất lượng cạnh + $\kappa_0$ (H2) |
| | `M3` | `M2` + Competition `U → U` (`Loser → Winner`, $\eta > 0$) | Cô lập đóng góp `U → U` (H3) |
| **Secondary Entry Signal** | `M4` | `M3` + BM25 Question-Seed ($\gamma > 0$) | Hệ thống đề xuất hoàn chỉnh (thuần walk) (H4) |
| **Walk Algorithm Study** | `M4-HKPR` | Heat-Kernel PageRank trên đồ thị `M4` | So sánh phân bố độ sâu Poisson vs. hình học |
| | `M4-Khop` | Truncated Walk ($K = 1, 2, 3, 4$) trên đồ thị `M4` | Phân tích đóng góp từng hop |

### 7.3 Lưới Siêu tham số Gọn nhẹ (Tuning trên Validation `2021-07..10`)
Giữ không gian tìm kiếm nhỏ, dễ giải thích, áp dụng quy tắc tiết kiệm (parsimony: chỉ nhận tham số mới nếu 95% Bootstrap CI loại trừ 0):
- **Cạnh đồ thị (`M1`–`M3`):** $\tau \in \{90, 180, 365\}$ ngày; $\beta \in \{0.0, 1.0, 2.0\}$; $c \in \{0.5, 1.0, 2.0, 4.0\}$ (hệ số nhân của $\kappa_0 = c \cdot \mathrm{median}(q)$); $\eta \in \{0.0, 0.05, 0.1, 0.2, 0.3\}$ (tỉ lệ đi `U → U`).
- **Cửa vào Tag & BM25 (`M4`):** mũ IDF trên tag seed $\alpha \in \{0.0, 0.5, 1.0\}$; $K \in \{20, 50, 100\}$ câu hỏi BM25; suy giảm thời gian seed câu hỏi $\tau_r \in \{\tau, \infty\}$; $\gamma \in \{0.1, 0.2, 0.3, 0.4, 0.5\}$.
- **Thuật toán duyệt:** PPR $d \in \{0.3, 0.5, 0.7, 0.85\}$; HKPR $t \in \{1.5, 2.5, 3.5, 5.0\}$.

### 7.4 Các Phân tích Bổ trợ cho Báo cáo
1. **Phân khúc lịch sử chuyên gia (`cold_start`, `few_history`, `moderate_history`, `many_history`):** Phân tích rạch ròi nơi đồ thị vượt trội (`few_history`, `moderate_history`) và nơi bảng phẳng Bayesian có lợi thế (`many_history`).
2. **Độ tập trung tải (Load Concentration):** So sánh `Top-1% Slot Share` và chỉ số `Gini` giữa `B3` và `M4` (đồ thị phân bổ câu hỏi đều hơn, giảm quá tải lên nhóm 1% kỳ cựu).
3. **Phân tích độ sâu duyệt ($K=1..4$ & đóng góp Hop):** Biểu đồ khối lượng xác suất theo từng hop và phân tích trường hợp `M4-PPR` vs. `M4-HKPR`.
4. **Hiệu năng & Độ trễ:** Thời gian dựng snapshot đồ thị và độ trễ truy vấn online (`p50`, `p95`), kèm kiểm chứng sai số tuyệt đối `< 1e-9` giữa công thức ghép online `z_u + X_T` và batched PPR.

---

## 8. Lộ trình Triển khai trên Codebase Hiện tại

Toàn bộ dữ liệu tiền xử lý tại `data/processed/so_bq/` (`qt_matrix`, `question_days`, `cumulative_votes.npz`, `answer_tag_weights.npz`, `answers_index.parquet`, `eval_queries.parquet`, `vocab.json`) **đã có sẵn đầy đủ thông tin** để xây dựng đồ thị v4 và cả đồ thị đầy đủ $G_{UU}^{\text{full}}$ cho `L1/L2` mà không cần trích xuất lại XML/BigQuery.

*(Ghi chú kỹ thuật point-in-time cho `qt_matrix`: hiện [`precompute.py`](../src/so_expert_rec/data/precompute.py) đọc cột `Tags` của `questions.parquet` cho các câu hỏi lịch sử vì `PostHistory` chỉ trích xuất từ `2021-07-01`. Khi dựng snapshot cho các tháng `2021-08..2022-08`, có thể tùy chọn ghi đè hàng tương ứng của `qt_matrix` bằng `initial_tags` trong `eval_queries.parquet` và ghi chú phần `< 2021-07` là xấp xỉ kho lưu trữ chuẩn.)*

### Các file giữ nguyên
- `src/so_expert_rec/data/` (trích xuất, làm sạch, nhãn, precompute)
- `src/so_expert_rec/retrieval/bm25.py` (chỉ mục BM25 point-in-time)
- `src/so_expert_rec/evaluation/metrics.py`, `significance.py`
- `src/so_expert_rec/viz/` (cập nhật nhẹ để hiển thị thêm cạnh `U → U` và phân rã 4 thành phần đường đi)

### Các file cần cập nhật / xây mới
1. [`src/so_expert_rec/graph/builder.py`](../src/so_expert_rec/graph/builder.py):
   - Thêm trọng số `T → Q` theo `question_days` ($e^{-\Delta t / \tau}$), độ đặc thù $1/|\mathrm{tags}(q)|$, và lọc câu hỏi đã có trả lời $Q_t^{\text{ans}}$.
   - Hỗ trợ `Q → U` dùng chất lượng không suy giảm $q(a; M)$ với $\kappa_0 = c \cdot \mathrm{median}(q(a; M))$ (tránh lỗi `median(q_tau) ≈ 0.0046`).
   - Hỗ trợ tham số pha trộn $\eta$ tách biệt giữa `P_UT` và `P_UU` (mặc định `Competition: Loser → Winner`, tùy chọn ablation `Asker → Answerer`).
2. [`src/so_expert_rec/graph/ppr.py`](../src/so_expert_rec/graph/ppr.py) *(hoặc tách thêm `walks.py`)*:
   - Mở rộng block-iterative solver hỗ trợ cả $\eta = 0$ lẫn $\eta > 0$ (tránh nhân khối 0).
   - Cập nhật `compose_online_ppr` với vòng lặp nội bộ `z_u = sum (d η P_UU^T)^m u_0` để phục vụ chính xác online khi $\eta > 0$ chỉ bằng cache $X_T$.
   - Bổ sung **Heat-Kernel PageRank (`hkpr_batch`)**, **Truncated $K$-Hop Walk (`khop_batch`)**, **Global PageRank có dangling teleport (`global_pagerank`)**, và **Normalized HITS (`hits_scores`)**.
   - Bổ sung hàm phân rã chính xác 4 thành phần đường đi cho Path-Based Explainability (Section 6).
3. [`src/so_expert_rec/features/snapshot.py`](../src/so_expert_rec/features/snapshot.py):
   - Bổ sung helper dựng `question_user_qraw` (undecayed $q(a; M)$), `competition_uu_adj` (`Loser → Winner` từ các câu hỏi có $\ge 2$ trả lời trong $S_M$), và `full_asker_answerer_graph` (trên hợp đầy đủ `U_ask ∪ U_ans` cho `L1`/`L2`, không cắt bởi `vocab.json`).
   - Cập nhật cache key trong [`src/so_expert_rec/config.py`](../src/so_expert_rec/config.py) cho các siêu tham số đồ thị v4 (`tq_temporal`, `qu_undecayed`, `uu_mode`, `eta`).
4. `configs/link_analysis_v4.yaml` & script chạy benchmark gọn (`scripts/run_link_analysis_v4.py`):
   - Chạy trọn chuỗi `B2, B3, L1, L2, M0..M4, M4-HKPR, M4-Khop` trên validation và test, xuất bảng Markdown/CSV và biểu đồ trực tiếp cho báo cáo.
