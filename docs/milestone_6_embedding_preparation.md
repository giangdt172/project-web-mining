# Chuẩn bị embedding dataset trên Kaggle

Trạng thái: đã chuẩn bị notebook xuất artifact cho phần dense embeddings của Milestone 6 (§6 thiết kế v3). **Chưa tích hợp dense/hybrid retrieval vào pipeline**. Chỉ bắt đầu tích hợp sau khi chạy Kaggle và có embedding thật.

Notebook: [`notebooks/08_kaggle_embed_dataset.ipynb`](../notebooks/08_kaggle_embed_dataset.ipynb). Notebook độc lập, không cần clone/install repo trên Kaggle.

## 1. Chuẩn bị dữ liệu local

Chạy hai bước dataset hiện có, ví dụ với dev sample:

```bash
uv run python scripts/01_extract_and_validate.py --config configs/sample_datascience.yaml
uv run python scripts/02_build_dataset.py --config configs/sample_datascience.yaml
```

Tạo Kaggle Dataset private chứa hai file từ **cùng một lần build dataset**:

```text
eval_queries.parquet       # data/processed/sample_ds/eval_queries.parquet
answer_tag_weights.npz    # data/processed/sample_ds/answer_tag_weights.npz
```

Với Stack Overflow đầy đủ, dùng `configs/default.yaml` và lấy hai file tương ứng trong `data/processed/`. Không trộn sample và full dataset. Không cần upload raw dump, votes, answers hay labels.

`eval_queries.parquet` hiện chứa tất cả câu hỏi, kể cả history, với `dense_text` từ `build_initial_queries_table`. Notebook không lọc theo nhãn, nên giữ nguyên corpus và thứ tự tham chiếu của `PrecomputedStore`. File weights chỉ cung cấp `question_ids` và `question_days` để đối chiếu; không dùng quality hoặc user features để embedding.

## 2. Chạy trên Kaggle

1. Import notebook `.ipynb`, Add Input dataset vừa tạo, bật GPU (ưu tiên **T4**) và Internet.
2. Để `INPUT_DIR = None` để notebook tự tìm đúng thư mục chứa cả hai file dưới `/kaggle/input` (hoặc gán rõ đường dẫn nếu attach nhiều dataset). Giữ `OUTPUT_ROOT` dưới `/kaggle/working`.
3. Mặc định chạy cả `sentence-transformers/all-MiniLM-L6-v2` và `BAAI/bge-small-en-v1.5` với `PRECISION = 'auto'` (tự bật `fp16` autocast trên T4/L4/A100, giữ `fp32` trên P100/CPU; output luôn chuẩn hóa `float32`). Có thể đặt `MODELS_TO_RUN = ['minilm']` để chạy trước một model.
4. Run All. Input bị thiếu, trùng ID, NULL, text rỗng (khi `ALLOW_EMPTY_DENSE_TEXT=False`), sai reference ID/ngày sẽ dừng trước khi tải model. Notebook cũng kiểm tra dung lượng đĩa trống, in sanity check top-3 láng giềng trong history (`< 2021-07-01`) và đóng gói ZIP nhanh (`ZIP_STORED` cho `.npy`/model weights).
5. Save Version → Save & Run All; tải `so_embeddings/minilm.zip` và `so_embeddings/bge_small.zip` từ Output sau khi version chạy thành công.

Mặc định `BATCH_SIZE=256`, `CHUNK_SIZE=4096`, một GPU. Khi CUDA OOM, giảm batch size (128/64) và chạy lại với cùng output; vector đã checkpoint được giữ lại. Nếu qua session mới, attach output cũ làm Input, đặt `RESUME_FROM` đến thư mục `so_embeddings` cũ và dùng `OUTPUT_ROOT` trống. Sau khi copy, đặt `RESUME_FROM=None` cho những lần chạy lại trong cùng session.

Checkpoint kiểm tra hash hai input, model commit, precision, prompt, max sequence length và package versions. Khi các yếu tố này thay đổi, dùng output directory mới. Không sửa checkpoint thủ công để ép tái sử dụng vector cũ.

## 3. Hợp đồng artifact

Mỗi model có thư mục riêng:

| Artifact | Định dạng / ý nghĩa |
|---|---|
| `question_embeddings.npy` | `(N, 384)`, `float32`, L2-normalized; corpus không có instruction |
| `question_ids.npy` | `(N,)`, `int64`, sort `(creation_date, question_id)` và bằng đúng reference của snapshot |
| `question_days.npy` | `(N,)`, `int32`, ngày UTC kể từ 1970-01-01 |
| `question_creation_dates.npy` | `(N,)`, `datetime64[us]`, giữ timestamp gốc |
| `query_embeddings.npy`, `query_ids.npy` | Query embedding cho toàn bộ N câu hỏi, cùng thứ tự ID; không chỉ validation/test |
| `question_metadata.parquet` | Mapping row → ID, ngày và cờ `has_initial_history` |
| `*.progress.json` | Tiến độ từng matrix, phục vụ resume |
| `manifest.json` | Trạng thái complete, input hashes, model commit, prompt, dimension, package versions, checksum tất cả file còn lại |
| `pip_freeze.txt` | Môi trường Python thực tế của lần chạy |
| `model/` | Encoder/tokenizer đã export, mặc định bật `SAVE_MODEL` |

MiniLM dùng cùng vector cho corpus và query. BGE encode query riêng với instruction `Represent this sentence for searching relevant passages: `; corpus giữ prompt rỗng. Đây là policy được ghi rõ trong manifest, dựa trên [BGE model card](https://huggingface.co/BAAI/bge-small-en-v1.5). Không so trực tiếp vector giữa hai model. Giữ `max_seq_length` mặc định của model và ghi giá trị thực vào manifest; giới hạn 200 từ của text view không đồng nghĩa 200 token.

Notebook resolve model revision thành commit SHA trước khi load. Các tùy chọn encode/revision/normalization theo [SentenceTransformer API](https://www.sbert.net/docs/package_reference/sentence_transformer/model.html). Không fine-tune hay dùng labels để tạo embedding; việc chọn MiniLM/BGE/BM25/hybrid sẽ thực hiện trên validation ở giai đoạn tích hợp.

## 4. Giới hạn point-in-time cần giữ khi tích hợp

- Dùng `dense_text` đã chuẩn bị ở bước 2, không tự dựng query từ `Posts.Title`/`Body` trong notebook. Tuy nhiên, preprocessing hiện tại fallback sang Posts khi thiếu initial PostHistory. `has_initial_history=True` chỉ bảo đảm có ít nhất một initial field, không bảo đảm đủ title/body/tags. Coverage trong manifest là thông tin audit, chưa phải chứng nhận không leakage.
- Embed trước cả history/validation/test là precomputation độc lập từng text. Khi truy xuất cho snapshot M, bắt buộc giới hạn corpus bằng `np.searchsorted(question_days, cutoff_day, side='left')`, tức ngày `< M-01`. Câu hỏi đúng ngày đầu tháng và câu hỏi tương lai không thuộc prefix đó.
- Không chọn encoder hoặc hyperparameter theo test metrics. Notebook không chạy evaluation.

## 5. Sau khi có embedding thật

Giải nén vào `data/embeddings/sample_ds/minilm/` và `data/embeddings/sample_ds/bge_small/`, hoặc thư mục run tương ứng. Với default config có thể dùng `data/embeddings/minilm/` và `data/embeddings/bge_small/`. Giữ mapping, manifest và model cùng vectors; chưa đổi `retrieval.variant`.

Phần việc tiếp theo chỉ thực hiện khi có artifact:

1. Kiểm tra checksum, input hashes, row alignment và provenance của query trên dataset thật.
2. Implement loader memory-map và exact date-prefix cosine search trong `retrieval/dense.py`, kiểm tra strict boundary.
3. Nối dense/hybrid vào snapshot, B6, tuning và query encoding đúng model/prompt; chọn variant trên validation.
4. Chỉ chạy frozen test khi đã chốt config.

## 6. Kiểm tra local

```bash
python -m pytest -q tests/test_kaggle_embedding_notebook.py
```

Tests chạy các cell helper từ chính notebook với Parquet/NPZ tổng hợp và encoder giả, không cần GPU/download. Bao phủ sort/tie-break, ID alignment, strict month prefix, resume sau interruption, từ chối checkpoint khác model/prompt, L2 validation, export artifact cho cả hai prompt policies và phát hiện file hỏng qua checksum. Đây chưa phải kết quả chạy embedding thật trên Kaggle.
