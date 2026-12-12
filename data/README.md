# Data Directory Layout

All raw dumps, intermediate Parquet files, processed artifacts, and monthly graph snapshots are gitignored.

- `raw/` — Stack Exchange XML / `.7z` dumps (`Posts.xml`, `Votes.xml`, `PostHistory.xml`, `Tags.xml`, `TagSynonyms.xml`).
- `interim/` — Filtered Parquet tables (`questions.parquet`, `answers.parquet`, `votes.parquet`, `post_history.parquet`, `cluster_tags.json`).
- `processed/` — Cleaned precomputed datasets (`eval_queries.parquet`, `labels.parquet`, `answers_index.parquet`, `cumulative_votes.npz`, `answer_tag_weights.npz`, `reputation_votes.npz`, `vocab.json`, `cluster_tags.json`).
- `snapshots/` — Dependency-cached monthly point-in-time snapshots (`S_M`), storing `q_tau`, sparse expertise matrices (`.npz`), CSR graph blocks, and BM25 indexes.
