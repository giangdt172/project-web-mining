#!/usr/bin/env bash
# End-to-end CPU pipeline runner for the BigQuery Stack Overflow cluster (configs/so_bigquery.yaml).
# Tuned for a 4-vCPU / 16 GB RAM (0 swap) machine:
#   - Caps OpenMP / BLAS threads to 4 to avoid oversubscription
#   - Sets MALLOC_ARENA_MAX=2 to keep glibc heap fragmentation low
#   - Runs each milestone in a separate Python process so RAM is fully reclaimed between stages
#
# Usage:
#   bash scripts/run_so_bq_cpu.sh                      # Full CPU run (Steps 1..10)
#   bash scripts/run_so_bq_cpu.sh --stop-before-test   # Stop after Step 6 (M4 validation; recommended before M6/test)
#   bash scripts/run_so_bq_cpu.sh --start-from 7       # Resume from Step 7 (test_main snapshots + M5 eval)
#   bash scripts/run_so_bq_cpu.sh --with-ltr           # Also run optional Milestone 7 (B7 LightGBM LTR) after M4

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONFIG="configs/so_bigquery.yaml"
REPORTS_DIR="reports/so_bq"
START_FROM=1
STOP_BEFORE_TEST=0
WITH_LTR=0
SKIP_VIZ=0
THREADS="${CPU_THREADS:-4}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      CONFIG="$2"
      shift 2
      ;;
    --start-from)
      START_FROM="$2"
      shift 2
      ;;
    --stop-before-test)
      STOP_BEFORE_TEST=1
      shift
      ;;
    --with-ltr)
      WITH_LTR=1
      shift
      ;;
    --skip-viz)
      SKIP_VIZ=1
      shift
      ;;
    -h|--help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

# CPU & memory hygiene for 4 vCPU / 16 GB RAM (0 swap)
export OMP_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export NUMEXPR_NUM_THREADS="$THREADS"
export VECLIB_MAXIMUM_THREADS="$THREADS"
export MALLOC_ARENA_MAX=2
export PYTHONUNBUFFERED=1

mkdir -p "$REPORTS_DIR"
LOG_FILE="$REPORTS_DIR/run_cpu_$(date -u +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

TABLES_DIR="$REPORTS_DIR/tables"
M2_CFG="$TABLES_DIR/tuned_milestone2_config.yaml"
M3_CFG="$TABLES_DIR/tuned_milestone3_config.yaml"
M4_CFG="$TABLES_DIR/tuned_milestone4_config.yaml"
M6_CFG="$TABLES_DIR/tuned_milestone6_config.yaml"

run_step() {
  local num="$1"
  local title="$2"
  shift 2
  if (( num < START_FROM )); then
    echo ">>> [Step $num] Skipping ($title) because --start-from $START_FROM"
    return 0
  fi
  echo ""
  echo "========================================================================"
  echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Step $num: $title"
  free -h | awk 'NR==1 || NR==2 {print "  " $0}'
  echo "========================================================================"
  local t0
  t0=$(date +%s)
  "$@"
  local t1
  t1=$(date +%s)
  echo ">>> Step $num finished in $((t1 - t0))s."
}

echo "SO Expert Recommendation — CPU Pipeline Runner"
echo "Config: $CONFIG | Threads: $THREADS | Log: $LOG_FILE"

if (( WITH_LTR == 1 )); then
  uv sync --extra dev --extra ltr
else
  uv sync --extra dev
fi

# Step 1: Milestone 1 — Validate interim Parquet tables & build fixed-horizon labels.parquet
run_step 1 "Milestone 1: Validate interim Parquet & build labels.parquet" \
  uv run python scripts/01_extract_and_validate.py --config "$CONFIG" --from-interim

# Step 2: Milestone 2 prep — Precompute cumulative votes, tag weights, B1 rep, eval_queries.parquet
run_step 2 "Milestone 2 prep: Precompute dataset arrays & initial PostHistory queries" \
  uv run python scripts/02_build_dataset.py --config "$CONFIG"

# Step 3: Build & cache validation monthly snapshots (quality, weighted/unweighted graphs, BM25)
run_step 3 "Build & cache validation snapshots (2021-07..2021-12)" \
  uv run python scripts/03_build_snapshots.py --config "$CONFIG" --split val

# Steps 4, 5, 6: Staged validation tuning in separate processes for clean memory reclamation
run_step 4 "Milestone 2: Stage 0/1/1b tuning & validation (B0-B3, H1)" \
  uv run python scripts/04_run_tuning.py --config "$CONFIG" --milestone 2

run_step 5 "Milestone 3: Stage 2 tuning & validation (B4/B4w/B5, H1-H3, online PPR latency)" \
  uv run python scripts/04_run_tuning.py --milestone 3 --stage2-from "$M2_CFG"

run_step 6 "Milestone 4: Stage 3 BM25 tuning & validation (B0-B6, H1-H4, online B6 latency)" \
  uv run python scripts/04_run_tuning.py --milestone 4 --stage3-from "$M3_CFG"

# Pick Milestone 6 config automatically if user already ran M6 with Kaggle embeddings
FROZEN_CFG="$M4_CFG"
if [[ -f "$M6_CFG" ]]; then
  echo ">>> Detected Milestone 6 tuned config ($M6_CFG); using it as frozen config."
  FROZEN_CFG="$M6_CFG"
fi

if (( WITH_LTR == 1 )); then
  run_step 6 "Milestone 7 (optional): Train & validate B7 LightGBM LambdaRank" \
    uv run python scripts/08_train_ltr.py --config "$FROZEN_CFG" --b5-config "$M3_CFG"
fi

if (( STOP_BEFORE_TEST == 1 )); then
  echo ""
  echo "Stopped before frozen test evaluation (--stop-before-test)."
  echo "Inspect validation tables in $TABLES_DIR."
  echo "When ready for single-touch test evaluation, run:"
  echo "  bash scripts/run_so_bq_cpu.sh --start-from 7"
  exit 0
fi

# Step 7: Build & cache main test monthly snapshots (2022-01..2022-09)
run_step 7 "Build & cache test_main snapshots (2022-01..2022-09)" \
  uv run python scripts/03_build_snapshots.py --config "$FROZEN_CFG" --split test_main

# Step 8: Milestone 5 — Single-touch frozen test_main evaluation (H1-H4 Holm + online latency)
run_step 8 "Milestone 5: Single-touch frozen test_main evaluation" \
  uv run python scripts/05_evaluate_test.py \
    --config "$FROZEN_CFG" \
    --b5-config "$M3_CFG" \
    --skip-shift

# Step 9: Milestone 5 — Ablations, segment breakdowns, responded-vs-useful, load concentration
run_step 9 "Milestone 5: Ablations & analyses on test_main" \
  uv run python scripts/06_run_ablations_and_analyses.py \
    --config "$FROZEN_CFG" \
    --b5-config "$M3_CFG" \
    --split test_main

# Step 10: Graph visualizations (static PNG + standalone interactive HTML)
if (( SKIP_VIZ == 0 )); then
  run_step 10 "Generate graph visualizations (2021-12)" \
    uv run python scripts/07_visualize_graphs.py \
      --config "$FROZEN_CFG" \
      --month 2021-12 \
      --tag pytorch \
      --tag tensorflow \
      --ppr-tags pytorch,cuda
fi

echo ""
echo "========================================================================"
echo "All requested CPU steps completed! Full log: $LOG_FILE"
echo "Tables & configs: $TABLES_DIR"
echo "========================================================================"
