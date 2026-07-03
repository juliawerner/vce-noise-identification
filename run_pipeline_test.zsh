#!/usr/bin/env zsh
# Full noisy-label pipeline (test run)
#
# Phase 1 — 3 noise-measurement runs  → raw_measurement_test_N_N + _latents tables
# Phase 2 — vce-correct               → raw_measurement_test_{corrected,filtered,*_train}
# Phase 3 — metrics training          → trained_models/filtered_metrics_test_fi/
#
# Tables use "raw_measurement_test" prefix to avoid overwriting existing data.

set -e  # abort on first error

VENV="$(dirname $0)/.venv/bin"
DEVICE=2          # single GPU for noise runs
BASE_TABLE="raw_measurement_test2"

# ---------------------------------------------------------------------------
# Phase 1 — noise measurement (3 seeds, sequential)
# ---------------------------------------------------------------------------

# echo "=== Phase 1: noise measurement ==="

# for seed in 1 2 3; do
#     echo "--- seed $seed ---"
#     nohup $VENV/vce-train \
#         --measure-mode noise \
#         --table metadata \
#         --experiment-id ${BASE_TABLE}_${seed} \
#         --data-seed $seed \
#         --max-epochs 10 \
#         --batch-size 64 \
#         --num-workers 10 \
#         --devices $DEVICE \
#         --max-lr 0.0001 \
#         --weight-decay 0.0001 \
#         --limit-val-batches 0 \
#         --skip-val \
#         --skip-test \
#         >> nohup_noise_seed${seed}.out 2>&1
#     echo "seed $seed done"
# done

# echo "=== Phase 1 complete ==="

# ---------------------------------------------------------------------------
# Phase 2 — noise correction
# ---------------------------------------------------------------------------

echo "=== Phase 2: noise correction ==="

$VENV/vce-correct \
    --experiment-ids \
        ${BASE_TABLE}_1 \
        ${BASE_TABLE}_2 \
        ${BASE_TABLE}_3 \
    --seeds 1 2 3 \
    --base-table $BASE_TABLE \
    --train-source-table raw_train \
    --metadata-table metadata \
    --max-filter-frac 0.1
 

echo "=== Phase 2 complete ==="
echo "Tables written:"
echo "  ${BASE_TABLE}_corrected        — all samples, corrected labels"
echo "  ${BASE_TABLE}_filtered         — corrected + filtered flag"
echo "  ${BASE_TABLE}_corrected_train  — train split, corrected labels"
echo "  ${BASE_TABLE}_filtered_train   — train split, noisy samples removed"

# ---------------------------------------------------------------------------
# Phase 3 — metrics training (background)
# ---------------------------------------------------------------------------

echo "=== Phase 3: metrics training (background) ==="

nohup $VENV/vce-train \
    --max-epochs 10 \
    --batch-size 64 \
    --num-workers 30 \
    --experiment-id filtered_metrics_test_fi2 \
    --devices 2 \
    --max-lr 0.0001 \
    --weight-decay 0.0001 \
    --data-seed 42 \
    --table raw_measurement_test2_filtered \
    --measure-mode metrics \
    --pretrained \
    --limit-val-batches 0 \
    --skip-val \
    >> nohup_metrics.out 2>&1 &

echo "Phase 3 running in background (PID $!)"
echo "Follow progress: tail -f nohup_metrics.out"
