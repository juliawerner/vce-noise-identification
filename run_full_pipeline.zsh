#!/usr/bin/env zsh
# =============================================================================
# Full noisy-label cleaning pipeline (FCF, arXiv:2602.06938) — two-round variant
#
#   Phase 1  Round-1 noise measurement   (3 seeds, on raw labels)
#   Phase 2  Correction (vce-correct)     -> <BASE>_corrected[_train]
#   Phase 3  Build round-2 input table    (corrected labels + video/frame meta)
#   Phase 4  Round-2 noise measurement    (3 seeds, on corrected labels)
#   Phase 5  Filtering (vce-filter)        -> <BASE>_filtered[_train]
#   Phase 6  Final metrics training        -> trained_models/<METRICS_ID>/
#
# Every artefact is tagged with the current date, e.g. raw_measurement_20260615_1.
# Launch unattended with:   nohup ./run_full_pipeline.zsh >> nohup_full_${(%):-%D{%Y%m%d}}.out 2>&1 &
# =============================================================================

set -e  # abort on first error

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
VENV="$(dirname $0)/.venv/bin"
DB="$(dirname $0)/galar.db"

# Resume controls (env-overridable; defaults give a normal full run):
#   PIPELINE_DATE=20260620   reuse an earlier run's table tag instead of today's
#   START_PHASE=N            skip phases < N (1..6); default 1 = run everything
#   ROUND2_RUN_SEEDS="6"     in phase 4, (re)measure only these seeds. The full
#                            ROUND2_SEEDS set is still used by phase-5 filtering.
# Example — resume the 20260620 run from the failed round-2 seed 6 onward:
#   PIPELINE_DATE=20260620 START_PHASE=4 ROUND2_RUN_SEEDS=6 \
#       nohup ./run_full_pipeline.zsh >> nohup_resume_20260620.out 2>&1 &
DATE=${PIPELINE_DATE:-$(date +%Y%m%d)}   # -> 20260622 (override to resume)
START_PHASE=${START_PHASE:-1}
BASE="raw_measurement_${DATE}"       # prefix for all cleaning tables
METRICS_ID="filtered_metrics_${DATE}"
CORRECTED_METRICS_ID="corrected_metrics_${DATE}"

ROUND1_SEEDS=(1 2 3)                 # data-seeds for round-1 measurement
ROUND2_SEEDS=(4 5 6)                 # full round-2 seed set (used by filtering)
# Seeds to actually (re)run in phase 4. Defaults to the full set; override via
# the ROUND2_RUN_SEEDS env var (space-separated) to resume only some seeds.
if [[ -n ${ROUND2_RUN_SEEDS:-} ]]; then
    ROUND2_RUN_SEEDS=(${=ROUND2_RUN_SEEDS})   # split env string "4 6" -> (4 6)
else
    ROUND2_RUN_SEEDS=($ROUND2_SEEDS)
fi
NOISE_GPU=3                         # single GPU for the noise runs
METRICS_GPUS=3                      # GPU for the final metrics run
# Run a round's seeds one-at-a-time (0) or concurrently on one GPU (1).
# Sequential is the safe default: 3 concurrent runs blow past the ~100 GB
# per-session memory cap (page cache + latents + workers) and get OOM-killed.
PARALLEL_SEEDS=0

MAX_EPOCHS=10
BATCH=64
NOISE_WORKERS=10
METRICS_WORKERS=30
MAX_LR=0.0001
WEIGHT_DECAY=0.0001
MAX_FILTER_FRAC=0.05                 # cap on fraction of samples filtered out
                                     # (was 0.1, which the filter saturated and
                                     #  removed ~35-43% of the anomaly class;
                                     #  hannah's reference removed only ~4.8%)
MAX_CORRECT_FRAC=0.5                 # cap on fraction of labels RELABELED (k1).
                                     # 0.5 = effectively uncapped: the FCF bound
                                     # picks the optimum (~3% here). This is the
                                     # setting that gives filtered F1 ~0.71; a low
                                     # cap (e.g. 0.01) starves correction, leaving
                                     # mislabeled anomalies for the filter to
                                     # over-remove and dropping F1 to ~0.67.
# Loss for the noise-measurement + final metrics runs. hu_loss (class-balanced
# Focal + homoscedastic uncertainty) reproduces the hannah reference pipeline;
# plain cross_entropy inflates minority-class loss and makes the GMM over-filter
# anomalies. See investigation notes — keep hu_loss to match the >70% F1 runs.
LOSS_FUNCTION=hu_loss

# The 192-core host exceeds OpenBLAS's 128-thread build limit; cap it so the
# sklearn-heavy correction/filter steps don't abort (see earlier run failure).
export OPENBLAS_NUM_THREADS=64 OMP_NUM_THREADS=64 MKL_NUM_THREADS=64 NUMEXPR_NUM_THREADS=64

echo "############################################################"
echo "# Full pipeline  base=${BASE}  metrics=${METRICS_ID}"
echo "############################################################"

# ---------------------------------------------------------------------------
# Helper: run all seeds of one measurement round concurrently on a single GPU.
#   These runs are data-loading bound, so several share one GPU's idle time.
#   Each seed writes its own log; we wait on every PID and abort if any fails.
#   Args: <label> <input-table> <experiment-id-prefix> <seed...>
# ---------------------------------------------------------------------------
_noise_run() {  # <seed> <input-table> <experiment-id-prefix> [background]
    local seed=$1 table=$2 prefix=$3
    $VENV/vce-train \
        --measure-mode noise \
        --table $table \
        --experiment-id ${prefix}_${seed} \
        --data-seed $seed \
        --max-epochs $MAX_EPOCHS \
        --batch-size $BATCH \
        --num-workers $NOISE_WORKERS \
        --devices $NOISE_GPU \
        --max-lr $MAX_LR \
        --weight-decay $WEIGHT_DECAY \
        --loss-function $LOSS_FUNCTION \
        --limit-val-batches 0 \
        --skip-val \
        --skip-test \
        >> nohup_${prefix}_seed${seed}.out 2>&1
}

run_round() {
    local label=$1 table=$2 prefix=$3
    shift 3
    local seeds=($@)

    if [[ $PARALLEL_SEEDS -eq 0 ]]; then
        # --- sequential: one seed at a time (safe under the memory cap) ---
        for seed in $seeds; do
            echo "--- ${label} seed ${seed} -> gpu ${NOISE_GPU} [sequential] (log nohup_${prefix}_seed${seed}.out) ---"
            if ! _noise_run $seed $table $prefix; then
                echo "ERROR: ${label} seed ${seed} failed — see nohup_${prefix}_seed${seed}.out"
                exit 1
            fi
            echo "${label} seed ${seed} done"
        done
    else
        # --- parallel: all seeds share one GPU (faster, but memory-hungry) ---
        local pids=() seed_of=()
        for seed in $seeds; do
            echo "--- ${label} seed ${seed} -> gpu ${NOISE_GPU} [parallel] (log nohup_${prefix}_seed${seed}.out) ---"
            _noise_run $seed $table $prefix &
            pids+=($!)
            seed_of[$!]=$seed
        done
        local fail=0
        for pid in $pids; do
            if ! wait $pid; then
                echo "ERROR: ${label} seed ${seed_of[$pid]} (pid $pid) failed — see nohup_${prefix}_seed${seed_of[$pid]}.out"
                fail=1
            fi
        done
        [[ $fail -eq 0 ]] || exit 1
    fi
    echo "${label} complete"
}

# ---------------------------------------------------------------------------
# Helper: final metrics training on a cleaned table.
#   Args: <input-table> <experiment-id>
#   In metrics mode vce-train reads <table>_train for training and raw_test for
#   evaluation, so this works for both the corrected and filtered tables.
# ---------------------------------------------------------------------------
_metrics_run() {  # <input-table> <experiment-id>
    local table=$1 exp=$2
    $VENV/vce-train \
        --measure-mode metrics \
        --table $table \
        --experiment-id $exp \
        --pretrained \
        --max-epochs $MAX_EPOCHS \
        --batch-size $BATCH \
        --num-workers $METRICS_WORKERS \
        --devices $METRICS_GPUS \
        --max-lr $MAX_LR \
        --weight-decay $WEIGHT_DECAY \
        --loss-function $LOSS_FUNCTION \
        --data-seed 42 \
        --limit-val-batches 0 \
        --skip-val
}

# ---------------------------------------------------------------------------
# Phase 1 — Round-1 noise measurement (on raw labels), all seeds in parallel
# ---------------------------------------------------------------------------
if (( START_PHASE <= 1 )); then
    echo "=== Phase 1: round-1 noise measurement (parallel on gpu ${NOISE_GPU}) ==="
    run_round "round1" metadata $BASE $ROUND1_SEEDS
else
    echo "=== skip Phase 1 (START_PHASE=${START_PHASE}) ==="
fi

# ---------------------------------------------------------------------------
# Phase 2 — Correction
# ---------------------------------------------------------------------------
if (( START_PHASE <= 2 )); then
    echo "=== Phase 2: correction (vce-correct) ==="
    $VENV/vce-correct \
        --experiment-ids ${BASE}_${ROUND1_SEEDS[1]} ${BASE}_${ROUND1_SEEDS[2]} ${BASE}_${ROUND1_SEEDS[3]} \
        --seeds $ROUND1_SEEDS \
        --base-table $BASE \
        --train-source-table raw_train \
        --metadata-table metadata \
        --max-filter-frac $MAX_FILTER_FRAC \
        --max-correct-frac $MAX_CORRECT_FRAC
else
    echo "=== skip Phase 2 (START_PHASE=${START_PHASE}) ==="
fi

# ---------------------------------------------------------------------------
# Phase 3 — Build round-2 measurement input (corrected labels + video/frame)
#   vce-train --measure-mode noise needs video_num, frame_num AND noisy_label.
#   <BASE>_corrected has the corrected noisy_label but no video/frame columns,
#   so join it back onto metadata.
# ---------------------------------------------------------------------------
CORR_FULL="${BASE}_corrected_full"
if (( START_PHASE <= 3 )); then
echo "=== Phase 3: build corrected-measurement input table ==="
$VENV/python - "$DB" "$BASE" "$CORR_FULL" <<'PY'
import sys, duckdb
db, base, out = sys.argv[1], sys.argv[2], sys.argv[3]
con = duckdb.connect(db)
con.execute(f"""
    CREATE OR REPLACE TABLE {out} AS
    SELECT m.filename, m.video_num, m.frame_num, c.noisy_label
    FROM metadata m
    INNER JOIN {base}_corrected c ON m.filename = c.filename
    ORDER BY m.filename ASC
""")
n = con.execute(f"SELECT COUNT(*) FROM {out}").fetchone()[0]
print(f"wrote {out} ({n} rows)")
con.close()
PY
else
    echo "=== skip Phase 3 (START_PHASE=${START_PHASE}) ==="
fi

# ---------------------------------------------------------------------------
# Phase 4 — Round-2 noise measurement (on corrected labels)
# ---------------------------------------------------------------------------
if (( START_PHASE <= 4 )); then
    echo "=== Phase 4: round-2 noise measurement (corrected labels, gpu ${NOISE_GPU}); seeds: ${ROUND2_RUN_SEEDS} ==="
    run_round "round2" $CORR_FULL ${BASE}_corrected_measurement $ROUND2_RUN_SEEDS
else
    echo "=== skip Phase 4 (START_PHASE=${START_PHASE}) ==="
fi

# ---------------------------------------------------------------------------
# Phase 5 — Filtering (uses the round-2 measurements on corrected labels)
# ---------------------------------------------------------------------------
if (( START_PHASE <= 5 )); then
    echo "=== Phase 5: filtering (vce-filter) ==="
    $VENV/vce-filter \
        --experiment-ids \
            ${BASE}_corrected_measurement_${ROUND2_SEEDS[1]} \
            ${BASE}_corrected_measurement_${ROUND2_SEEDS[2]} \
            ${BASE}_corrected_measurement_${ROUND2_SEEDS[3]} \
        --seeds $ROUND2_SEEDS \
        --base-table $BASE \
        --corrected-table ${BASE}_corrected \
        --metadata-table metadata \
        --train-source-table raw_train \
        --max-filter-frac $MAX_FILTER_FRAC
    echo "Cleaning complete. Final training table: ${BASE}_filtered_train"
else
    echo "=== skip Phase 5 (START_PHASE=${START_PHASE}) ==="
fi

# ---------------------------------------------------------------------------
# Phase 6 — Final metrics training. Two runs sharing the same gate:
#   6a  corrected-only  (relabeled, NOT filtered) -> isolates correction
#   6b  filtered        (corrected AND filtered)  -> full cleaning result
# Comparing the two attributes the F1 gain to relabeling vs. sample filtering.
# ---------------------------------------------------------------------------
if (( START_PHASE <= 6 )); then
    echo "=== Phase 6a: metrics training (corrected, unfiltered) ==="
    _metrics_run ${BASE}_corrected ${CORRECTED_METRICS_ID}

    echo "=== Phase 6b: metrics training (filtered) ==="
    _metrics_run ${BASE}_filtered ${METRICS_ID}
else
    echo "=== skip Phase 6 (START_PHASE=${START_PHASE}) ==="
fi

echo "############################################################"
echo "# Pipeline complete."
echo "#   corrected results: trained_models/${CORRECTED_METRICS_ID}/mobilenet_v3_small/results.log"
echo "#   filtered  results: trained_models/${METRICS_ID}/mobilenet_v3_small/results.log"
echo "############################################################"
