# The noisy-label cleaning pipeline

This implementation was used in the publication **Reliable Mislabel Detection for Video Capsule Endoscopy Data** [arXiv:2602.06938](https://arxiv.org/abs/2602.06938) to identify potential falsely labeled VCE images and either correct or filter them.
To reproduce the rsults use:
- `run_full_pipeline.zsh`: correction and filtering each get their
  *own* measurement round. The second round measures noise on the **already
  corrected** labels, so the residual-noise estimate keeps dropping instead of
  stalling.

This is described in more detail in the following.

## Overview

![Mislabel correction pipeline: 1. uncleaned dataset, 2. three CNN trainings with subsequent GMM training, 3. correction of k^c labels based on noise reduction, 4. new training to assess the noise probability, 5. filtering k^f mislabeled data samples.](images/figure2_pipeline.png)

*Figure 2: Mislabel correction pipeline: 1. uncleaned dataset, 2. three CNN trainings
with subsequent GMM training, 3. correction of k<sup>c</sup> labels based on noise
reduction, 4. new training to assess the noise probability, 5. filtering k<sup>f</sup>
mislabeled data samples.* The phases below implement this as two measurement rounds.

```
Phase 1   Round-1 noise measurement   (3 seeds, on raw labels)        vce-train --measure-mode noise
Phase 2   Correction                  → <BASE>_corrected[_train]       vce-correct
Phase 3   Build round-2 input table   (corrected labels + video/frame) (SQL join)
Phase 4   Round-2 noise measurement   (3 seeds, on corrected labels)   vce-train --measure-mode noise
Phase 5   Filtering                   → <BASE>_filtered[_train]        vce-filter
Phase 6   Final metrics training      → trained_models/<METRICS_ID>/   vce-train --measure-mode metrics
```

## Phase 1 — Round-1 noise measurement

Train the measurement model on **all** frames (no split). After every epoch the
per-sample noise features and end-of-run predictions are written to `galar.db`
(see [dataset.md](dataset.md) for the table schemas). Run it three times with
different seeds to average out training randomness.

```bash
vce-train --measure-mode noise --table metadata \
          --experiment-id raw_measurement_1 --data-seed 1 \
          --max-epochs 10 --loss-function hu_loss \
          --devices 3 --skip-val --skip-test
```

> **Use `hu_loss` for measurement.** Plain cross-entropy lets the minority anomaly
> class grow extreme per-sample loss, which the downstream GMM then mistakes for
> label noise and over-filters real anomalies. `hu_loss` (class-balanced Focal +
> homoscedastic-uncertainty weighting) keeps per-sample loss bounded and balanced,
> reproducing the reference behavior. See [architecture.md](architecture.md#losses).

> **Single GPU for noise runs.** Latent/prediction saving only captures rank-0
> samples under multi-GPU; run noise measurement on one device for complete tables.

## Phase 2 — Correction (`vce-correct`)

Aggregates the three round-1 runs, scores each frame with the loss-distribution GMM,
computes the optimal correction size `k1` and filtering size `k2` via the FCF error
bounds, flips the labels of the top-`k1` most-likely-noisy frames, and writes the
corrected tables.

```bash
vce-correct --experiment-ids raw_measurement_1 raw_measurement_2 raw_measurement_3 \
            --seeds 1 2 3 --base-table raw \
            --train-source-table raw_train --metadata-table metadata \
            --max-filter-frac 0.05 --max-correct-frac 0.01
```

Outputs: `<BASE>_corrected`, `<BASE>_filtered`, `<BASE>_corrected_train`,
`<BASE>_filtered_train`. In the two-round flow we only use `<BASE>_corrected[_train]`
from this step — filtering is redone in Phase 5 on fresh measurements.

## Phase 3 — Build the round-2 input table

`vce-train --measure-mode noise` needs `video_num`, `frame_num`, and the label.
`<BASE>_corrected` has the corrected label but not the video/frame columns, so the
pipeline joins it back onto `metadata` into `<BASE>_corrected_full`. This is a small
SQL step done inline by `run_full_pipeline.zsh`.

## Phase 4 — Round-2 noise measurement

Same as Phase 1, but the input table is `<BASE>_corrected_full` (corrected labels)
and different seeds (4, 5, 6). Because predictions are now compared against the
*corrected* labels, the recorded `avg_empirical_error` reflects how much noise
*survived* correction.

## Phase 5 — Filtering (`vce-filter`)

Consumes the three round-2 runs. It re-estimates noise on the corrected labels and
removes the top-`k2` frames that still look noisy, writing `<BASE>_filtered` and
`<BASE>_filtered_train`.

```bash
vce-filter --experiment-ids raw_corrected_measurement_4 raw_corrected_measurement_5 raw_corrected_measurement_6 \
           --seeds 4 5 6 --base-table raw \
           --corrected-table raw_corrected --train-source-table raw_train \
           --max-filter-frac 0.05
```

The difference from `vce-correct`'s filtering: frames are sorted by `noise_prob`
(not `noise_prob − model_conf`), matching the reference `noise_filtering.py`, because
filtering's objective is to minimize residual noise among the *kept* samples.

> **`--max-filter-frac` matters.** It caps the fraction of frames that may be
> dropped. The default `0.5` is permissive; the reference runs use `0.05`. A value
> that is too high lets the filter saturate and remove 35–43 % of the anomaly class.

## Phase 6 — Final metrics training

Two runs sharing one gate, so you can attribute the F1 gain to relabeling vs.
sample removal:

- **6a — corrected only:** `vce-train --measure-mode metrics --table <BASE>_corrected`
- **6b — corrected + filtered:** `vce-train --measure-mode metrics --table <BASE>_filtered`

Both read `<table>_train` for training and `raw_test` for evaluation. Use
`--pretrained` — it is the single biggest factor in final F1.

```bash
vce-train --measure-mode metrics --table raw_filtered --pretrained \
          --experiment-id filtered_metrics --max-epochs 10 \
          --batch-size 64 --num-workers 30 --devices 2 \
          --max-lr 0.0001 --weight-decay 0.0001 --loss-function hu_loss \
          --data-seed 42 --limit-val-batches 0 --skip-val
```

## Results

Running the full two-round pipeline on the Galar dataset reproduces the numbers
reported in the publication. The table below is **Table II** from
[arXiv:2602.06938](https://arxiv.org/abs/2602.06938) — the *this work* rows are the
output of Phase 6, with the `Cleaned dev set` / `Cleaned test set` columns naming
which artifact (`Corrected` from Phase 2, `Filtered` from Phase 5) each run was
trained and evaluated on.

*Anomaly detection results on the Galar dataset before and after dataset cleaning
compared to existing baselines.*

| Cleaned dev set | Cleaned test set | Accuracy | F1-Score | Precision | Sensitivity | ∅ max. confidence |
|---|---|---|---|---|---|---|
| Uncleaned ([ensemble baseline][embc25]) | Uncleaned | 87.28 | 37.01 | 26.59 | 60.88 | – |
| Uncleaned ([multi-task baseline][miccai25]) | Uncleaned | 87.70 | 54.38 | 54.14 | 54.69 | – |
| **This work** | | | | | | |
| Uncleaned | Uncleaned | 90.99 | 53.70 | 54.69 | 53.32 | 0.85 |
| Corrected | Uncleaned | 91.48 | 64.23 | 63.80 | 64.69 | 0.89 |
| Filtered | Uncleaned | 93.83 | 71.58 | 73.03 | 70.34 | 0.96 |
| Filtered | Filtered | 91.72 | **73.67** | 89.88 | 68.05 | 0.96 |

The effect of correction on the latent space is visible in a t-SNE projection of the
measurement model's representations before and after relabeling:

![tSNE visualization of the latent representations before (first plot) and after (second plot) mislabel detection with corrected samples indicated (dark blue: anomaly → normal, black: normal → anomaly).](images/figure4_tsne.png)

*Figure 4: tSNE visualization of the latent representations before (first plot) and
after (second plot) mislabel detection with corrected samples indicated (dark blue:
anomaly → normal, black: normal → anomaly).*

[embc25]: https://arxiv.org/html/2602.06938v1#bib.bib25 "J. Werner et al., Enhanced anomaly detection for capsule endoscopy using ensemble learning strategies, EMBC 2025 (ref. [32] in arXiv:2602.06938)"
[miccai25]: https://arxiv.org/html/2602.06938v1#bib.bib40 "J. Werner et al., Seeing more with less: video capsule endoscopy with multi-task learning, MICCAI Workshop on Applications of Medical AI 2025 (ref. [31] in arXiv:2602.06938)"

## Driver scripts

| Script | Use |
|---|---|
| [`run_full_pipeline.zsh`](../run_full_pipeline.zsh) | The full two-round pipeline. Every artifact is date-tagged (`raw_measurement_<YYYYMMDD>_…`). Supports resuming via env vars. |
| [`run_pipeline_test.zsh`](../run_pipeline_test.zsh) | Single-round smoke test on a throwaway `_test` table prefix. |

### Resuming `run_full_pipeline.zsh`

Three env vars control resumption (see the header comment in the script):

| Var | Effect |
|---|---|
| `PIPELINE_DATE=20260620` | Reuse an earlier run's table tag instead of today's |
| `START_PHASE=N` | Skip phases `< N` (1…6) |
| `ROUND2_RUN_SEEDS="6"` | In Phase 4, (re)measure only these seeds |

```bash
# Resume the 20260620 run from the failed round-2 seed 6 onward
PIPELINE_DATE=20260620 START_PHASE=4 ROUND2_RUN_SEEDS=6 \
    nohup ./run_full_pipeline.zsh >> nohup_resume_20260620.out 2>&1 &
```

Other tunables at the top of the script: `NOISE_GPU`, `METRICS_GPUS`,
`PARALLEL_SEEDS`, `MAX_EPOCHS`, `BATCH`, `MAX_LR`, `WEIGHT_DECAY`,
`MAX_FILTER_FRAC`, `MAX_CORRECT_FRAC`, `LOSS_FUNCTION`.

## Detection (find more information in the EMBC 2026 publication)

[`noise_detection.py`](../vce_labeling/noise_detection.py) scores each sample with a
single detector, whose score becomes `noise_prob` in
[`correct.py`](../vce_labeling/tools/correct.py) / [`filter.py`](../vce_labeling/tools/filter.py):

| Detector | Operates on |
|---|---|
| `gmm_prediction` | 3-component GMM on average per-sample loss (highest-mean component = noisy) |

`_run_detection` normalises this GMM score to `[0, 1]`; `_apply_correction`/`_apply_filtering`
rank samples by `noise_prob` (offset by per-run `model_conf`). `find_optimal_k` then
sweeps every candidate `k` and returns the `k1`/`k2` that minimize the correction /
filtering error bounds.
