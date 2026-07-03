# Architecture

vce-noise-identification is a small package with a Lightning module wrapping a timm model, a
DuckDB-backed dataset, the noise-feature bookkeeping, and the mislabel detection. The three CLI tools are thin wrappers over these.

## Pipeline data flow

Everything flows through a single DuckDB file (named `galar.db`). The three CLI tools
read and write tables in it; image pixels are loaded from disk on demand. The
diagram shows the two-round cleaning pipeline (see [pipeline.md](pipeline.md)).

```mermaid
flowchart TD
    subgraph disk["Image store (GALAR_IMAGES)"]
        IMG["frame_*.PNG"]
    end

    subgraph db["galar.db (DuckDB)"]
        META["metadata<br/>(raw labels)"]
        RAWTRAIN["raw_train / raw_test"]
        N1["&lt;base&gt;_&lt;seed&gt;<br/>+ _latents&nbsp;×3<br/><i>round-1 noise</i>"]
        CORR["&lt;base&gt;_corrected<br/>+ _corrected_train"]
        N2["&lt;base&gt;_corrected_measurement<br/>+ _latents&nbsp;×3<br/><i>round-2 noise</i>"]
        FILT["&lt;base&gt;_filtered<br/>+ _filtered_train"]
    end

    subgraph train["vce-train (Lightning)"]
        DS["GalarDataset"]
        MOD["VCEModule<br/>MobileNetV3Small + hu_loss"]
        ACC["_NoiseAccumulator<br/>loss/conf/entropy/forget"]
    end

    META -->|"P1: noise mode"| DS
    IMG --> DS
    DS --> MOD --> ACC
    ACC -->|"per-epoch features"| N1

    N1 -->|"P2: vce-correct<br/>detect → relabel top-k1"| CORR
    META --> CORR

    CORR -->|"P3: join video/frame<br/>P4: noise mode"| N2
    IMG --> N2
    N2 -->|"P5: vce-filter<br/>detect → drop top-k2"| FILT
    CORR --> FILT

    FILT -->|"P6: metrics mode"| TRAINF["vce-train<br/>train on _filtered_train"]
    RAWTRAIN -.->|file_path lookup| TRAINF
    RAWTRAIN -.->|eval| TEST["raw_test → test_f1"]
    TRAINF --> TEST
```

Detection internals for the **vce-correct** / **vce-filter** boxes:

```mermaid
flowchart LR
    IN["3 noise runs<br/>(loss, conf, entropy,<br/>forget, gmm_pred, preds)"]
    IN --> AGG["SQL aggregate + normalize<br/>(_load_data)"]
    AGG --> D1["3-component GMM<br/>on per-sample loss"]
    D1 --> NP["noise_prob<br/>(normalised GMM score − model_conf)"]
    NP --> K["find_optimal_k<br/>(FCF error bounds)"]
    K --> OUT["k1 = relabel count<br/>k2 = filter count"]
```

## Source-file map

| Component | File | Role |
|---|---|---|
| `MobileNetV3Small` | [`model.py`](../vce_labeling/model.py) | timm `mobilenetv3_small_075` wrapper; exposes `.backbone` and `name` |
| `GalarDataset` | [`dataset.py`](../vce_labeling/dataset.py) | DuckDB-backed dataset; `splits()` builds train/val/test for both modes; returns `{data, labels, metadata}` dicts |
| `VCEModule` | [`module.py`](../vce_labeling/module.py) | Lightning module: train/val/test steps, optimizer/scheduler, metrics, per-epoch noise accumulation |
| `FocalLoss`, `HULoss` | [`loss.py`](../vce_labeling/loss.py) | Class-balanced Focal loss + homoscedastic-uncertainty wrapper (`hu_loss`) |
| `vision_collate_fn` | [`collate.py`](../vce_labeling/collate.py) | Collates dict-based batches into batched tensors |
| noise features | [`noise_features.py`](../vce_labeling/noise_features.py) | Per-epoch noise-feature scoring + end-of-run prediction saving to DuckDB |
| detector | [`noise_detection.py`](../vce_labeling/noise_detection.py) | `gmm_prediction` — 3-component GMM on per-sample loss (the only detector the decision uses) |
| FCF bounds | [`correction_utils.py`](../vce_labeling/correction_utils.py) | Error-bound math; `find_optimal_k`, `run_noise_cleaning` |
| `train()` | [`train.py`](../vce_labeling/train.py) | Trainer setup, checkpointing, plotting, result serialization |
| `vce-train` | [`tools/train.py`](../vce_labeling/tools/train.py) | Argument parser / entry point |
| `vce-correct` | [`tools/correct.py`](../vce_labeling/tools/correct.py) | Phase 2: load → detect → correct → write tables |
| `vce-filter` | [`tools/filter.py`](../vce_labeling/tools/filter.py) | Phase 5: load round-2 → detect → filter → write tables |

## Model

`mobilenetv3_small_075` from timm, with a 2-class head. Defaults: `drop_rate=0.3`,
`drop_path_rate=0.2`, `pretrained=True`. The 1024-d pre-logits vector (the classifier's
input, exposed via `MobileNetV3Small.forward_features`) is what the `_latents` tables
hold when `--save-latents` is passed; by default only the prediction + confidence are
persisted (see [dataset.md](dataset.md)).

## Losses

[`loss.py`](../vce_labeling/loss.py) implements two losses used by the measurement pipeline:

- **`FocalLoss`** — class-balanced focal loss ([Cui et al.](https://arxiv.org/abs/1901.05555),
  effective-number reweighting). `alpha` given as per-class counts `[normal, anomaly]` (default
  `[559, 100]`) is converted to effective-number weights; `gamma=2.0`. Returns
  `(mean_loss, per_sample_loss)` so the module can log per-sample loss for noise
  measurement.
- **`HULoss`** — single-task homoscedastic-uncertainty weighting ([Kendall et al.](https://arxiv.org/abs/1705.07115)):
  `exp(-log_var)·loss + log_var` with a learnable `log_var`, self-calibrating the
  loss scale.

`--loss-function hu_loss` wraps Focal in HU. This is the reference configuration for
**noise measurement** — plain cross-entropy inflates minority-class loss and makes
the GMM over-filter real anomalies. `--loss-function cross_entropy` (optionally with
`--anomaly-weight`) is the plain baseline. The wiring is in `VCEModule.setup` and
`VCEModule._compute_loss`.

## Optimizer & schedule

AdamW (`betas=(0.9, 0.999)`, `eps=1e-8`) with a `OneCycleLR` schedule stepped per
batch (`max_lr` peak, cosine anneal, `pct_start` warmup). Configured in
`VCEModule.configure_optimizers`.

## Noise-feature internals

Within an epoch, `_NoiseAccumulator` (in [`module.py`](../vce_labeling/module.py))
collects per-sample loss, max confidence, entropy, and the learned/forgotten flags
across batches. At epoch end `save_epoch_noise_features` fits a 2-component GMM on
the loss, computes the `sample_forget` flag against the previous epoch, and appends a
row per frame to `<experiment_id>_<seed>`. At run end `save_latent_vectors` does one
inference pass and writes predictions to `<experiment_id>_<seed>_latents`.

The `vce-correct`/`vce-filter` SQL (in their `_load_data`) aggregates these three
runs into normalized features and an empirical-error estimate, which
`_run_detection` turns into the GMM `noise_prob` score and `run_noise_cleaning` turns
into the optimal `k1`/`k2`.

## Data augmentation

Currently only `Resize` + `ToTensor` is applied to both train and eval (see
`GalarDataset.splits`). Heavier augmentation (flips, rotation, color jitter) needed
more than 10 epochs to converge on the imbalanced data and is disabled for now.

## Output structure

Each `vce-train` run writes to `<output-dir>/<experiment-id>/mobilenet_v3_small/`:

```
checkpoints/          # epoch-level checkpoints + last.ckpt
logs/
  metrics.csv         # per-step metrics (loss, F1, accuracy, …)
  hparams.yaml        # full hyperparameter snapshot
loss_curves.png       # train/val loss plot
val_results.json      # post-training validation metrics
test_results.json     # post-training test metrics
results.log           # human-readable metric tables (appended on resume)
<experiment_id>_cnn_train_output   # CSV: predictions + labels (last epoch, train)
<experiment_id>_cnn_val_output     # CSV: predictions + labels (last epoch, val)
<experiment_id>_cnn_test_output    # CSV: predictions + labels (test)
```

A `history.jsonl` is written one level above `<experiment-id>/` and accumulates
results across all runs, each record tagged with stage, experiment, date, seed, and
the git commit hash (`_git_version`).


