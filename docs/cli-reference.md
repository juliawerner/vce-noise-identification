# CLI reference

Three console scripts are installed by `poetry install`. All flags below are taken
directly from their argument parsers
([`tools/train.py`](../vce_labeling/tools/train.py),
[`tools/correct.py`](../vce_labeling/tools/correct.py),
[`tools/filter.py`](../vce_labeling/tools/filter.py)).

---

## `vce-train`

Trains the MobileNetV3 classifier. Two modes via `--measure-mode`:

- `noise` — train on all samples, record per-epoch noise features (pipeline Phase 1/4).
- `metrics` — standard train/eval on `<table>_train` vs. `raw_test` (pipeline Phase 6) - Can be adjusted to use a filtered_test set.

```
vce-train [OPTIONS]
```

### Experiment

| Flag | Default | Description |
|---|---|---|
| `--experiment-id` | `experiment` | Name for the output directory and result logs |
| `--output-dir` | `trained_models` | Root directory for all run artifacts |
| `--resume` | off | Resume from `checkpoints/last.ckpt` |
| `--skip-val` | off | Skip the post-training validation pass |
| `--skip-test` | off | Skip the post-training test pass |
| `--seed` | `1234` | Global seed (model init, dropout, …) |

### Trainer

| Flag | Default | Description |
|---|---|---|
| `--max-epochs` | `10` | Number of training epochs |
| `--devices` | auto | GPU indices, e.g. `--devices 0 1` |
| `--accelerator` | `auto` | PyTorch Lightning accelerator |
| `--precision` | `32` | Floating-point precision |
| `--limit-val-batches` | `1.0` | Fraction of val batches; `0` skips validation during training |
| `--limit-test-batches` | `1.0` | Fraction of test batches |
| `--gradient-clip-val` | `0.0` | Gradient clipping (0 = disabled) |
| `--accumulate-grad-batches` | `1` | Gradient accumulation steps |
| `--fast-dev-run` | off | Run one train+val batch and exit (smoke test) |

### Model

| Flag | Default | Description |
|---|---|---|
| `--batch-size` | `64` | Samples per batch |
| `--num-workers` | `0` | DataLoader worker processes |
| `--pretrained` / `--no-pretrained` | `--pretrained` | Load ImageNet weights via timm, recommended |
| `--drop-rate` | `0.3` | Dropout rate in the classifier head |
| `--drop-path-rate` | `0.2` | Stochastic-depth drop-path rate |
| `--anomaly-weight` | `1.0` | Class weight for anomaly in CrossEntropy (1.0 = none). Only used when `--loss-function=cross_entropy` |
| `--loss-function` | `cross_entropy` | `cross_entropy` or `hu_loss`. `hu_loss` = class-balanced Focal + homoscedastic uncertainty (reproduces the reference) |
| `--focal-alpha NORMAL ANOMALY` | `559 100` | Per-class counts for effective-number balancing in Focal loss |

### Optimizer & scheduler

| Flag | Default | Description |
|---|---|---|
| `--lr` | `0.001` | Base learning rate (AdamW) |
| `--weight-decay` | `1e-5` | AdamW weight decay |
| `--max-lr` | = `--lr` | Peak LR for OneCycleLR |
| `--pct-start` | `0.3` | Fraction of steps spent warming up |

### Dataset

| Flag | Default | Description |
|---|---|---|
| `--table` | `metadata` | DuckDB table (prefix). In metrics mode, `_train` is appended automatically |
| `--measure-mode` | `noise` | `noise` (Phase 1/4) or `metrics` (Phase 6) |
| `--save-latents` | off | In `noise` mode, also store the 1024-d pre-logits embedding per sample in the `_latents` table (`latent FLOAT[]`). Adds ~14 GB/table over the full dataset |
| `--data-seed` | `1` | Seed for dataset split / noise run; part of the noise table name |
| `--database-path` | auto | Path to `galar.db` (for reading images/labels) |
| `--data-folder` | `/data/galar/images` | Root folder for image files (or `GALAR_IMAGES` env var) |
| `--resolution` | `224` | Resize images to this square resolution |
| `--database` | `galar` | Database name prefix for noise-output tables |

---

## `vce-correct`

Phase 2: detect and correct noisy labels from 3 noise-measurement runs. Writes
`<base>_corrected`, `<base>_filtered`, `<base>_corrected_train`,
`<base>_filtered_train`.

| Flag | Default | Description |
|---|---|---|
| `--experiment-ids ID1 ID2 ID3` | required | The 3 noise-run experiment ids |
| `--seeds S1 S2 S3` | `1 2 3` | Data-seeds used for the 3 runs |
| `--base-table` | `raw` | Prefix for output tables |
| `--metadata-table` | `metadata` | Table with `filename` + `pathologie` |
| `--train-source-table` | `raw_train` | Table with `filename` + `file_path` for building train splits |
| `--database-path` | auto | Path to `galar.db` |
| `--p-seed` | `123` | Random seed for the detection model |
| `--max-filter-frac` | `0.5` | Cap on fraction of samples filtered out. Lower (e.g. `0.05`) to keep more data |
| `--max-correct-frac` | `0.5` | Cap on fraction of labels relabeled (`k1`). Lower (e.g. `0.01`) for gentler correction |

> Note the table-name convention: a run launched with
> `--experiment-id <BASE>_<seed> --data-seed <seed>` produces the table
> `<BASE>_<seed>_<seed>`, and `vce-correct` reconstructs that name from
> `--experiment-ids` + `--seeds`.

---

## `vce-filter`

Standalone filtering stage for the **two-round** pipeline (Phase 5). Consumes a
*second* set of noise runs taken on the already-corrected labels, then removes the
top-`k2` residually-noisy frames. Writes `<base>_filtered`, `<base>_filtered_train`.

| Flag | Default | Description |
|---|---|---|
| `--experiment-ids ID1 ID2 ID3` | required | The 3 second-round (corrected-label) noise-run ids |
| `--seeds S1 S2 S3` | `4 5 6` | Data-seeds for the second-round runs |
| `--base-table` | `raw` | Prefix; reads `<base>_corrected`, writes `<base>_filtered[_train]` |
| `--corrected-table` | `<base>_corrected` | Table holding the corrected labels |
| `--metadata-table` | `metadata` | Table with `filename` + `pathologie` |
| `--train-source-table` | `raw_train` | Table with `filename` + `file_path` for the train split |
| `--database-path` | auto | Path to `galar.db` |
| `--p-seed` | `123` | Random seed for the detection model |
| `--max-filter-frac` | `0.5` | Cap on fraction filtered out. Reference uses `0.05` |

---

## Reported metrics

`vce-train --measure-mode metrics` reports the following on `raw_test`, all
**macro-averaged** across classes:

| Metric | Description |
|---|---|
| `test_accuracy` | Overall accuracy |
| `test_f1` | Macro F1 score |
| `test_precision` | Macro precision |
| `test_recall` | Macro recall |
| `test_loss` | Loss on the test set |

Results are appended to `results.log` (human-readable) and `history.jsonl`
(machine-readable, with git commit hash), see
[architecture.md](architecture.md#output-structure).
