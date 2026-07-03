# Dataset & database

All labels, splits, and intermediate noise features are stored in a single DuckDB
file, `galar.db`, in the repo root. The images from the [Galar dataset](https://doi.org/10.1038/s41597-025-05112-7)
themselves need to be downloaded first and the dataset path adjusted
(default `/data/galar/images`). Every command reads and writes tables in this one
database, there are no CSV side-channels for the core pipeline.

## Classes

The task is binary. The raw `pathologie` (=pathology) column is mapped to two classes:

| `pathologie` value | Class |
|---|---|
| `none` | `normal` |
| anything else | `anomaly` |

Class index order is `["normal", "anomaly"]` (defined in
[`dataset.py`](../vce_labeling/dataset.py), `GalarDataset.CLASSES`). The dataset is
heavily imbalanced toward `normal`, which is why pretrained weights and the
class-balanced `hu_loss` matter (see [architecture.md](architecture.md)).

## Image folder layout

Two different path conventions are used depending on the mode:

- **Noise mode** builds paths from `video_num` / `frame_num`:
  `<GALAR_IMAGES>/<video_num>/frame_<frame_num:06d>.PNG`
- **Metrics mode** uses the `file_path` column stored in the split tables,
  joined onto `<GALAR_IMAGES>`.

Override the root with `GALAR_IMAGES` (env var) or `--data-folder` (per command).

## Core tables (already provided)

These must exist before you run anything. They are the ground truth the pipeline
starts from and are already provided in this repository.

### `metadata` — every frame in the dataset

| Column | Type | Description |
|---|---|---|
| `filename` | VARCHAR | Unique frame id (join key everywhere) |
| `video_num` | INTEGER | Capsule study / video number |
| `frame_num` | INTEGER | Frame index within the video |
| `technical` | VARCHAR | Technical annotation |
| `section_mark` | VARCHAR | Anatomical section marker |
| `section` | VARCHAR | Anatomical section |
| `pathologie` | VARCHAR | Raw pathology label (`none` ⇒ normal) |

### `raw_train` / `raw_test` — the official split

| Column | Type | Description |
|---|---|---|
| `filename` | VARCHAR | Join key into `metadata` |
| `file_path` | VARCHAR | Path to the image, relative to `GALAR_IMAGES` |
| `label` | VARCHAR | `normal` or `anomaly` |

`raw_test` is the **fixed evaluation set** — every `--measure-mode metrics` run
reports its metrics on `raw_test`, regardless of which training table is used.
This matches the original Galar test set and makes the results comparable to all publications using this set, e.g. as in https://arxiv.org/pdf/2507.23479, https://ieeexplore.ieee.org/document/11253055 and https://arxiv.org/pdf/2602.06938e.

## Tables the pipeline creates

Names are built from a `--base-table` prefix (`BASE` below) and a per-run
`experiment-id`/`seed`. See [pipeline.md](pipeline.md) for who writes what.

### Per-run noise features — `<experiment_id>_<seed>`

Written once per epoch by `vce-train --measure-mode noise`.

| Column | Description |
|---|---|
| `epoch_num` | Epoch index |
| `filename` | Frame id |
| `max_conf` | Maximum softmax confidence |
| `entropy` | Prediction entropy |
| `loss` | Per-sample training loss |
| `sample_learned` | Correctly classified this epoch |
| `sample_forget` | Correct last epoch, wrong this epoch |
| `gmm_pred` | 2-component GMM on loss; `true` ⇒ likely noisy |

> **Naming note:** the driver scripts set `--experiment-id <BASE>_<seed>` *and*
> `--data-seed <seed>`, so the table ends up named `<BASE>_<seed>_<seed>`
> (e.g. `raw_measurement_20260625_1_1`). That is expected.

### Per-run predictions — `<experiment_id>_<seed>_latents`

Written once at the end of a noise run.

| Column | Description |
|---|---|
| `filename` | Frame id |
| `pred` | Model prediction (boolean; `true` ⇒ anomaly) |
| `max_conf` | Maximum softmax confidence |
| `latent` | `FLOAT[]`, 1024-d pre-logits embedding — **only present with `--save-latents`** |

> Despite the `_latents` name, no embedding is stored by default — only `pred` and
> `max_conf` are consumed downstream. Pass `--save-latents` to `vce-train` to also
> store the 1024-d pre-logits vector in a `latent FLOAT[]` column (for latent-space
> detectors); this adds ≈14 GB per table over the full dataset, so it is off by
> default. See `save_latent_vectors` in
> [`noise_features.py`](../vce_labeling/noise_features.py).

### Correction / filtering outputs

| Table | Written by | Contents |
|---|---|---|
| `<BASE>_corrected` | `vce-correct` | All samples; labels flipped for top-`k1` noisy candidates, plus `corrected` flag |
| `<BASE>_filtered` | `vce-correct` or `vce-filter` | Same + `filtered` boolean (top-`k2` marked for removal) |
| `<BASE>_corrected_train` | `vce-correct` | Train split with corrected labels (`filename`, `file_path`, `label`) |
| `<BASE>_filtered_train` | `vce-correct` or `vce-filter` | Train split with filtered samples removed |
| `<BASE>_corrected_full` | `run_full_pipeline.zsh` (Phase 3) | Corrected labels re-joined with `video_num`/`frame_num` for the round-2 noise measurement |

`<BASE>_corrected_train` and `<BASE>_filtered_train` are the tables 
`vce-train --measure-mode metrics --table <BASE>_corrected` / `<BASE>_filtered` are pointed at
at. The metrics mode automatically appends `_train` for training and uses `raw_test`
for evaluation.

## Inspecting the database

```bash
.venv/bin/python - <<'PY'
import duckdb
con = duckdb.connect("galar.db", read_only=True)
print(con.sql("SELECT table_name FROM information_schema.tables ORDER BY table_name").df())
print(con.sql("DESCRIBE metadata").df())
PY
```
