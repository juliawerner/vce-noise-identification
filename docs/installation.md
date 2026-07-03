# Installation

vce-noise-identification is a Poetry project. Dependencies, including a CUDA build of
PyTorch, are pinned in [`pyproject.toml`](../pyproject.toml) and locked in
`poetry.lock`, so an install is completely reproducible.

## Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.10 – 3.11 | `>=3.10, <3.12` is enforced by `pyproject.toml` |
| CUDA | 12.8 | Matches the pinned `torch==2.7.0+cu128` / `torchvision==0.22.0+cu128` wheels |
| Poetry | ≥ 1.7 | Dependency manager and entry-point installer |
| NVIDIA GPU | ≥ 4 GB (≥ 2 GB with `--precision 16`) | The model is small (`mobilenetv3_small_075`); see [Hardware & runtime](#hardware-requirements--expected-runtime) |
| System RAM | ≥ 16 GB (32 GB+ comfortable) | The `vce-correct`/`vce-filter` steps hold the full 3.5M-row feature table in memory |
| Disk | ~650 GB for the full dataset | The Galar **image tree is ~611 GB** (downloaded separately); the starter `galar.db` is only **~35 MB** and grows ~0.6 GB per measurement run |

Install Poetry first:

```bash
curl -sSL https://install.python-poetry.org | python3 -
```

## Hardware requirements & expected runtime

Please be aware that GPU *power* is not the bottleneck here — `mobilenetv3_small_075` is a ~2M-parameter
model that trains comfortably on a single modest GPU. What the full pipeline mostly
demands is **GPU-hours, disk, and system RAM**, because every measurement pass sweeps
the entire ~3.5M-frame dataset.

| Resource | Single training/measurement run | Full pipeline (measure → correct → measure → filter → retrain) |
|---|---|---|
| **GPU VRAM** | ~2 GB at `--batch-size 64` / `--precision 32`; ~1–1.5 GB with `--precision 16` | same (runs execute one at a time) |
| **GPU time** | ~1.5 h for a metrics run (~0.9M frames); ~5 h for a noise-measurement run (3.5M frames × 10 epochs) | **~35–40 GPU-hours** on one GPU: 6 measurement runs + correction + filter + 2 metrics runs, run sequentially |
| **System RAM** | a few GB | **16 GB minimum**; `vce-correct`/`vce-filter` load the full 3.5M-row feature/latent join into pandas, and the measurement runs lean on OS page cache (32 GB+ recommended) |
| **Disk** | adds ~0.6 GB to `galar.db` (one feature + one `_latents` table) | Galar **image tree ~611 GB** (downloaded separately, see [dataset.md](dataset.md)); the starter `galar.db` is only ~35 MB + ~4 GB of intermediate tables per full run (droppable after correction) |

*Timings are indicative, measured on one mid-range data-center GPU with `LOSS_FUNCTION=hu_loss`,
`MAX_EPOCHS=10`, `BATCH=64`; your numbers will scale with GPU throughput and disk I/O.*

### Running on a smaller machine  - Ideas

You definitely do **not** need a multi-GPU host. To fit a modest setup:

- **Use mixed precision:** pass `--precision 16` to `vce-train` (halves VRAM, ~1.5× faster). It defaults to `32`.
- **Keep seeds sequential:** `PARALLEL_SEEDS=0` (the default in `run_full_pipeline.zsh`) runs one seed at a time so you never need memory for concurrent runs.
- **Single GPU:** set `NOISE_GPU` / `METRICS_GPUS` in `run_full_pipeline.zsh` (or `--devices`) to your one GPU index.
- **Shorten exploratory runs:** lower `--max-epochs`, or train a single table directly (`vce-train --measure-mode metrics --table filtered …`) instead of the whole pipeline.
- **Cap BLAS threads** on high-core hosts (see [Troubleshooting](#troubleshooting)).

The main cost you cannot trim without changing the method is the **6 full-dataset
measurement passes** the FCF correction requires. 

> **CPU-only / different CUDA?** The PyTorch version is pinned to the CUDA 12.8
> index in `[[tool.poetry.source]]`. To use a different CUDA toolkit or CPU
> wheels, edit the `torch`/`torchvision` versions and the source URL in
> `pyproject.toml` before running `poetry install`.

## Steps

```bash
# 1. Clone the repository
git clone https://github.com/juliawerner/vce-noise-identification.git
cd vce-noise-identification

# 2. Install all dependencies into a local .venv
poetry install

# 3. Activate the virtual environment
source .venv/bin/activate

# 4. Verify the three CLI entry points are available
vce-train  --help
vce-correct --help
vce-filter  --help
```

`poetry install` creates `.venv/` in the project root and installs the three
console scripts declared under `[tool.poetry.scripts]`:

| Command | Entry point |
|---|---|
| `vce-train` | `vce_labeling.tools.train:main` |
| `vce-correct` | `vce_labeling.tools.correct:main` |
| `vce-filter` | `vce_labeling.tools.filter:main` |

PyTorch is fetched from the PyTorch CUDA 12.8 index automatically — no manual
`pip install torch` is needed.

## Dataset setup

The framework needs two things in place; see [dataset.md](dataset.md) for the
full schema.

| Source | What to provide | How to point at it |
|---|---|---|
| `galar.db` | DuckDB database with the `metadata`, `raw_train`, `raw_test` tables | Place in the repo root, or pass `--database-path` |
| Image files | Directory tree of frame images | Defaults to `/data/galar/images`; override with the `GALAR_IMAGES` env var or `--data-folder` |

```bash
# Example: images stored on a NAS mount
export GALAR_IMAGES=/mnt/nas/galar/images
```

`galar.db` is intentionally **git-ignored** (see [`.gitignore`](../.gitignore)) —
it is large and machine-specific. Distribute it out of band, not in the repo.

## Troubleshooting

**OpenBLAS / too many threads.** On high-core-count hosts the scikit-learn steps
in `vce-correct`/`vce-filter` can abort because OpenBLAS is built for ≤128 threads.
Cap the thread pools before running (the pipeline script already does this):

```bash
export OPENBLAS_NUM_THREADS=64 OMP_NUM_THREADS=64 \
       MKL_NUM_THREADS=64 NUMEXPR_NUM_THREADS=64
```

**Out-of-memory during noise measurement.** Running several seeds concurrently on
one GPU blows past per-session memory caps (page cache + latents + workers). Run
seeds sequentially (`PARALLEL_SEEDS=0`, the default in `run_full_pipeline.zsh`).
