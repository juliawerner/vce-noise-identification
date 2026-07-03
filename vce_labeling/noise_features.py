"""Per-sample noise feature tracking.

For each training epoch, per-sample loss, confidence, entropy, and a
Gaussian Mixture Model prediction are saved to a DuckDB table so that
mislabeled samples can be identified across multiple independent runs.
"""

import logging

import duckdb
import numpy as np
import pandas as pd
import torch
from sklearn.mixture import GaussianMixture

logger = logging.getLogger(__name__)


def create_run_table(database: str, run_id: str, run_seed: int, mode: str) -> None:
    """Create or replace the per-epoch noise feature table in *database*.db."""
    table_name = f"{run_id}_{run_seed}"
    with duckdb.connect(f"{database}.db") as con:
        if mode == "noise":
            con.sql(f"""
                CREATE OR REPLACE TABLE {table_name} (
                    epoch_num     INT,
                    filename      TEXT,
                    max_conf      FLOAT,
                    entropy       FLOAT,
                    loss          FLOAT,
                    sample_learned BOOLEAN,
                    sample_forget  BOOLEAN,
                    gmm_pred       BOOLEAN
                )
            """)


def _eval_gmm(losses: np.ndarray, seed: int) -> list:
    """Fit a 2-component GMM on *losses* and return per-sample noisy-label predictions."""
    rng = np.random.default_rng(seed=seed)
    size = min(len(losses), 100_000)
    idx = rng.choice(len(losses), size=size, replace=False)
    gmm = GaussianMixture(n_components=2, random_state=seed).fit(losses[idx].reshape(-1, 1))

    clean_component = int(np.argmin(gmm.means_.flatten()))
    noisy_component = 1 - clean_component
    predictions = gmm.predict(losses.reshape(-1, 1))
    return (predictions == noisy_component).tolist()


def _eval_samples_forget(database: str, run_id: str, run_seed: int,
                          epoch_num: int, filenames: np.ndarray,
                          current_learned: np.ndarray) -> np.ndarray:
    """Return boolean array: samples that were learned last epoch but forgotten now."""
    table_name = f"{run_id}_{run_seed}"
    prev_epoch = epoch_num - 1
    with duckdb.connect(f"{database}.db") as con:
        df_prev = con.sql(f"""
            SELECT filename, sample_learned
            FROM {table_name}
            WHERE epoch_num = {prev_epoch}
        """).df()

    fn_to_idx = {fn: i for i, fn in enumerate(filenames)}
    prev_learned = np.zeros(len(filenames), dtype=bool)
    for fn, val in zip(df_prev["filename"], df_prev["sample_learned"]):
        if fn in fn_to_idx:
            prev_learned[fn_to_idx[fn]] = bool(val)

    return prev_learned & (~current_learned)


def save_epoch_noise_features(
    max_confs: np.ndarray,
    entropies: np.ndarray,
    losses: np.ndarray,
    samples_learned: np.ndarray,
    filenames: np.ndarray,
    epoch_num: int,
    database: str,
    run_id: str,
    run_seed: int,
) -> None:
    """Append per-sample noise features for one epoch to the DuckDB table."""
    table_name = f"{run_id}_{run_seed}"

    if epoch_num == 0:
        samples_forget = np.zeros(len(filenames), dtype=bool)
    else:
        samples_forget = _eval_samples_forget(
            database, run_id, run_seed, epoch_num, filenames, samples_learned
        )

    gmm_pred = np.array(_eval_gmm(losses, run_seed), dtype=bool)

    df = pd.DataFrame({
        "epoch_num":      np.full(len(filenames), epoch_num, dtype=np.int32),
        "filename":       filenames,
        "max_conf":       max_confs.astype(np.float32),
        "entropy":        entropies.astype(np.float32),
        "loss":           losses.astype(np.float32),
        "sample_learned": samples_learned.astype(bool),
        "sample_forget":  samples_forget.astype(bool),
        "gmm_pred":       gmm_pred,
    })

    batch_size = 100_000
    with duckdb.connect(f"{database}.db") as con:
        for start in range(0, len(df), batch_size):
            chunk = df.iloc[start:start + batch_size]
            con.execute(f"INSERT INTO {table_name} SELECT * FROM chunk")


def save_latent_vectors(model, dataloader, table_name: str, database: str, device,
                        save_latents: bool = False) -> None:
    """Run inference on *dataloader* and save per-sample predictions to DuckDB.

    Creates or replaces table *table_name* with columns:
        filename TEXT, pred BOOLEAN, max_conf FLOAT [, latent FLOAT[]]

    By default (``save_latents=False``) only ``pred`` and ``max_conf`` are stored:
    the correction/filter pipeline (tools/correct.py, tools/filter.py) reads only
    those two, so despite the ``_latents`` table name no embedding is kept.

    With ``save_latents=True`` the 1024-d pre-logits feature vector is also stored
    in a ``latent FLOAT[]`` column (for latent-space detectors such as HDBSCAN /
    latent-GMM). This adds ~14 GB per table over the full dataset — opt in only when
    you need it. Rows are inserted per batch so only one batch of latents is held
    in memory at a time.
    """
    model.eval()

    with duckdb.connect(f"{database}.db") as con:
        schema = "filename TEXT, pred BOOLEAN, max_conf FLOAT"
        if save_latents:
            schema += ", latent FLOAT[]"
        con.execute(f"CREATE OR REPLACE TABLE {table_name} ({schema})")

        total = 0
        with torch.no_grad():
            for batch in dataloader:
                x = batch["data"].to(device)
                fnames = batch.get("metadata", {}).get("filename", [])

                logits = model.backbone(x)
                probs = torch.softmax(logits, dim=1)
                max_conf, preds = probs.max(dim=1)

                cols = {
                    "filename": list(fnames),
                    "pred":     [bool(p) for p in (preds == 1).cpu().numpy()],
                    "max_conf": [float(c) for c in max_conf.cpu().numpy()],
                }
                if save_latents:
                    feats = model.forward_features(x).cpu().to(torch.float32).numpy()
                    cols["latent"] = [row.tolist() for row in feats]

                chunk = pd.DataFrame(cols)
                con.execute(f"INSERT INTO {table_name} SELECT * FROM chunk")
                total += len(chunk)

    logger.info("Saved %d predictions%s to table %s in %s.db",
                total, " + latents" if save_latents else "", table_name, database)
