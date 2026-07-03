"""CLI entry point: vce-filter

Standalone *filtering* stage of the noisy-label pipeline (arXiv:2602.06938).
It omits the synthetic-noise ("flipped"/"quantile") bookkeeping, since the Galar
dataset has no ground-truth noise.

Unlike `vce-correct` — which derives both the correction (k1) and the filtering
(k2) sizes from a *single* measurement round — this tool implements the
two-round procedure used to produce the reference results:

    round 1:  vce-train --measure-mode noise  (on the raw labels)
    vce-correct  -> writes  <base>_corrected            (relabelled, k1)
    round 2:  vce-train --measure-mode noise  (on <base>_corrected_train)
    vce-filter   -> writes  <base>_filtered             (removes top-k2)

Filtering therefore consumes a *fresh* set of measurement runs taken on the
already-corrected labels, so the empirical error / noise probabilities reflect
how noisy the data still is *after* correction. This is what drives the
estimated noise rate down to near zero instead of stalling.

Usage example (after 3 second-round noise runs on the corrected labels):
  vce-filter \\
    --experiment-ids raw_corrected_measurement_1 raw_corrected_measurement_2 raw_corrected_measurement_3 \\
    --seeds 4 5 6 \\
    --base-table raw \\
    --train-source-table raw_train \\
    --max-filter-frac 0.1
"""

import argparse
import logging

import duckdb
import numpy as np
import pandas as pd

from ..correction_utils import run_noise_cleaning
from ..dataset import GALAR_DB
from .correct import _run_detection

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_data(database_path: str, exp_ids: list, seeds: list,
               corrected_table: str, metadata_table: str) -> pd.DataFrame:
    """Join the 3 second-round measurement + latent tables with the corrected
    labels and metadata into one DataFrame.

    The crucial difference from `vce-correct._load_data` is that ``noisy_label``
    is taken from *corrected_table* (the labels produced by the correction
    stage), not from the raw metadata. Predictions are compared against those
    corrected labels, so ``avg_empirical_error`` measures the residual noise
    that survived correction.
    """
    t = [f"{exp_ids[i]}_{seeds[i]}" for i in range(3)]
    l = [f"{t[i]}_latents" for i in range(3)]

    query = f"""
        WITH
            t1 AS (
                SELECT filename,
                    avg(max_conf)          AS avg_max_conf_1,
                    avg(entropy)           AS avg_entropy_1,
                    avg(loss)              AS avg_loss_1,
                    countif(sample_forget) AS count_forgetting_1,
                    countif(gmm_pred)      AS count_gmm_1
                FROM {t[0]} GROUP BY filename
            ),
            t2 AS (
                SELECT filename,
                    avg(max_conf)          AS avg_max_conf_2,
                    avg(entropy)           AS avg_entropy_2,
                    avg(loss)              AS avg_loss_2,
                    countif(sample_forget) AS count_forgetting_2,
                    countif(gmm_pred)      AS count_gmm_2
                FROM {t[1]} GROUP BY filename
            ),
            t3 AS (
                SELECT filename,
                    avg(max_conf)          AS avg_max_conf_3,
                    avg(entropy)           AS avg_entropy_3,
                    avg(loss)              AS avg_loss_3,
                    countif(sample_forget) AS count_forgetting_3,
                    countif(gmm_pred)      AS count_gmm_3
                FROM {t[2]} GROUP BY filename
            ),
            noise_labels AS (
                SELECT filename,
                    noisy_label,
                    CASE noisy_label WHEN 'anomaly' THEN 1 ELSE 0 END AS noisy_label_int,
                    corrected
                FROM {corrected_table}
            ),
            t_latents AS (
                SELECT
                    l1.filename,
                    CAST(l1.pred AS INTEGER) AS pred_1,
                    CAST(l2.pred AS INTEGER) AS pred_2,
                    CAST(l3.pred AS INTEGER) AS pred_3,
                    CASE (pred_1 = noisy_label_int)
                        WHEN TRUE  THEN l1.max_conf
                        WHEN FALSE THEN 1 - l1.max_conf
                    END AS model_conf_1,
                    CASE (pred_2 = noisy_label_int)
                        WHEN TRUE  THEN l2.max_conf
                        WHEN FALSE THEN 1 - l2.max_conf
                    END AS model_conf_2,
                    CASE (pred_3 = noisy_label_int)
                        WHEN TRUE  THEN l3.max_conf
                        WHEN FALSE THEN 1 - l3.max_conf
                    END AS model_conf_3
                FROM {l[0]} AS l1
                INNER JOIN {l[1]} AS l2 ON l1.filename = l2.filename
                INNER JOIN {l[2]} AS l3 ON l1.filename = l3.filename
                INNER JOIN noise_labels    ON l1.filename = noise_labels.filename
            ),
            t_avg AS (
                SELECT
                    t1.filename,
                    (avg_max_conf_1 + avg_max_conf_2 + avg_max_conf_3) / 3       AS avg_max_conf,
                    (avg_entropy_1  + avg_entropy_2  + avg_entropy_3)  / 3       AS avg_entropy,
                    (avg_loss_1     + avg_loss_2     + avg_loss_3)     / 3       AS avg_loss,
                    (count_forgetting_1 + count_forgetting_2 + count_forgetting_3) / 3 AS avg_count_forgetting,
                    (count_gmm_1    + count_gmm_2    + count_gmm_3)    / 3       AS avg_count_gmm,
                    (model_conf_1   + model_conf_2   + model_conf_3)   / 3       AS avg_model_conf
                FROM t1
                INNER JOIN t2        ON t1.filename = t2.filename
                INNER JOIN t3        ON t1.filename = t3.filename
                INNER JOIN t_latents ON t1.filename = t_latents.filename
            ),
            t_stats AS (
                SELECT
                    MIN(avg_max_conf)         AS min_conf,    MAX(avg_max_conf)         AS max_conf,
                    MIN(avg_entropy)          AS min_entropy, MAX(avg_entropy)          AS max_entropy,
                    MIN(avg_loss)             AS min_loss,    MAX(avg_loss)             AS max_loss,
                    MIN(avg_count_forgetting) AS min_forg,    MAX(avg_count_forgetting) AS max_forg,
                    MIN(avg_count_gmm)        AS min_gmm,     MAX(avg_count_gmm)        AS max_gmm,
                    AVG(CAST(tl.pred_1 != nl.noisy_label_int AS INTEGER)) AS err_1,
                    AVG(CAST(tl.pred_2 != nl.noisy_label_int AS INTEGER)) AS err_2,
                    AVG(CAST(tl.pred_3 != nl.noisy_label_int AS INTEGER)) AS err_3
                FROM t_avg
                INNER JOIN t_latents    AS tl ON t_avg.filename = tl.filename
                INNER JOIN noise_labels AS nl ON t_avg.filename = nl.filename
            )
        SELECT
            t_avg.filename,
            nl.noisy_label,
            nl.corrected,
            CASE meta.pathologie WHEN 'none' THEN 'normal' ELSE 'anomaly' END AS true_label,
            t_avg.avg_max_conf AS max_conf,
            (t_avg.avg_max_conf - t_stats.min_conf)   / NULLIF(t_stats.max_conf  - t_stats.min_conf,  0) AS norm_max_conf,
            t_avg.avg_entropy  AS entropy,
            (t_avg.avg_entropy  - t_stats.min_entropy) / NULLIF(t_stats.max_entropy - t_stats.min_entropy, 0) AS norm_entropy,
            t_avg.avg_loss     AS loss,
            (t_avg.avg_loss    - t_stats.min_loss)    / NULLIF(t_stats.max_loss   - t_stats.min_loss,   0) AS norm_loss,
            t_avg.avg_count_forgetting AS count_forgetting,
            (t_avg.avg_count_forgetting - t_stats.min_forg) / NULLIF(t_stats.max_forg - t_stats.min_forg, 0) AS norm_count_forgetting,
            t_avg.avg_count_gmm AS count_gmm,
            (t_avg.avg_count_gmm - t_stats.min_gmm)  / NULLIF(t_stats.max_gmm   - t_stats.min_gmm,   0) AS norm_count_gmm,
            t_avg.avg_model_conf AS model_conf,
            (t_stats.err_1 + t_stats.err_2 + t_stats.err_3) / 3 AS avg_empirical_error,
            tl.pred_1, tl.pred_2, tl.pred_3
        FROM t_avg
        CROSS JOIN t_stats
        INNER JOIN noise_labels AS nl   ON t_avg.filename = nl.filename
        INNER JOIN {metadata_table} AS meta ON t_avg.filename = meta.filename
        INNER JOIN t_latents AS tl       ON t_avg.filename = tl.filename
        ORDER BY t_avg.filename ASC
    """

    with duckdb.connect(database_path, read_only=True) as con:
        df = con.sql(query).df()

    logger.info("Loaded %d samples from corrected-measurement tables.", len(df))
    return df


# ---------------------------------------------------------------------------
# Filtering + split generation
# ---------------------------------------------------------------------------

def _apply_filtering(df: pd.DataFrame, base_table: str, database_path: str,
                     train_source_table: str, max_filter_frac: float) -> None:
    # noise_prob = normalised GMM score; high = likely noisy
    gmm_min, gmm_max = df["gmm_score"].min(), df["gmm_score"].max()
    df["noise_prob"] = (df["gmm_score"] - gmm_min) / max(gmm_max - gmm_min, 1e-9)
    df["reduction"]  = df["noise_prob"] - df["model_conf"]

    # For *filtering* the objective minimises the residual noise among the kept
    # samples, so we remove the highest-noise_prob samples first (the reference noise_filtering.py, which sorts by noise_prob, not reduction).
    df.sort_values("noise_prob", ascending=False, inplace=True)

    results = run_noise_cleaning(df, max_filter_frac=max_filter_frac)
    k2 = results["k2"]

    filtered_flag = [True] * k2 + [False] * (len(df) - k2)
    filtered_df = pd.DataFrame({
        "filename":    df["filename"].values,
        "noisy_label": df["noisy_label"].values,   # already the corrected label
        "corrected":   df["corrected"].values,
        "filtered":    filtered_flag,
        "model_conf":  df["model_conf"].values,
        "noise_prob":  df["noise_prob"].values,
    })

    _log_final_results(df, filtered_flag, k2)

    with duckdb.connect(database_path) as con:
        tbl_filt = f"{base_table}_filtered"
        con.execute(f"CREATE OR REPLACE TABLE {tbl_filt} AS SELECT * FROM filtered_df")
        logger.info("Wrote %s (%d rows)", tbl_filt, len(filtered_df))

        # {base_table}_filtered_train: corrected labels, filtered samples removed
        con.execute(f"""
            CREATE OR REPLACE TABLE {base_table}_filtered_train AS
            SELECT
                src.filename,
                src.file_path,
                f.noisy_label AS label
            FROM {train_source_table} AS src
            INNER JOIN {tbl_filt} AS f ON src.filename = f.filename
            WHERE f.filtered = FALSE
        """)
        n_train = con.sql(f"SELECT COUNT(*) FROM {base_table}_filtered_train").fetchone()[0]
        logger.info("Wrote %s_filtered_train (%d rows kept)", base_table, n_train)


def _log_final_results(df: pd.DataFrame, filtered_flag: list, k2: int) -> None:
    """Report how filtering changes the per-class balance (Galar has no
    synthetic ground truth, so we report by corrected label / true label)."""
    N = len(df)
    removed = df.iloc[:k2]
    logger.info("=" * 60)
    logger.info("Filtering summary")
    logger.info("=" * 60)
    logger.info("Filtered %d / %d samples (%.2f%%)", k2, N, k2 / N * 100)
    before = df["noisy_label"].value_counts()
    rem = removed["noisy_label"].value_counts()
    for lbl in sorted(before.index):
        b = int(before.get(lbl, 0))
        r = int(rem.get(lbl, 0))
        logger.info("  %-8s: %8d kept of %8d  (%5.2f%% removed)",
                    lbl, b - r, b, 100 * r / max(b, 1))
    logger.info("=" * 60)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Standalone filtering stage of the vce-noise-identification pipeline: "
            "remove residual noisy samples using a second round of noise "
            "measurements taken on the corrected labels."
        )
    )
    parser.add_argument(
        "--experiment-ids", nargs=3, required=True,
        metavar=("ID1", "ID2", "ID3"),
        help="experiment_id values of the 3 second-round noise runs taken on "
             "the corrected labels (e.g. raw_corrected_measurement_1 ...)",
    )
    parser.add_argument(
        "--seeds", nargs=3, type=int, default=[4, 5, 6],
        metavar=("S1", "S2", "S3"),
        help="data-seed values for the 3 second-round runs (default: 4 5 6)",
    )
    parser.add_argument(
        "--base-table", default="raw",
        help="Prefix for input/output tables. Reads <base>_corrected and writes "
             "<base>_filtered, <base>_filtered_train (default: raw)",
    )
    parser.add_argument(
        "--corrected-table", default=None,
        help="Table holding the corrected labels (default: <base>_corrected)",
    )
    parser.add_argument(
        "--metadata-table", default="metadata",
        help="DuckDB table with filename + pathologie columns (default: metadata)",
    )
    parser.add_argument(
        "--train-source-table", default="raw_train",
        help="DuckDB table with filename + file_path used to build the train "
             "split (default: raw_train)",
    )
    parser.add_argument(
        "--database-path", default=None,
        help="Path to galar.db (default: auto-resolved from package)",
    )
    parser.add_argument(
        "--p-seed", type=int, default=123,
        help="Random seed for noise detection models (default: 123)",
    )
    parser.add_argument(
        "--max-filter-frac", type=float, default=0.5,
        help="Cap on the fraction of samples that may be filtered out "
             "(default: 0.5). Lower it (e.g. 0.1) to keep more training data.",
    )
    return parser.parse_args()


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    args = _parse_args()
    db_path = args.database_path or GALAR_DB
    corrected_table = args.corrected_table or f"{args.base_table}_corrected"

    logger.info("Loading second-round (corrected) measurement data...")
    df = _load_data(
        db_path,
        exp_ids=args.experiment_ids,
        seeds=[str(s) for s in args.seeds],
        corrected_table=corrected_table,
        metadata_table=args.metadata_table,
    )

    logger.info("Running noise detection...")
    df = _run_detection(df, p_seed=args.p_seed)

    logger.info("Applying filtering and writing splits...")
    _apply_filtering(df, args.base_table, db_path, args.train_source_table,
                     max_filter_frac=args.max_filter_frac)

    logger.info("Done. Train the final model with:")
    logger.info("  vce-train --measure-mode metrics --table %s_filtered", args.base_table)


if __name__ == "__main__":
    main()
