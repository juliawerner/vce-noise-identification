"""CLI entry point: vce-correct

Phase 2 of the noisy-label pipeline:
  1. Load per-sample noise features from the 3 measurement runs + latent tables.
  2. Run noise detection (GMM, IsoForest, LOF, Meta-IsoForest).
  3. Compute optimal correction (k1) and filtering (k2) sizes.
  4. Write results back to galar.db:
       {base_table}_corrected        — all training samples, corrected labels
       {base_table}_filtered         — same + filtered BOOL column
       {base_table}_corrected_train  — filename / file_path / label  (all samples)
       {base_table}_filtered_train   — same, filtered samples removed

Usage example (after 3 noise runs with seeds 1 2 3):
  vce-correct \\
    --experiment-ids raw_measurement_1 raw_measurement_2 raw_measurement_3 \\
    --seeds 1 2 3
"""

import argparse
import logging

import duckdb
import pandas as pd

from ..correction_utils import run_noise_cleaning
from ..dataset import GALAR_DB
from ..noise_detection import gmm_prediction

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_data(database_path: str, exp_ids: list, seeds: list,
               metadata_table: str) -> pd.DataFrame:
    """Join the 3 measurement + latent tables with metadata into one DataFrame."""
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
                    CASE pathologie WHEN 'none' THEN 0 ELSE 1 END AS noisy_label_int
                FROM {metadata_table}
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
                INNER JOIN t2       ON t1.filename = t2.filename
                INNER JOIN t3       ON t1.filename = t3.filename
                INNER JOIN t_latents ON t1.filename = t_latents.filename
            ),
            t_stats AS (
                SELECT
                    MIN(avg_max_conf)          AS min_conf,     MAX(avg_max_conf)          AS max_conf,
                    MIN(avg_entropy)           AS min_entropy,  MAX(avg_entropy)           AS max_entropy,
                    MIN(avg_loss)              AS min_loss,     MAX(avg_loss)              AS max_loss,
                    MIN(avg_count_forgetting)  AS min_forg,     MAX(avg_count_forgetting)  AS max_forg,
                    MIN(avg_count_gmm)         AS min_gmm,      MAX(avg_count_gmm)         AS max_gmm,
                    AVG(CAST(t_latents.pred_1 != noise_labels.noisy_label_int AS INTEGER)) AS err_1,
                    AVG(CAST(t_latents.pred_2 != noise_labels.noisy_label_int AS INTEGER)) AS err_2,
                    AVG(CAST(t_latents.pred_3 != noise_labels.noisy_label_int AS INTEGER)) AS err_3
                FROM t_avg
                INNER JOIN t_latents  ON t_avg.filename = t_latents.filename
                INNER JOIN noise_labels ON t_avg.filename = noise_labels.filename
            )
        SELECT
            meta.filename,
            CASE meta.pathologie WHEN 'none' THEN 'normal' ELSE 'anomaly' END AS noisy_label,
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
            CAST(t_latents.pred_1 AS BOOLEAN) AS pred_1,
            CAST(t_latents.pred_2 AS BOOLEAN) AS pred_2,
            CAST(t_latents.pred_3 AS BOOLEAN) AS pred_3
        FROM t_avg
        CROSS JOIN t_stats
        INNER JOIN {metadata_table} AS meta ON t_avg.filename = meta.filename
        INNER JOIN t_latents              ON t_avg.filename = t_latents.filename
        ORDER BY t_avg.filename ASC
    """

    with duckdb.connect(database_path, read_only=True) as con:
        df = con.sql(query).df()

    logger.info("Loaded %d samples from measurement tables.", len(df))
    return df


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

def _run_detection(df: pd.DataFrame, p_seed: int) -> pd.DataFrame:
    """Score each sample's noisiness with a 3-component GMM on per-sample loss.

    Only the GMM score drives the downstream correction/filtering decision (it
    becomes ``noise_prob`` in ``_apply_correction``), so that is all we compute.
    """
    _, df["gmm_score"] = gmm_prediction(df["loss"].values, p_seed)

    noise_rate = float(df["avg_empirical_error"].mean())
    logger.info("Detection complete. Empirical error rate: %.2f%%", noise_rate * 100)
    return df


# ---------------------------------------------------------------------------
# Correction + split generation
# ---------------------------------------------------------------------------

def _apply_correction(df: pd.DataFrame, base_table: str,
                      database_path: str, train_source_table: str,
                      max_filter_frac: float = 0.5,
                      max_correct_frac: float = 0.5) -> None:
    # noise_prob = normalised GMM score; high = likely noisy
    gmm_min, gmm_max = df["gmm_score"].min(), df["gmm_score"].max()
    df["noise_prob"] = (df["gmm_score"] - gmm_min) / max(gmm_max - gmm_min, 1e-9)
    df["reduction"]  = df["noise_prob"] - df["model_conf"]
    df.sort_values("reduction", ascending=False, inplace=True)

    results = run_noise_cleaning(df, max_filter_frac=max_filter_frac,
                                 max_correct_frac=max_correct_frac)
    k1, k2 = results["k1"], results["k2"]

    # --- corrected labels (flip top-k1) ---
    corrected_flag  = [True]  * k1 + [False] * (len(df) - k1)
    corrected_label = df["noisy_label"].copy()
    for i in range(k1):
        corrected_label.iloc[i] = (
            "anomaly" if corrected_label.iloc[i] == "normal" else "normal"
        )

    corrected_df = pd.DataFrame({
        "filename":    df["filename"].values,
        "noisy_label": corrected_label.values,
        "corrected":   corrected_flag,
        "model_conf":  df["model_conf"].values,
        "noise_prob":  df["noise_prob"].values,
    })

    # --- filtered = corrected + remove top-k2 ---
    filtered_flag = [True] * k2 + [False] * (len(df) - k2)
    filtered_df = corrected_df.copy()
    filtered_df["filtered"] = filtered_flag

    with duckdb.connect(database_path) as con:
        # write {base_table}_corrected
        tbl_corr = f"{base_table}_corrected"
        con.execute(f"CREATE OR REPLACE TABLE {tbl_corr} AS SELECT * FROM corrected_df")
        logger.info("Wrote %s (%d rows)", tbl_corr, len(corrected_df))

        # write {base_table}_filtered
        tbl_filt = f"{base_table}_filtered"
        con.execute(f"CREATE OR REPLACE TABLE {tbl_filt} AS SELECT * FROM filtered_df")
        logger.info("Wrote %s (%d rows)", tbl_filt, len(filtered_df))

        # --- generate train splits by joining with the source train table ---
        # {base_table}_corrected_train: all training samples, corrected labels
        con.execute(f"""
            CREATE OR REPLACE TABLE {base_table}_corrected_train AS
            SELECT
                src.filename,
                src.file_path,
                corr.noisy_label AS label
            FROM {train_source_table} AS src
            INNER JOIN {tbl_corr} AS corr ON src.filename = corr.filename
        """)
        n_corr_train = con.sql(f"SELECT COUNT(*) FROM {base_table}_corrected_train").fetchone()[0]
        logger.info("Wrote %s_corrected_train (%d rows)", base_table, n_corr_train)

        # {base_table}_filtered_train: filtered samples removed
        con.execute(f"""
            CREATE OR REPLACE TABLE {base_table}_filtered_train AS
            SELECT
                src.filename,
                src.file_path,
                corr.noisy_label AS label
            FROM {train_source_table} AS src
            INNER JOIN {tbl_filt} AS corr
                ON src.filename = corr.filename
            WHERE corr.filtered = FALSE
        """)
        n_filt_train = con.sql(f"SELECT COUNT(*) FROM {base_table}_filtered_train").fetchone()[0]
        logger.info("Wrote %s_filtered_train (%d rows, %d removed)",
                    base_table, n_filt_train, n_corr_train - n_filt_train)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Phase 2 of the vce-noise-identification pipeline: detect and correct "
            "noisy labels from 3 noise-measurement runs."
        )
    )
    parser.add_argument(
        "--experiment-ids", nargs=3, required=True,
        metavar=("ID1", "ID2", "ID3"),
        help="experiment_id values used for the 3 noise runs "
             "(e.g. raw_measurement_1 raw_measurement_2 raw_measurement_3)",
    )
    parser.add_argument(
        "--seeds", nargs=3, type=int, default=[1, 2, 3],
        metavar=("S1", "S2", "S3"),
        help="data-seed values for the 3 runs (default: 1 2 3)",
    )
    parser.add_argument(
        "--base-table", default="raw",
        help="Prefix for output tables: <base>_corrected, <base>_filtered, "
             "<base>_corrected_train, <base>_filtered_train (default: raw)",
    )
    parser.add_argument(
        "--metadata-table", default="metadata",
        help="DuckDB table containing filename + pathologie columns (default: metadata)",
    )
    parser.add_argument(
        "--train-source-table", default="raw_train",
        help="DuckDB table with filename + file_path used to build train splits "
             "(default: raw_train)",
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
             "(default: 0.5). Lower it (e.g. 0.1) to reduce filtering "
             "aggressiveness and keep more training data.",
    )
    parser.add_argument(
        "--max-correct-frac", type=float, default=0.5,
        help="Cap on the fraction of labels that may be relabeled (k1) "
             "(default: 0.5). Lower it (e.g. 0.01) to reduce correction "
             "aggressiveness and flip fewer labels.",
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

    logger.info("Loading noise measurement data...")
    df = _load_data(
        db_path,
        exp_ids=args.experiment_ids,
        seeds=[str(s) for s in args.seeds],
        metadata_table=args.metadata_table,
    )

    logger.info("Running noise detection...")
    df = _run_detection(df, p_seed=args.p_seed)

    logger.info("Applying noise correction and writing splits...")
    _apply_correction(df, args.base_table, db_path, args.train_source_table,
                      max_filter_frac=args.max_filter_frac,
                      max_correct_frac=args.max_correct_frac)

    logger.info("Done. Use vce-train with:")
    logger.info("  --measure-mode metrics --table %s_corrected   (corrected labels, all samples)",
                args.base_table)
    logger.info("  --measure-mode metrics --table %s_filtered    (corrected + noisy samples removed)",
                args.base_table)


if __name__ == "__main__":
    main()
