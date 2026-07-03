"""Error-bound math and optimal cleaning-size search for the FCF noise
correction algorithm (arXiv:2602.06938).

Logging helpers that depend on ground-truth 'flipped' labels are omitted
since the Galar dataset has no synthetic noise.
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Error-bound helpers
# ---------------------------------------------------------------------------

def _epsilon(N: int, d: int = 10, delta: float = 0.05) -> float:
    return np.sqrt(
        (8 * d * np.log(max(1.0, 2 * np.e * N / d)) + 8 * np.log(4 / delta)) / N
    )


def _eta_correction(noise_probs, model_confs, k: int) -> float:
    N = len(noise_probs)
    return (np.sum(model_confs[:k]) + np.sum(noise_probs[k:])) / N


def _eta_filtering(noise_probs, k: int) -> float:
    N = len(noise_probs)
    return np.sum(noise_probs[k:]) / (N - k)


def _bound_correction(noise_probs, model_confs, k: int, R_E: float,
                      d: int = 10, delta: float = 0.05) -> float:
    eta = _eta_correction(noise_probs, model_confs, k)
    eps = _epsilon(len(noise_probs), d, delta)
    return R_E + (1 - 2 * R_E) * eta + eps


def _bound_filtering(noise_probs, k: int, R_E: float,
                     d: int = 10, delta: float = 0.05) -> float:
    eta = _eta_filtering(noise_probs, k)
    eps = _epsilon(len(noise_probs) - k, d, delta)
    return R_E + (1 - 2 * R_E) * eta + eps


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def find_optimal_k(noise_probs, model_confs, R_E: float,
                   d: int = 10, delta: float = 0.05,
                   max_filter_frac: float = 0.5,
                   max_correct_frac: float = 0.5):
    """Return (k1, k2, bounds_correction, bounds_filtering).

    k1 — optimal number of label corrections
    k2 — optimal number of samples to filter out

    *max_correct_frac* caps k1 at that fraction of the dataset. Lower it to
    reduce relabeling aggressiveness (e.g. 0.01 = relabel at most 1% of samples).
    *max_filter_frac* caps k2 at that fraction of the dataset. Lower it to
    reduce filtering aggressiveness (e.g. 0.1 = filter at most 10% of samples).
    """
    N = len(noise_probs)
    max_k = min(N - 1, int(N * 0.5))

    bounds_c, bounds_f = [], []
    for k in range(1, max_k + 1):
        bounds_c.append(_bound_correction(noise_probs, model_confs, k, R_E, d, delta))
        bounds_f.append(_bound_filtering(noise_probs, k, R_E, d, delta))

    bounds_c = np.array(bounds_c)
    bounds_f = np.array(bounds_f)

    # Only consider correction sizes up to max_correct_frac of the dataset, so a
    # globally-minimal bound at a very large k cannot relabel a huge slice.
    correct_limit = max(1, min(len(bounds_c), int(N * max_correct_frac)))
    k1 = int(np.argmin(bounds_c[:correct_limit])) + 1

    # Only consider filter sizes up to max_filter_frac of the dataset, so a
    # globally-minimal bound at a very large k cannot wipe out the training set.
    filter_limit = max(1, min(len(bounds_f), int(N * max_filter_frac)))
    k2 = int(np.argmin(bounds_f[:filter_limit])) + 1
    return k1, k2, bounds_c, bounds_f


def run_noise_cleaning(df, max_filter_frac: float = 0.5,
                       max_correct_frac: float = 0.5):
    """Compute optimal k1/k2 from *df* and return a result dict.

    Expected columns: noise_prob, model_conf, avg_empirical_error, noisy_label.
    The DataFrame must already be sorted by reduction descending
    (highest noise_prob - model_conf first).

    *max_correct_frac* caps how aggressively labels are relabeled and
    *max_filter_frac* caps how aggressively samples are filtered (see
    find_optimal_k).
    """
    N = len(df)
    R_E = float(df["avg_empirical_error"].mean())
    noise_probs  = df["noise_prob"].values
    model_confs  = df["model_conf"].values

    k1, k2, bounds_c, bounds_f = find_optimal_k(
        noise_probs, model_confs, R_E,
        max_filter_frac=max_filter_frac, max_correct_frac=max_correct_frac,
    )

    eta_c = _eta_correction(noise_probs, model_confs, k1)
    eta_f = _eta_filtering(noise_probs, k2)

    _log_summary(N, noise_probs, R_E, k1, k2, bounds_c[k1-1], bounds_f[k2-1], eta_c, eta_f)

    k_range = range(1, len(bounds_c) + 1)
    return {
        "k1": k1,
        "k2": k2,
        "bounds_c": bounds_c,
        "bounds_f": bounds_f,
        "eta_c": eta_c,
        "eta_f": eta_f,
        "eta_c_values": [_eta_correction(noise_probs, model_confs, k) for k in k_range],
        "eta_f_values": [_eta_filtering(noise_probs, k) for k in k_range],
    }


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def _log_summary(N, noise_probs, R_E, k1, k2, B_c, B_f, eta_c, eta_f):
    logger.info("=" * 60)
    logger.info("FCF Noise Cleaning")
    logger.info("=" * 60)
    logger.info("Dataset size        : %d", N)
    logger.info("Empirical error R̂_E : %.2f%%", R_E * 100)
    logger.info("Mean noise_prob     : %.4f", noise_probs.mean())
    logger.info("-" * 60)
    logger.info("Optimal correction k1 : %d  (%.1f%% of dataset)", k1, k1 / N * 100)
    logger.info("Optimal filtering  k2 : %d  (%.1f%% of dataset)", k2, k2 / N * 100)
    logger.info("Error bound at k1     : %.4f", B_c)
    logger.info("Error bound at k2     : %.4f", B_f)
    logger.info("Est. noise after correction : %.2f%%", eta_c * 100)
    logger.info("Est. noise after filtering  : %.2f%%", eta_f * 100)
    logger.info("=" * 60)
