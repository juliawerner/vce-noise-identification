"""Noise detection for the vce-correct pipeline.

Only the loss-distribution GMM is used downstream: the correction/filtering decision
ranks samples by its noisy-component probability.
"""

import numpy as np
from sklearn.mixture import GaussianMixture


def gmm_prediction(loss: np.ndarray, seed: int):
    """3-component GMM on per-sample average loss.  The highest-mean
    component is treated as the noisy component."""
    X = loss.reshape(-1, 1)
    gmm = GaussianMixture(
        n_components=3, covariance_type="full", reg_covar=1e-4, random_state=seed
    ).fit(X)
    means = gmm.means_.flatten()
    noisy_component = int(np.argmax(means))
    scores = gmm.predict_proba(X)[:, noisy_component]
    labels = [lbl == noisy_component for lbl in gmm.predict(X)]
    return labels, scores
