"""Riemannian tangent space + logistic regression (classic baseline, no deep learning).

Per trial: spatial covariance matrix (OAS shrinkage estimator) -> all matrices
are projected onto the tangent space at their Riemannian mean -> a vector of
C(C+1)/2 numbers (55 for 10 channels) -> logistic regression.
The band (8-30 Hz) and the Euclidean alignment come from the shared pipeline.

Filter-bank input (data.filter_bank, with or without data.csp_filters): the
channel axis holds one block per band. Each band gets its own covariance and
tangent space, and the band vectors are concatenated (6 bands x 55 = 330
features for the raw filter bank, 6 x 10 = 60 for 4 CSP channels per band).
Cross-band covariances are left out: for non-overlapping bands they are close
to zero and would only add noise (1830 features for 60 stacked channels).
This follows the filter bank + tangent space idea of Fang et al. 2022 (FBRTS),
without its multiple time windows and with logistic regression instead of SVM.
n_bands = None takes the number of bands from the data (set by the pipeline).
"""
import numpy as np
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

KIND = "sklearn"

REFERENCES = [
    "Barachant A, Bonnet S, Congedo M, Jutten C. Multiclass Brain-Computer Interface "
    "Classification by Riemannian Geometry. IEEE Trans Biomed Eng. 2012;59(4):920-928. "
    "doi:10.1109/TBME.2011.2172210 (tangent space mapping of covariance matrices)",
    "He H, Wu D. Transfer Learning for Brain-Computer Interfaces: A Euclidean Space Data "
    "Alignment Approach. IEEE Trans Biomed Eng. 2020;67(2):399-410 (Euclidean alignment)",
    "Fang H, Jin J, Daly I, Wang X. Feature Extraction Method Based on Filter Banks and "
    "Riemannian Tangent Space in Motor-Imagery BCI. IEEE J Biomed Health Inform. "
    "2022;26(6):2504-2514. doi:10.1109/JBHI.2022.3146274 (one tangent space per band)",
]

DEFAULTS = {}


class BandTangentSpace(BaseEstimator, TransformerMixin):
    """Covariance + tangent space per band block; vectors concatenated."""

    def __init__(self, n_bands=1, estimator="oas", metric="riemann"):
        self.n_bands = n_bands
        self.estimator = estimator
        self.metric = metric

    def _bands(self, X):
        N, BC, T = X.shape
        if BC % self.n_bands:
            raise ValueError(f"{BC} channels cannot be split into {self.n_bands} bands")
        return X.reshape(N, self.n_bands, BC // self.n_bands, T)

    def fit(self, X, y=None):
        Xb = self._bands(X)
        self.ts_ = [make_pipeline(Covariances(estimator=self.estimator),
                                  TangentSpace(metric=self.metric)).fit(Xb[:, b], y)
                    for b in range(self.n_bands)]
        return self

    def transform(self, X):
        Xb = self._bands(X)
        return np.concatenate([ts.transform(Xb[:, b]) for b, ts in enumerate(self.ts_)], axis=1)


def build(n_channels, n_times, n_classes, sfreq, estimator="oas", metric="riemann", C=1.0,
          max_iter=2000, n_bands=None):
    """Hyperparameters: covariance estimator, tangent-space metric, inverse
    regularisation strength C and iteration limit of the logistic regression,
    number of band blocks on the channel axis (None = from the data)."""
    return make_pipeline(BandTangentSpace(n_bands=n_bands or 1, estimator=estimator, metric=metric),
                         LogisticRegression(C=C, max_iter=max_iter))
