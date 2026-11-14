"""Supervised input transform: per-band CSP spatial filters -> virtual channels.

With data.csp_filters = F the input of any architecture becomes, per band b,
F weighted sums of the electrodes (CSP filters learned from the labels of the
training subjects): X [trials, bands x channels, samples] ->
[trials, bands x F, samples]. Still a time series, so every architecture
works unchanged (only n_channels changes).

CSP learns from labels, so evaluation fits it inside each fold on the training
subjects minus the validation subjects (neither test nor validation labels are
seen); the final model saves it next to the weights for live use.
"""
import mne
import numpy as np
from mne.decoding import CSP

mne.set_log_level("WARNING")


def rank_projection(X, tol=1e-6):
    """Orthonormal basis [channels, rank] of the directions the data uses.

    After re-referencing to the kept channels (and Euclidean alignment) one
    direction carries no signal at all. CSP with shrinkage gives that empty
    direction the neutral eigenvalue 0.5 and can pick it as a filter when one
    class has lower power overall; projecting it out first prevents that."""
    X = np.asarray(X, dtype=np.float64)
    C = np.einsum("nct,ndt->cd", X, X) / (X.shape[0] * X.shape[2])
    w, V = np.linalg.eigh(C)
    return V[:, w > w.max() * tol]


def project(P, X):
    return np.einsum("cr,nct->nrt", P, X)


class BandCSP:
    def __init__(self, n_bands=1, n_filters=4, reg="ledoit_wolf"):
        self.n_bands, self.n_filters, self.reg = n_bands, n_filters, reg

    def _bands(self, X):
        N, BC, T = X.shape
        return X.reshape(N, self.n_bands, BC // self.n_bands, T).astype(np.float64)

    def fit(self, X, y):
        Xb = self._bands(X)
        # two classes: filters ordered max, min, 2nd max, 2nd min (CSP pairs)
        order = "alternate" if len(np.unique(y)) == 2 else "mutual_info"
        self.proj_ = [rank_projection(Xb[:, b]) for b in range(self.n_bands)]
        self.csp_ = [CSP(n_components=self.n_filters, reg=self.reg, log=None,
                         transform_into="csp_space", component_order=order)
                     .fit(project(P, Xb[:, b]), y) for b, P in enumerate(self.proj_)]
        return self

    def transform(self, X):
        Xb = self._bands(X)
        return np.concatenate([csp.transform(project(P, Xb[:, b]))
                               for b, (P, csp) in enumerate(zip(self.proj_, self.csp_))],
                              axis=1).astype(np.float32)

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)
