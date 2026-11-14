"""Filter Bank Common Spatial Pattern (FBCSP, Ang et al. 2008) - classic model.

Stages (the first one is done by the shared pipeline, see DEFAULTS "data"):
  1. filter bank   6 causal Butterworth bands of 4 Hz, 8-32 Hz (8-12, 12-16, ...,
                   28-32); below 8 Hz is left out (eye movements, see
                   outputs/tutorial notes), above 32 Hz (muscle). The pipeline
                   filters the whole -1..4 s epoch per band, crops 0.5-4 s, and
                   stacks the bands: X = [trials, bands x channels, samples].
                   Euclidean alignment is done per band.
  2. CSP per band  the signal-free direction left by re-referencing is
                   projected out first (eegpipe.spatial.rank_projection), then
                   n_filters spatial filters per band (Ledoit-Wolf shrinkage),
                   feature = log of the variance of each filtered signal
                   -> bands x n_filters features (6 x 4 = 24)
  3. selection     MIBIF: rank features by mutual information with the class,
                   keep the best k_best, and (2 classes) add the paired CSP
                   filter of each selected one (CSP filters come in pairs: the
                   largest and smallest eigenvalue; with component_order
                   "alternate" they are filters 0/1, 2/3 of each band)
  4. classifier    linear discriminant analysis
CSP and the selection learn from labels, so they are fitted on the training
subjects of each fold only (the pipeline calls fit per fold).
"""
from functools import partial

import mne
import numpy as np
from mne.decoding import CSP
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import mutual_info_classif

from eegpipe.spatial import project, rank_projection

KIND = "sklearn"
mne.set_log_level("WARNING")

REFERENCES = [
    "Ang KK, Chin ZY, Zhang H, Guan C. Filter Bank Common Spatial Pattern (FBCSP) in "
    "Brain-Computer Interface. IJCNN 2008, pp. 2390-2397. doi:10.1109/IJCNN.2008.4634130 "
    "(filter bank + CSP per band + mutual-information feature selection (MIBIF))",
    "Ang KK, Chin ZY, Wang C, Guan C, Zhang H. Filter bank common spatial pattern algorithm on "
    "BCI competition IV datasets 2a and 2b. Front Neurosci. 2012;6:39. "
    "doi:10.3389/fnins.2012.00039 (MIBIF with paired CSP features, k = 4)",
    "He H, Wu D. Transfer Learning for Brain-Computer Interfaces: A Euclidean Space Data "
    "Alignment Approach. IEEE Trans Biomed Eng. 2020;67(2):399-410 (Euclidean alignment)",
]

BANDS = [[8, 12], [12, 16], [16, 20], [20, 24], [24, 28], [28, 32]]
DEFAULTS = {"data": {"filter_bank": BANDS}}


class FBCSP(BaseEstimator, ClassifierMixin):
    def __init__(self, n_bands=len(BANDS), n_filters=4, k_best=4, reg="ledoit_wolf",
                 pair=True, seed=0):
        self.n_bands = n_bands
        self.n_filters = n_filters
        self.k_best = k_best
        self.reg = reg
        self.pair = pair
        self.seed = seed

    def _bands(self, X):
        N, BC, T = X.shape
        if BC % self.n_bands:
            raise ValueError(f"{BC} channels cannot be split into {self.n_bands} bands - "
                             "set data.filter_bank to match model.n_bands")
        return X.reshape(N, self.n_bands, BC // self.n_bands, T).astype(np.float64)

    def _features(self, X):
        Xb = self._bands(X)
        return np.concatenate([csp.transform(project(P, Xb[:, b]))
                               for b, (P, csp) in enumerate(zip(self.proj_, self.csp_))], axis=1)

    def fit(self, X, y):
        Xb = self._bands(X)
        self.classes_ = np.unique(y)
        order = "alternate" if len(self.classes_) == 2 else "mutual_info"
        # drop the signal-free direction left by re-referencing (see eegpipe.spatial)
        self.proj_ = [rank_projection(Xb[:, b]) for b in range(self.n_bands)]
        self.csp_ = [CSP(n_components=self.n_filters, reg=self.reg, log=True,
                         component_order=order).fit(project(P, Xb[:, b]), y)
                     for b, P in enumerate(self.proj_)]
        F = self._features(X)
        mi = partial(mutual_info_classif, random_state=self.seed)(F, y)
        best = list(np.argsort(mi)[::-1][:self.k_best])
        selected = set(best)
        if self.pair and len(self.classes_) == 2:
            for f in best:                      # partner: same band, other filter of the pair
                band, i = divmod(f, self.n_filters)
                selected.add(band * self.n_filters + (i ^ 1))
        self.selected_ = np.array(sorted(selected))
        self.mutual_info_ = mi
        self.lda_ = LinearDiscriminantAnalysis().fit(F[:, self.selected_], y)
        return self

    def predict_proba(self, X):
        return self.lda_.predict_proba(self._features(X)[:, self.selected_])

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


def build(n_channels, n_times, n_classes, sfreq, n_bands=len(BANDS), n_filters=4, k_best=4,
          reg="ledoit_wolf", pair=True, seed=0):
    """Hyperparameters: n_bands (must match data.filter_bank), CSP filters per band,
    number of features picked by mutual information (before pairing), CSP
    covariance regularisation, add paired filters, seed of the MI estimator."""
    return FBCSP(n_bands=n_bands, n_filters=n_filters, k_best=k_best, reg=reg, pair=pair, seed=seed)
