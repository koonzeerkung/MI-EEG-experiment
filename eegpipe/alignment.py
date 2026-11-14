"""Euclidean alignment (He & Wu 2020, IEEE TBME 67(2)).

Each subject's trials are multiplied by R^-1/2, where R is the mean spatial
covariance of that subject's trials. After this, every subject's average
covariance is the identity, which removes much of the between-person
difference. No labels are needed, so a new Emotiv user only has to record a
few minutes of data before using the model.
"""
import numpy as np


def ea_matrix(X):
    """R^-1/2 for trials X (trials x channels x samples). Pseudo-inverse: with an
    average reference the covariance has one zero eigenvalue."""
    X = np.asarray(X, dtype=np.float64)
    R = np.einsum("nct,ndt->cd", X, X) / (X.shape[0] * X.shape[2])
    w, V = np.linalg.eigh(R)
    inv_sqrt = np.where(w > w.max() * 1e-8, 1.0 / np.sqrt(np.clip(w, 1e-30, None)), 0.0)
    return (V * inv_sqrt) @ V.T


def apply(X, M):
    return np.einsum("ij,njt->nit", M, X).astype(np.float32)


def align_per_subject(X, subject, n_blocks=1):
    """Align every subject with its own matrix. Returns aligned X and {subject: M}.
    n_blocks > 1 (filter bank): X holds n_blocks band blocks of the same channels;
    each band gets its own matrix, so bands are not mixed. M is then a list."""
    if n_blocks > 1:
        N, BC, T = X.shape
        Xb = X.reshape(N, n_blocks, BC // n_blocks, T)
        parts = [align_per_subject(Xb[:, b], subject) for b in range(n_blocks)]
        out = np.stack([p[0] for p in parts], axis=1).reshape(N, BC, T)
        return out, {s: [p[1][s] for p in parts] for s in parts[0][1]}
    out = np.empty_like(X, dtype=np.float32)
    mats = {}
    for s in np.unique(subject):
        m = subject == s
        mats[int(s)] = ea_matrix(X[m])
        out[m] = apply(X[m], mats[int(s)])
    return out, mats
