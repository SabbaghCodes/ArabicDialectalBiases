"""
Representation similarity across layers: CKA, Procrustes, RSA.
Layerwise similarity and invariance curve.
"""

from __future__ import annotations

import numpy as np


def _center(X: np.ndarray) -> np.ndarray:
    """Center columns."""
    return X - X.mean(axis=0, keepdims=True)


def cka(X: np.ndarray, Y: np.ndarray, debias: bool = True) -> float:
    """
    Centered Kernel Alignment between activation matrices.
    X: (n_samples, n_features_x), Y: (n_samples, n_features_y).
    Returns value in [0, 1]; 1 = identical representation geometry.
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if X.shape[0] != Y.shape[0]:
        raise ValueError("X and Y must have same number of rows (samples).")
    X = _center(X)
    Y = _center(Y)
    # CKA = HSIC(X,Y) / sqrt(HSIC(X,X) * HSIC(Y,Y)); linear kernel K = X X'
    # HSIC(K,L) = (1/(n-1)^2) tr(K H L H) with H = I - 1/n 11'
    # For K = X X', H K H = X_c X_c' with X_c centered, so K_c = X_c X_c'
    K = X @ X.T
    L = Y @ Y.T
    n = K.shape[0]
    if debias and n > 1:
        # Same as (1/(n-1)^2) * (tr(K@L) - ...) for biased; use simple unbiased estimator
        # CKA = <K_c, L_c>_F / (||K_c||_F ||L_c||_F) with K_c = H K H
        H = np.eye(n) - np.ones((n, n)) / n
        K = H @ K @ H
        L = H @ L @ H
    numer = np.trace(K @ L)
    denom = np.sqrt(np.trace(K @ K) * np.trace(L @ L))
    if denom <= 0:
        return 0.0
    return float(np.clip(numer / denom, 0, 1))


def procrustes_error(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Procrustes alignment: find orthogonal W minimizing ||X W - Y||_F;
    return normalized residual (error) after alignment.
    X, Y: (n_samples, n_features). We align X to Y; if dims differ, use min dim.
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if X.shape[0] != Y.shape[0]:
        raise ValueError("X and Y must have same number of rows.")
    X = _center(X)
    Y = _center(Y)
    d = min(X.shape[1], Y.shape[1])
    X = X[:, :d]
    Y = Y[:, :d]
    U, _, Vt = np.linalg.svd(X.T @ Y, full_matrices=False)
    W = U @ Vt  # orthogonal
    residual = np.linalg.norm(X @ W - Y, "fro")
    scale = np.linalg.norm(Y, "fro")
    if scale <= 0:
        return 0.0
    return float(residual / scale)


def rsa_rdm(embeddings: np.ndarray) -> np.ndarray:
    """Representational dissimilarity matrix: 1 - cosine similarity (pairwise)."""
    X = np.asarray(embeddings, dtype=float)
    X = _center(X)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1
    X = X / norms
    sim = X @ X.T
    return 1.0 - np.clip(sim, -1, 1)


def rsa_correlation(RDM1: np.ndarray, RDM2: np.ndarray) -> float:
    """
    Correlation between upper triangles of two RDM matrices (excluding diagonal).
    Used to compare representation structure across conditions (e.g. MSA vs dialect).
    """
    n = RDM1.shape[0]
    if RDM2.shape[0] != n:
        raise ValueError("RDMs must have same size.")
    triu = np.triu_indices(n, k=1)
    r1 = RDM1[triu].ravel()
    r2 = RDM2[triu].ravel()
    if np.std(r1) == 0 or np.std(r2) == 0:
        return 0.0
    return float(np.corrcoef(r1, r2)[0, 1])


def layerwise_cka_curve(
    layer_embs_a: list[np.ndarray],
    layer_embs_b: list[np.ndarray],
) -> np.ndarray:
    """
    CKA between corresponding layers of two sets of activations.
    layer_embs_a[l] has shape (n_samples, dim_l); same n_samples for a and b.
    Returns (n_layers,) CKA values.
    """
    n_layers = min(len(layer_embs_a), len(layer_embs_b))
    out = []
    for i in range(n_layers):
        out.append(cka(layer_embs_a[i], layer_embs_b[i]))
    return np.array(out)


def compute_layerwise_invariance(
    layer_embs_msa: list[np.ndarray],
    layer_embs_dial: list[np.ndarray],
    metric: str = "cka",
) -> np.ndarray:
    """
    Layerwise invariance: for each layer, similarity between MSA and dialect representations.
    metric in ("cka", "procrustes"). For procrustes we return 1 - error so higher = more invariant.
    """
    n_layers = min(len(layer_embs_msa), len(layer_embs_dial))
    out = []
    for i in range(n_layers):
        if metric == "cka":
            out.append(cka(layer_embs_msa[i], layer_embs_dial[i]))
        else:
            err = procrustes_error(layer_embs_msa[i], layer_embs_dial[i])
            out.append(1.0 - min(err, 1.0))
    return np.array(out)
