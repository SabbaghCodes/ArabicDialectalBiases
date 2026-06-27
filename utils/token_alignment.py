# Token-level alignment: OT alignment, aligned attention, DTW

import numpy as np


def ot_alignment_matrix(embs_a, embs_b, reg=0.1):
    """OT plan P (n_a x n_b) from embs_a to embs_b. Requires POT."""
    try:
        import ot
    except ImportError:
        raise ImportError("POT required for ot_alignment_matrix")
    n_a, n_b = embs_a.shape[0], embs_b.shape[0]
    C = np.linalg.norm(embs_a[:, None] - embs_b[None, :], axis=2)
    a, b = np.ones(n_a) / n_a, np.ones(n_b) / n_b
    return ot.sinkhorn(a, b, C, reg=reg)


def aligned_attention_similarity(A, B, P):
    """Compare P^T A P to B. A (n_a,n_a), B (n_b,n_b), P (n_a,n_b)."""
    A_t = P.T @ A @ P
    diff = np.linalg.norm(A_t - B, "fro")
    scale = max(np.linalg.norm(B, "fro"), 1e-10)
    return float(max(0, 1 - diff / scale))


def dtw_token_features(seq_a, seq_b, metric="euclidean"):
    """DTW distance between (n_a,d) and (n_b,d). Returns (distance, path or empty)."""
    try:
        from dtaidistance import dtw
        if seq_a.ndim == 1:
            seq_a = seq_a.reshape(-1, 1)
        if seq_b.ndim == 1:
            seq_b = seq_b.reshape(-1, 1)
        dist = dtw.distance(seq_a, seq_b, use_c=False)
        return float(dist), np.array([])
    except ImportError:
        from fastdtw import fastdtw
        from scipy.spatial.distance import euclidean
        if seq_a.ndim == 1:
            seq_a = seq_a.reshape(-1, 1)
        if seq_b.ndim == 1:
            seq_b = seq_b.reshape(-1, 1)
        dist, path = fastdtw(seq_a, seq_b, dist=euclidean)
        return float(dist), np.array(path)
