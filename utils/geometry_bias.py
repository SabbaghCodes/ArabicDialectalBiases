"""
Neighborhood / geometry bias: kNN overlap, silhouette by dialect,
dialect clustering index, MI(cluster, dialect), hubness/anisotropy, paired UMAP edges.
"""

from __future__ import annotations

import numpy as np


def knn_neighborhood_overlap(
    embs_a: np.ndarray,
    embs_b: np.ndarray,
    k: int = 5,
    metric: str = "cosine",
) -> float:
    """
    For paired embeddings (same order), compute mean Jaccard overlap of kNN neighborhoods.
    embs_a, embs_b: (n, dim). For each i, neighbors of i in A vs in B; overlap = |N_A(i) ∩ N_B(i)| / k.
    """
    from sklearn.neighbors import NearestNeighbors
    n = embs_a.shape[0]
    if embs_b.shape[0] != n:
        raise ValueError("embs_a and embs_b must have same number of rows.")
    k = min(k, n - 1)
    nn_a = NearestNeighbors(n_neighbors=k + 1, metric=metric).fit(embs_a)
    nn_b = NearestNeighbors(n_neighbors=k + 1, metric=metric).fit(embs_b)
    idx_a = nn_a.kneighbors(embs_a, return_distance=False)  # (n, k+1) includes self
    idx_b = nn_b.kneighbors(embs_b, return_distance=False)
    overlaps = []
    for i in range(n):
        set_a = set(idx_a[i, 1 : k + 1])  # exclude self
        set_b = set(idx_b[i, 1 : k + 1])
        inter = len(set_a & set_b)
        overlaps.append(inter / k if k else 0.0)
    return float(np.mean(overlaps))


def silhouette_by_dialect(
    embeddings: np.ndarray,
    dialect_labels: list[str],
    metric: str = "cosine",
) -> float:
    """
    Silhouette score with dialect as label. High = dialects form tight clusters
    (bad when meaning is controlled — we want meaning to drive geometry, not dialect).
    """
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y = le.fit_transform(dialect_labels)
    if len(np.unique(y)) < 2:
        return 0.0
    return float(silhouette_score(embeddings, y, metric=metric))


def dialect_clustering_index(
    embeddings: np.ndarray,
    dialect_labels: list[str],
    n_clusters: int | None = None,
) -> float:
    """
    Ratio of between-dialect to within-dialect variance (like F-statistic).
    High = strong clustering by dialect. If n_clusters given, use KMeans and then
    compare cluster assignment to dialect (optional).
    """
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y = le.fit_transform(dialect_labels)
    uniq = np.unique(y)
    if len(uniq) < 2:
        return 0.0
    global_mean = embeddings.mean(axis=0, keepdims=True)
    total_ss = np.sum((embeddings - global_mean) ** 2)
    within = 0.0
    for c in uniq:
        mask = y == c
        if mask.sum() < 2:
            continue
        cluster_mean = embeddings[mask].mean(axis=0, keepdims=True)
        within += np.sum((embeddings[mask] - cluster_mean) ** 2)
    between = total_ss - within
    if within <= 0:
        return 0.0
    return float(between / within)


def mi_cluster_dialect(
    embeddings: np.ndarray,
    dialect_labels: list[str],
    n_clusters: int = 10,
) -> float:
    """
    Mutual information between KMeans cluster assignment and dialect label.
    High = dialect is predictable from geometry (representational bias).
    """
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import LabelEncoder
    from sklearn.metrics import mutual_info_score
    k = min(n_clusters, len(np.unique(dialect_labels)), embeddings.shape[0] - 1)
    if k < 2:
        return 0.0
    km = KMeans(n_clusters=k, random_state=0, n_init=10).fit(embeddings)
    le = LabelEncoder()
    y_dial = le.fit_transform(dialect_labels)
    return float(mutual_info_score(km.labels_, y_dial))


def paired_umap_edge_lengths(
    embs_src: np.ndarray,
    embs_tgt: np.ndarray,
    reducer=None,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    metric: str = "cosine",
    random_state: int = 42,
) -> np.ndarray:
    """
    Embed with UMAP, then for each paired (src_i, tgt_i) compute Euclidean distance
    in UMAP space. Returns (n,) edge lengths. Pairs are same index in embs_src and embs_tgt.
    """
    try:
        import umap
    except ImportError:
        raise ImportError("umap-learn required for paired_umap_edge_lengths")
    n = embs_src.shape[0]
    if embs_tgt.shape[0] != n:
        raise ValueError("embs_src and embs_tgt must have same length.")
    combined = np.vstack([embs_src, embs_tgt])
    if reducer is None:
        reducer = umap.UMAP(
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            metric=metric,
            random_state=random_state,
        )
        emb_2d = reducer.fit_transform(combined)
    else:
        emb_2d = reducer.transform(combined)
    half = n
    src_2d = emb_2d[:half]
    tgt_2d = emb_2d[half:]
    lengths = np.linalg.norm(src_2d - tgt_2d, axis=1)
    return lengths


def hubness_per_dialect(
    embeddings: np.ndarray,
    dialect_labels: list[str],
    k: int = 10,
) -> dict[str, float]:
    """
    Per-dialect "hubness": fraction of points that appear in top-k of others.
    High hubness = some points are over-represented as neighbors (anisotropy).
    Returns dict dialect -> mean hubness (share of neighbors that include this point).
    """
    from sklearn.neighbors import NearestNeighbors
    n = embeddings.shape[0]
    k = min(k, n - 1)
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(embeddings)
    idx = nn.kneighbors(embeddings, return_distance=False)[:, 1:]  # (n, k)
    # For each point j, count how many other points have j in their kNN
    in_degree = np.zeros(n)
    for i in range(n):
        for j in idx[i]:
            in_degree[j] += 1
    out = {}
    for d in np.unique(dialect_labels):
        mask = np.array(dialect_labels) == d
        out[str(d)] = float(np.mean(in_degree[mask]) / k) if mask.sum() else 0.0
    return out
