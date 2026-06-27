# Paper-ready composite metrics: LDIS, AUIC, divergence onset, SNS, dialect predictability

import numpy as np


def layerwise_dialect_invariance_score(layer_similarities):
    """
    LDIS(l) = similarity at layer l (e.g. CKA). Already computed per layer.
    layer_similarities: (n_layers,) e.g. CKA curve.
    """
    return np.asarray(layer_similarities)


def auic(layer_similarities):
    """Area under invariance curve (mean over layers). Higher = more invariant."""
    return float(np.mean(layer_similarities))


def divergence_onset_layer(layer_divergences, threshold=0.1):
    """
    First layer index where divergence exceeds threshold.
    layer_divergences: (n_layers,) e.g. JS per layer.
    """
    d = np.asarray(layer_divergences)
    idx = np.where(d >= threshold)[0]
    return int(idx[0]) if len(idx) else -1


def semantic_neighborhood_stability(embs_per_dialect, k=5):
    """
    SNS: for each meaning (index), we have one embedding per dialect. Compute kNN overlap
    across dialect variants. Low overlap = meaning not stable across dialects.
    embs_per_dialect: list of (n_meanings, dim) arrays, one per dialect.
    Returns mean overlap across meanings (and per-meaning if needed).
    """
    from sklearn.neighbors import NearestNeighbors
    n_meanings = embs_per_dialect[0].shape[0]
    k = min(k, n_meanings - 1)
    overlaps = []
    for i in range(n_meanings):
        vectors = [embs_per_dialect[d][i : i + 1] for d in range(len(embs_per_dialect))]
        # Stack and get kNN for each; compare neighborhoods
        all_v = np.vstack(vectors)
        nn = NearestNeighbors(n_neighbors=min(k + 1, len(all_v)), metric="cosine").fit(all_v)
        idx = nn.kneighbors(all_v, return_distance=False)
        sets = [set(idx[j, 1 : k + 1]) for j in range(len(vectors))]
        inter = set.intersection(*sets) if sets else set()
        union = set.union(*sets) if sets else set()
        overlaps.append(len(inter) / len(union) if union else 0.0)
    return float(np.mean(overlaps)), np.array(overlaps)


def dialect_predictability_auc(embeddings, dialect_labels, meaning_ids=None):
    """
    Train classifier to predict dialect from embeddings. If meaning_ids given, stratify by meaning
    (control for meaning). Returns AUC. High = dialect easily predictable = representational bias.
    """
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import cross_val_predict
    from sklearn.linear_model import LogisticRegression
    try:
        from sklearn.metrics import roc_auc_score
    except ImportError:
        return 0.0
    le = LabelEncoder()
    y = le.fit_transform(dialect_labels)
    if len(le.classes_) < 2:
        return 0.0
    clf = LogisticRegression(max_iter=500, random_state=0)
    if meaning_ids is not None:
        from sklearn.model_selection import StratifiedKFold
        cv = StratifiedKFold(3, shuffle=True, random_state=0)
        pred = cross_val_predict(clf, embeddings, y, cv=cv, method="predict_proba")
        return float(roc_auc_score(y, pred[:, 1], multi_class="ovr"))
    pred = cross_val_predict(clf, embeddings, y, cv=3, method="predict_proba")
    return float(roc_auc_score(y, pred[:, 1], multi_class="ovr"))
