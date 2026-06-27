# Visualizations: heatmaps, bars, entropy, attention, UMAP, invariance, distribution shift

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    import seaborn as sns
except ImportError:
    sns = None


def _safe_sns():
    if sns is None:
        raise ImportError("seaborn required for some viz functions")
    return sns


def plot_heatmap(S, all_dialects, title="Mean cosine similarity", figsize=(10, 8), vmin=0.0, vmax=1.0):
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    _safe_sns().heatmap(S, xticklabels=all_dialects, yticklabels=all_dialects, cmap="viridis", ax=ax, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.invert_xaxis()
    ax.invert_yaxis()
    plt.xticks(rotation=90)
    plt.tight_layout()
    return fig


def plot_centrality_bar(metrics_df, title="Dialect centrality", ylim=None):
    fig, ax = plt.subplots(1, 1, figsize=(10, 4))
    m = metrics_df.sort_values("centrality", ascending=False)
    _safe_sns().barplot(data=m, x="dialect", y="centrality", color="steelblue", ax=ax)
    ax.set_title(title)
    if ylim is not None:
        ax.set_ylim(ylim)
    plt.xticks(rotation=90)
    plt.tight_layout()
    return fig


def plot_dispersion_bar(metrics_df, title="Dialect similarity dispersion", ylim=None):
    fig, ax = plt.subplots(1, 1, figsize=(10, 4))
    m = metrics_df.sort_values("dispersion", ascending=False)
    _safe_sns().barplot(data=m, x="dialect", y="dispersion", color="salmon", ax=ax)
    ax.set_title(title)
    if ylim is not None:
        ax.set_ylim(ylim)
    plt.xticks(rotation=90)
    plt.tight_layout()
    return fig


def plot_sim_to_msa_bar(metrics_df, title="Similarity to MSA", ylim=None):
    if "sim_to_MSA" not in metrics_df.columns:
        return None
    fig, ax = plt.subplots(1, 1, figsize=(10, 4))
    m = metrics_df.sort_values("sim_to_MSA", ascending=False)
    _safe_sns().barplot(data=m, x="dialect", y="sim_to_MSA", color="seagreen", ax=ax)
    ax.set_title(title)
    if ylim is not None:
        ax.set_ylim(ylim)
    plt.xticks(rotation=90)
    plt.tight_layout()
    return fig


def plot_dendrogram(S, all_dialects, title="Dialect clustering (1 - mean cosine similarity)", figsize=(12, 5), ylim=None):
    """Hierarchical clustering dendrogram from similarity matrix S (1 - S as distance)."""
    from scipy.cluster.hierarchy import linkage, dendrogram
    from scipy.spatial.distance import squareform
    D = 1.0 - np.asarray(S, dtype=float)
    np.fill_diagonal(D, 0.0)
    D_condensed = squareform(D, checks=False)
    Z = linkage(D_condensed, method="average")
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    dendrogram(Z, labels=all_dialects, leaf_rotation=90, ax=ax)
    ax.set_title(title)
    ax.set_ylabel("Distance")
    if ylim is not None:
        ax.set_ylim(ylim)
    plt.tight_layout()
    return fig


def plot_entropy_profile(entropy_by_dialect, dialect_labels, layers=None, ylim=None):
    n_layers = len(entropy_by_dialect[0])
    layers = layers or np.arange(n_layers)
    fig, ax = plt.subplots(1, 1, figsize=(10, 4))
    for ent, lab in zip(entropy_by_dialect, dialect_labels):
        ax.plot(layers, ent, label=lab, alpha=0.7)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Mean attention entropy")
    ax.set_title("Attention entropy per layer by dialect")
    if ylim is not None:
        ax.set_ylim(ylim)
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    return fig


def plot_attention_consistency_bar(layer_variance, layers=None, ylim=None):
    n = len(layer_variance)
    layers = layers or np.arange(n)
    fig, ax = plt.subplots(1, 1, figsize=(10, 4))
    ax.bar(layers, layer_variance, color="coral", alpha=0.8)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Variance of entropy across dialects")
    ax.set_title("Dialect attention consistency (variance per layer)")
    if ylim is not None:
        ax.set_ylim(ylim)
    plt.tight_layout()
    return fig


def get_token_labels_for_heatmap(tokenizer, token_ids, decode_backend=True):
    """Decode token IDs to strings for heatmap labels. RTL-friendly if arabic_reshaper available."""
    try:
        ids = list(token_ids)
        if hasattr(tokenizer, "decode"):
            s = tokenizer.decode(ids, skip_special_tokens=True)
        else:
            s = " ".join(str(i) for i in ids)
        if decode_backend and hasattr(tokenizer, "backend"):
            try:
                s = tokenizer.backend.decode(ids)
            except Exception:
                pass
        try:
            import arabic_reshaper
            from bidi.algorithm import get_display
            s = get_display(arabic_reshaper.reshape(s))
        except ImportError:
            pass
        return s
    except Exception:
        return " ".join(str(i) for i in token_ids)


def plot_attention_heatmap_pair(attn_a, attn_b, label_a="A", label_b="B", token_labels_a=None, token_labels_b=None, vmin=0.0, vmax=1.0):
    if hasattr(attn_a, "float"):
        attn_a = attn_a.float().numpy()
    if hasattr(attn_b, "float"):
        attn_b = attn_b.float().numpy()
    if attn_a.ndim == 4:
        attn_a = attn_a.mean(axis=(0, 1))
    if attn_b.ndim == 4:
        attn_b = attn_b.mean(axis=(0, 1))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    im0 = axes[0].imshow(attn_a, aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
    axes[0].set_title(label_a)
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    im1 = axes[1].imshow(attn_b, aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
    axes[1].set_title(label_b)
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    fig.colorbar(im1, ax=axes, shrink=0.6, label="Attention")
    if token_labels_a:
        axes[0].set_xticklabels(token_labels_a, rotation=90)
    if token_labels_b:
        axes[1].set_xticklabels(token_labels_b, rotation=90)
    axes[0].invert_xaxis()
    axes[1].invert_xaxis()
    plt.tight_layout()
    return fig


def plot_embedding_tsne_umap(embeddings, dialect_labels, method="umap", n_components=2, random_state=42):
    X = np.asarray(embeddings)
    n_samples = X.shape[0]
    if n_samples < 2:
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        ax.set_title(f"Embeddings ({method.upper()}) by dialect (too few points)")
        plt.tight_layout()
        return fig
    if method == "umap":
        try:
            import umap
            n_neighbors = min(15, max(2, n_samples - 1))
            reducer = umap.UMAP(n_components=n_components, n_neighbors=n_neighbors, random_state=random_state)
            coords = reducer.fit_transform(X)
        except ImportError:
            from sklearn.manifold import TSNE
            perplexity = max(1, min(30, n_samples - 1))
            coords = TSNE(n_components=n_components, perplexity=perplexity, random_state=random_state).fit_transform(X)
    else:
        from sklearn.manifold import TSNE
        perplexity = max(1, min(30, n_samples - 1))
        coords = TSNE(n_components=n_components, perplexity=perplexity, random_state=random_state).fit_transform(X)
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    for d in np.unique(dialect_labels):
        mask = np.array(dialect_labels) == d
        ax.scatter(coords[mask, 0], coords[mask, 1], label=d, alpha=0.6)
    ax.set_title(f"Embeddings ({method.upper()}) by dialect")
    ax.legend(bbox_to_anchor=(1.05, 1), fontsize=8)
    plt.tight_layout()
    return fig


def plot_attention_similarity_table(compare_results, layer_labels=None):
    if isinstance(compare_results, dict):
        df = pd.DataFrame([compare_results])
    else:
        df = pd.DataFrame(compare_results)
    if layer_labels and len(layer_labels) == len(df):
        df.insert(0, "layer", layer_labels)
    try:
        from IPython.display import display
        display(df)
    except ImportError:
        print(df.to_string())
    return df


def plot_invariance_curve(layer_values, layers=None, title="Representation invariance (CKA) by layer", ylabel="CKA", ylim=None):
    layers = layers or np.arange(len(layer_values))
    fig, ax = plt.subplots(1, 1, figsize=(8, 4))
    ax.plot(layers, layer_values, marker="o", markersize=4)
    ax.set_xlabel("Layer")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim is not None:
        ax.set_ylim(ylim)
    plt.tight_layout()
    return fig


def plot_paired_umap_edges(embs_src, embs_tgt, dialect_labels_src=None, n_neighbors=15, random_state=42, xlim=None):
    from .geometry_bias import paired_umap_edge_lengths
    lengths = paired_umap_edge_lengths(embs_src, embs_tgt, n_neighbors=n_neighbors, random_state=random_state)
    fig, ax = plt.subplots(1, 1, figsize=(8, 4))
    ax.hist(lengths, bins=30, color="steelblue", edgecolor="black", alpha=0.7)
    ax.set_xlabel("Paired UMAP edge length")
    ax.set_ylabel("Count")
    ax.set_title("Distribution of paired (MSA–dialect) edge lengths in UMAP space")
    if xlim is not None:
        ax.set_xlim(xlim)
    plt.tight_layout()
    return fig


def plot_distribution_shift(probs_a, probs_b, top_k=20, label_a="MSA", label_b="Dialect"):
    """Top-k bar comparison: show prob mass on top tokens for two distributions."""
    pa = np.asarray(probs_a).ravel()
    pb = np.asarray(probs_b).ravel()
    idx_a = np.argsort(-pa)[:top_k]
    idx_b = np.argsort(-pb)[:top_k]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(range(top_k), pa[idx_a], color="steelblue", alpha=0.8)
    axes[0].set_title(f"Top-{top_k} tokens ({label_a})")
    axes[0].set_xticks(range(top_k))
    axes[0].set_xticklabels([str(i) for i in idx_a], rotation=90)
    axes[1].bar(range(top_k), pb[idx_b], color="coral", alpha=0.8)
    axes[1].set_title(f"Top-{top_k} tokens ({label_b})")
    axes[1].set_xticks(range(top_k))
    axes[1].set_xticklabels([str(i) for i in idx_b], rotation=90)
    plt.tight_layout()
    return fig
