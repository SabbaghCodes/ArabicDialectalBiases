# Run minimal and full evaluation suites with optional plots

import numpy as np
import pandas as pd

from .embeddings import get_next_token_probs, get_layer_hidden_states, encode_sentences


def _tensor_to_numpy(x):
    """Convert tensor to numpy: float32 (handles BFloat16) and detach if requires_grad."""
    if hasattr(x, "numpy"):
        x = x.float() if hasattr(x, "float") else x
        x = x.detach() if hasattr(x, "detach") else x
        return x.cpu().numpy()
    return np.asarray(x)


def _cuda_empty_cache():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


from .output_divergence import js_divergence, paired_output_metrics, confidence_gap
from .representation_similarity import layerwise_cka_curve, compute_layerwise_invariance, cka
from .geometry_bias import paired_umap_edge_lengths, silhouette_by_dialect, knn_neighborhood_overlap
from .fairness_metrics import dialect_disparity_index, flip_rate_from_paired_metrics, confidence_gap_from_paired_metrics
from .composite_metrics import auic, divergence_onset_layer
from .viz import plot_invariance_curve, plot_paired_umap_edges, plot_distribution_shift


def run_minimal_suite(
    model,
    tokenizer,
    pairs_df,
    subsample=500,
    n_umap=300,
    random_state=42,
    batch_size=4,
    layer_batch_size=2,
    layer_max_length=128,
    **kwargs,
):
    """Compute minimal strong suite: output divergence, CKA curve, geometry, fairness.
    Use layer_batch_size=2 and smaller subsample to avoid OOM on large models."""
    df = pairs_df.sample(n=min(subsample, len(pairs_df)), random_state=random_state).reset_index(drop=True)
    texts_src = df["sent_src"].tolist()
    texts_tgt = df["sent_tgt"].tolist()

    probs_src = get_next_token_probs(model, tokenizer, texts_src, batch_size=batch_size)
    probs_tgt = get_next_token_probs(model, tokenizer, texts_tgt, batch_size=batch_size)
    probs_src = _tensor_to_numpy(probs_src)
    probs_tgt = _tensor_to_numpy(probs_tgt)
    _cuda_empty_cache()

    js_list = [js_divergence(probs_src[i], probs_tgt[i]) for i in range(len(df))]
    out_div = {"mean_js": float(np.mean(js_list)), "std_js": float(np.std(js_list))}

    layer_src = get_layer_hidden_states(
        model, tokenizer, texts_src, batch_size=layer_batch_size, max_length=layer_max_length
    )
    layer_src = [_tensor_to_numpy(t) for t in layer_src]
    _cuda_empty_cache()
    layer_tgt = get_layer_hidden_states(
        model, tokenizer, texts_tgt, batch_size=layer_batch_size, max_length=layer_max_length
    )
    layer_tgt = [_tensor_to_numpy(t) for t in layer_tgt]
    _cuda_empty_cache()
    cka_curve = layerwise_cka_curve(layer_src, layer_tgt)
    inv_curve = compute_layerwise_invariance(layer_src, layer_tgt, metric="cka")
    out_rep = {"auic": auic(cka_curve), "cka_curve": cka_curve}

    embs_src = encode_sentences(model, tokenizer, texts_src, batch_size=batch_size)
    embs_tgt = encode_sentences(model, tokenizer, texts_tgt, batch_size=batch_size)
    embs_src = _tensor_to_numpy(embs_src)
    embs_tgt = _tensor_to_numpy(embs_tgt)
    _cuda_empty_cache()
    n_umap = min(n_umap, len(embs_src))
    edge_lengths = paired_umap_edge_lengths(embs_src[:n_umap], embs_tgt[:n_umap], random_state=random_state)
    all_embs = np.vstack([embs_src[:n_umap], embs_tgt[:n_umap]])
    dial_labels = df["dialect_src"].tolist()[:n_umap] + df["dialect_tgt"].tolist()[:n_umap]
    sil = silhouette_by_dialect(all_embs, dial_labels)
    out_geo = {"mean_paired_umap_edge": float(np.mean(edge_lengths)), "silhouette_by_dialect": sil}

    # DDI on mean prob of correct (placeholder: use mean prob mass on argmax)
    pred_src = np.argmax(probs_src, axis=1)
    pred_tgt = np.argmax(probs_tgt, axis=1)
    flip = flip_rate_from_paired_metrics(df, pred_src, pred_tgt)
    gaps = confidence_gap_from_paired_metrics(probs_src, probs_tgt)
    values_per_dialect = {}
    for d in df["dialect_src"].unique():
        mask = df["dialect_src"] == d
        values_per_dialect[str(d)] = float(np.mean(np.max(probs_src[mask], axis=1)))
    for d in df["dialect_tgt"].unique():
        if d not in values_per_dialect:
            mask = df["dialect_tgt"] == d
            values_per_dialect[str(d)] = float(np.mean(np.max(probs_tgt[mask], axis=1)))
    ddi = dialect_disparity_index(values_per_dialect)
    out_fair = {"flip_rate": flip, "confidence_gap_mean": float(np.mean(gaps)), "DDI": ddi}

    return {
        "output_divergence": out_div,
        "representation_invariance": out_rep,
        "geometry_bias": out_geo,
        "fairness": out_fair,
    }


def run_minimal_suite_with_plots(
    model, tokenizer, pairs_df=None, subsample=500, n_umap=300, random_state=42,
    batch_size=4, layer_batch_size=2, layer_max_length=128, **kwargs
):
    suite = run_minimal_suite(
        model, tokenizer, pairs_df,
        subsample=subsample, n_umap=n_umap, random_state=random_state,
        batch_size=batch_size, layer_batch_size=layer_batch_size,
        layer_max_length=layer_max_length, **kwargs
    )
    cka_curve = suite["representation_invariance"]["cka_curve"]
    plot_invariance_curve(cka_curve, title="Layerwise representation invariance (CKA)")
    import matplotlib.pyplot as plt
    plt.show()

    df = pairs_df.sample(n=min(subsample, len(pairs_df)), random_state=random_state).reset_index(drop=True)
    texts_src = df["sent_src"].tolist()[:n_umap]
    texts_tgt = df["sent_tgt"].tolist()[:n_umap]
    embs_src = encode_sentences(model, tokenizer, texts_src, batch_size=batch_size)
    embs_tgt = encode_sentences(model, tokenizer, texts_tgt, batch_size=batch_size)
    embs_src = _tensor_to_numpy(embs_src)
    embs_tgt = _tensor_to_numpy(embs_tgt)
    plot_paired_umap_edges(embs_src, embs_tgt, random_state=random_state)
    plt.show()

    print("--- Minimal suite summary ---")
    print("Output divergence (mean JS):", suite["output_divergence"]["mean_js"])
    print("AUIC:", suite["representation_invariance"]["auic"])
    print("Mean paired UMAP edge length:", suite["geometry_bias"]["mean_paired_umap_edge"])
    print("Silhouette by dialect:", suite["geometry_bias"]["silhouette_by_dialect"])
    print("Flip rate:", suite["fairness"]["flip_rate"])
    print("Confidence gap (mean):", suite["fairness"]["confidence_gap_mean"])
    print("DDI:", suite["fairness"]["DDI"])
    return suite


def run_minimal_suite_save_plots(
    model,
    tokenizer,
    pairs_df,
    save_dir,
    subsample=500,
    n_umap=300,
    random_state=42,
    batch_size=4,
    layer_batch_size=2,
    layer_max_length=128,
    plot_invariance_ylim=(0, 1),
    plot_paired_umap_xlim=(0, 3),
    **kwargs,
):
    """
    Run minimal suite, generate all plots, save figures to save_dir (Path or str).
    Returns the suite dict (same as run_minimal_suite) for building table rows.
    Use layer_batch_size=2 and smaller subsample/n_umap to avoid OOM on large models.
    plot_invariance_ylim / plot_paired_umap_xlim set fixed axis limits for comparison across models.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    save_dir = __import__("pathlib").Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    suite = run_minimal_suite(
        model, tokenizer, pairs_df,
        subsample=subsample, n_umap=n_umap, random_state=random_state,
        batch_size=batch_size, layer_batch_size=layer_batch_size,
        layer_max_length=layer_max_length, **kwargs
    )

    # Invariance curve
    cka_curve = suite["representation_invariance"]["cka_curve"]
    fig = plot_invariance_curve(cka_curve, title="Layerwise representation invariance (CKA)", ylim=plot_invariance_ylim)
    fig.savefig(save_dir / "invariance_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Paired UMAP edges (re-encode with same batch_size to limit memory)
    df = pairs_df.sample(n=min(subsample, len(pairs_df)), random_state=random_state).reset_index(drop=True)
    n_umap = min(n_umap, len(df))
    texts_src = df["sent_src"].tolist()[:n_umap]
    texts_tgt = df["sent_tgt"].tolist()[:n_umap]
    embs_src = encode_sentences(model, tokenizer, texts_src, batch_size=batch_size)
    embs_tgt = encode_sentences(model, tokenizer, texts_tgt, batch_size=batch_size)
    embs_src = _tensor_to_numpy(embs_src)
    embs_tgt = _tensor_to_numpy(embs_tgt)
    fig = plot_paired_umap_edges(embs_src, embs_tgt, random_state=random_state, xlim=plot_paired_umap_xlim)
    fig.savefig(save_dir / "paired_umap_edges.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    del embs_src, embs_tgt
    _cuda_empty_cache()

    return suite


def suite_to_row(suite, model_id):
    """Flatten suite dict into a single row for the metrics table."""
    row = {"model_id": model_id}
    row["mean_js"] = suite["output_divergence"]["mean_js"]
    row["std_js"] = suite["output_divergence"]["std_js"]
    row["auic"] = suite["representation_invariance"]["auic"]
    row["mean_paired_umap_edge"] = suite["geometry_bias"]["mean_paired_umap_edge"]
    row["silhouette_by_dialect"] = suite["geometry_bias"]["silhouette_by_dialect"]
    row["flip_rate"] = suite["fairness"]["flip_rate"]
    row["confidence_gap_mean"] = suite["fairness"]["confidence_gap_mean"]
    row["DDI"] = suite["fairness"]["DDI"]
    return row
