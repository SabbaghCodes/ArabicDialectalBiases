# Causal / attribution consistency: integrated gradients, saliency, activation patching

import numpy as np


def integrated_gradients_similarity(attr_a, attr_b, alignment_matrix=None):
    """
    attr_a, attr_b: (seq_a,) and (seq_b,) token attributions. If alignment_matrix P (seq_a, seq_b)
    is given, transport attr_a and compare to attr_b; else require same length and correlate.
    Returns correlation or aligned correlation.
    """
    attr_a = np.asarray(attr_a).ravel()
    attr_b = np.asarray(attr_b).ravel()
    if alignment_matrix is not None:
        # Soft alignment: attr_a_transported = P.T @ attr_a has shape (seq_b,)
        P = np.asarray(alignment_matrix)
        attr_a_t = P.T @ attr_a
        if np.std(attr_a_t) == 0 or np.std(attr_b) == 0:
            return 0.0
        return float(np.corrcoef(attr_a_t, attr_b)[0, 1])
    if len(attr_a) != len(attr_b):
        return 0.0
    if np.std(attr_a) == 0 or np.std(attr_b) == 0:
        return 0.0
    return float(np.corrcoef(attr_a, attr_b)[0, 1])


def saliency_map_correlation(sal_a, sal_b):
    """Correlation between two saliency maps (flattened)."""
    a = np.asarray(sal_a).ravel()
    b = np.asarray(sal_b).ravel()
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    a, b = a[:n], b[:n]
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def dialect_sensitivity_per_layer(
    layer_embs_msa_list,
    layer_embs_dial_list,
    output_divergence_fn,
    patch_layer_idx=None,
):
    """
    Activation patching: for each layer L, patch dialect activations with MSA activations
    at L and compute output divergence. High effect = that layer causes divergence.
    layer_embs_*_list: list of (n, dim) per layer. output_divergence_fn(embs_msa, embs_dial) -> scalar.
    If patch_layer_idx is given, only patch that layer; else return per-layer effect (placeholder:
    we'd need full forward with patching; here we return a stub that compares layerwise CKA distance).
    """
    from .representation_similarity import cka
    n_layers = min(len(layer_embs_msa_list), len(layer_embs_dial_list))
    effects = []
    for ell in range(n_layers):
        # Proxy: 1 - CKA at this layer (higher = more different = more "sensitivity")
        sim = cka(layer_embs_msa_list[ell], layer_embs_dial_list[ell])
        effects.append(1.0 - sim)
    return np.array(effects)
