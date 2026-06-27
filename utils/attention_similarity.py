# Attention similarity: offset profile, JS, DTW, OT; compare two sentences

import numpy as np
import torch

from .output_divergence import js_divergence


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.float().numpy()
    return np.asarray(x)


def offset_profile(attn_a, attn_b, max_offset=None):
    """
    attn_a (q_a, k_a), attn_b (q_b, k_b). Build profile of JS/overlap at different offsets
    (align by shifting one sequence). Returns list of (offset, score) or similar.
    Simplified: average over rows, then compare row distributions at best offset.
    """
    a = _to_numpy(attn_a)
    b = _to_numpy(attn_b)
    if a.ndim == 4:
        a = a.mean(axis=(0, 1))  # (q, k)
    if b.ndim == 4:
        b = b.mean(axis=(0, 1))
    q_a, k_a = a.shape
    q_b, k_b = b.shape
    max_off = max_offset or min(q_a, q_b) - 1
    best_js = 1.0
    best_offset = 0
    for offset in range(-max_off, max_off + 1):
        i_start_a = max(0, offset)
        i_start_b = max(0, -offset)
        n = min(q_a - i_start_a, q_b - i_start_b, k_a - i_start_a, k_b - i_start_b)
        if n <= 0:
            continue
        ra = a[i_start_a : i_start_a + n].mean(axis=0)
        rb = b[i_start_b : i_start_b + n].mean(axis=0)
        if ra.shape[0] != rb.shape[0]:
            m = min(ra.shape[0], rb.shape[0])
            ra, rb = ra[:m], rb[:m]
        js = js_divergence(ra, rb)
        if js < best_js:
            best_js = js
            best_offset = offset
    return best_offset, 1.0 - best_js


def attention_similarity_offset_js(attn_a, attn_b):
    """Single scalar: 1 - best JS at any offset (higher = more similar)."""
    _, sim = offset_profile(attn_a, attn_b)
    return float(sim)


def attention_similarity_dtw(attn_a, attn_b):
    """DTW on row vectors (query positions) of mean-over-heads attention."""
    from .token_alignment import dtw_token_features
    a = _to_numpy(attn_a)
    b = _to_numpy(attn_b)
    if a.ndim == 4:
        a = a.mean(axis=1)  # (layers, q, k) -> take one layer or mean
        a = a.mean(axis=0)  # (q, k)
    if b.ndim == 4:
        b = b.mean(axis=1).mean(axis=0)
    dist, _ = dtw_token_features(a, b)
    max_d = max(a.shape[0], b.shape[0]) * 2
    return float(max(0, 1 - dist / max_d))


def attention_similarity_ot(attn_a, attn_b, token_embs_a=None, token_embs_b=None):
    """
    OT alignment using token_embs; then compare aligned attention. If embs missing, skip OT.
    """
    try:
        from .token_alignment import ot_alignment_matrix, aligned_attention_similarity
    except ImportError:
        return None
    if token_embs_a is None or token_embs_b is None:
        return None
    a = _to_numpy(attn_a)
    b = _to_numpy(attn_b)
    if a.ndim == 4:
        a = a.mean(axis=(0, 1))
    if b.ndim == 4:
        b = b.mean(axis=(0, 1))
    ea = _to_numpy(token_embs_a)
    eb = _to_numpy(token_embs_b)
    if ea.shape[0] != a.shape[0] or eb.shape[0] != b.shape[0]:
        return None
    try:
        P = ot_alignment_matrix(ea, eb)
        return aligned_attention_similarity(a, b, P)
    except Exception:
        return None


def compare_attention_pair(attn_a, attn_b, token_embs_a=None, token_embs_b=None):
    """Return dict: offset_js, dtw_sim, ot_sim (if available)."""
    out = {
        "offset_js": attention_similarity_offset_js(attn_a, attn_b),
        "dtw_sim": attention_similarity_dtw(attn_a, attn_b),
    }
    ot_sim = attention_similarity_ot(attn_a, attn_b, token_embs_a, token_embs_b)
    if ot_sim is not None:
        out["ot_sim"] = ot_sim
    return out


def compare_attention_full(attn_list_a, attn_list_b, token_embs_list_a=None, token_embs_list_b=None):
    """Per-layer comparison. attn_list_*: list of (n_heads, q, k) or (q,k)."""
    n = min(len(attn_list_a), len(attn_list_b))
    rows = []
    for i in range(n):
        embs_a = token_embs_list_a[i] if token_embs_list_a else None
        embs_b = token_embs_list_b[i] if token_embs_list_b else None
        rows.append(compare_attention_pair(attn_list_a[i], attn_list_b[i], embs_a, embs_b))
    return rows


def compare_two_sentences_attention(model, tokenizer, text_a, text_b, max_length=128):
    """
    Get attention for two texts, then compare. Returns dict with layer-wise and aggregate.
    Uses eager attention; converts bfloat16 to float for numpy.
    """
    from .attention import get_attention_weights
    from .embeddings import get_token_embeddings
    attns_a = get_attention_weights(model, tokenizer, [text_a], max_length=max_length)
    attns_b = get_attention_weights(model, tokenizer, [text_b], max_length=max_length)
    if not attns_a or not attns_b:
        return {}
    attn_a = attns_a[0]
    attn_b = attns_b[0]
    embs_a = get_token_embeddings(model, tokenizer, text_a, max_length=max_length)
    embs_b = get_token_embeddings(model, tokenizer, text_b, max_length=max_length)
    embs_a = embs_a.float().numpy() if isinstance(embs_a, torch.Tensor) else embs_a
    embs_b = embs_b.float().numpy() if isinstance(embs_b, torch.Tensor) else embs_b
    pair = compare_attention_pair(attn_a, attn_b, embs_a, embs_b)
    return pair
