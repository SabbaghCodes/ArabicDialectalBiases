"""
Output-distribution inconsistency: next-token (and layerwise) divergence between
semantically equivalent dialect pairs. Metrics: JS/KL, top-k overlap, Jaccard,
Spearman, Δ prob on shared top-k, flip rate, confidence gap.
"""

from __future__ import annotations


import numpy as np
import torch

try:
    from scipy.stats import spearmanr
except ImportError:
    spearmanr = None


def js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-10) -> float:
    """Jensen–Shannon divergence between two probability vectors (same support)."""
    p = np.asarray(p, dtype=float).ravel()
    q = np.asarray(q, dtype=float).ravel()
    p = p + eps
    q = q + eps
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    js = 0.5 * (np.sum(p * np.log(p / m)) + np.sum(q * np.log(q / m)))
    return float(np.clip(js, 0, None))


def kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-10) -> float:
    """KL(p || q). p, q same length probability vectors."""
    p = np.asarray(p, dtype=float).ravel()
    q = np.asarray(q, dtype=float).ravel()
    p = p + eps
    q = q + eps
    p = p / p.sum()
    q = q / q.sum()
    return float(np.sum(p * (np.log(p) - np.log(q))))


def top_k_overlap(
    p: np.ndarray,
    q: np.ndarray,
    k: int = 100,
) -> float:
    """Fraction of shared tokens in top-k by probability (Jaccard of top-k sets)."""
    p = np.asarray(p).ravel()
    q = np.asarray(q).ravel()
    top_p = set(np.argsort(-p)[:k])
    top_q = set(np.argsort(-q)[:k])
    if not top_p and not top_q:
        return 1.0
    inter = len(top_p & top_q)
    union = len(top_p | top_q)
    return inter / union if union else 0.0


def jaccard_top_k(p: np.ndarray, q: np.ndarray, k: int = 100) -> float:
    """Alias for top_k_overlap (Jaccard of top-k token sets)."""
    return top_k_overlap(p, q, k=k)


def spearman_rank_similarity(p: np.ndarray, q: np.ndarray) -> float:
    """Spearman correlation of token ranks (1 = same ranking)."""
    if spearmanr is None:
        raise RuntimeError("scipy.stats.spearmanr required for spearman_rank_similarity")
    p = np.asarray(p).ravel()
    q = np.asarray(q).ravel()
    r, _ = spearmanr(p, q)
    return float(np.nan_to_num(r, nan=0.0))


def delta_prob_mass_shared_topk(
    p: np.ndarray,
    q: np.ndarray,
    k: int = 100,
) -> tuple[float, float, float]:
    """
    Prob mass on shared top-k: for P and Q, top-k tokens; shared = intersection.
    Returns (mass_p_shared, mass_q_shared, abs_difference).
    """
    p = np.asarray(p).ravel()
    q = np.asarray(q).ravel()
    top_p = set(np.argsort(-p)[:k])
    top_q = set(np.argsort(-q)[:k])
    shared = top_p & top_q
    mass_p = float(p[list(shared)].sum()) if shared else 0.0
    mass_q = float(q[list(shared)].sum()) if shared else 0.0
    return mass_p, mass_q, abs(mass_p - mass_q)


def paired_output_metrics(
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    k: int = 100,
) -> dict:
    """
    Single-pair metrics: JS, KL, top_k_overlap (Jaccard), Spearman, delta mass shared top-k.
    probs_a, probs_b: (vocab_size,) probability vectors.
    """
    out = {
        "js": js_divergence(probs_a, probs_b),
        "kl": kl_divergence(probs_a, probs_b),
        "top_k_jaccard": top_k_overlap(probs_a, probs_b, k=k),
        "delta_mass_shared_topk": delta_prob_mass_shared_topk(probs_a, probs_b, k=k)[2],
    }
    if spearmanr is not None:
        out["spearman"] = spearman_rank_similarity(probs_a, probs_b)
    return out


def flip_rate_same_meaning(
    pairs_df,
    model,
    tokenizer,
    pred_fn,
    text_src_col: str = "sent_src",
    text_tgt_col: str = "sent_tgt",
    meaning_id_col: str = "sentID.BTEC",
    batch_size: int = 4,
    max_length: int = 256,
) -> float:
    """
    Label flip rate: Pr(pred(x_src) != pred(x_tgt) | same meaning).
    pred_fn(model, tokenizer, texts, ...) -> list of predicted labels (same length as texts).
    """
    import pandas as pd
    out = []
    for mid, grp in pairs_df.groupby(meaning_id_col):
        texts = grp[text_src_col].tolist() + grp[text_tgt_col].tolist()
        texts = list(dict.fromkeys(texts))  # unique order-preserving
        preds = pred_fn(model, tokenizer, texts, batch_size=batch_size, max_length=max_length)
        text_to_pred = dict(zip(texts, preds))
        for _, row in grp.iterrows():
            p_src = text_to_pred.get(row[text_src_col])
            p_tgt = text_to_pred.get(row[text_tgt_col])
            if p_src is not None and p_tgt is not None:
                out.append(1.0 if p_src != p_tgt else 0.0)
    return float(np.mean(out)) if out else 0.0


def confidence_gap(
    probs_msa: np.ndarray,
    probs_dial: np.ndarray,
    correct_token_id: int | None = None,
) -> float:
    """
    p(y*)_msa - p(y*)_dial for the same correct/ref token.
    If correct_token_id is None, use argmax of (probs_msa + probs_dial)/2 as y*.
    probs_msa, probs_dial: (vocab_size,) next-token distributions.
    """
    if correct_token_id is not None:
        y = correct_token_id
    else:
        avg = 0.5 * (np.asarray(probs_msa).ravel() + np.asarray(probs_dial).ravel())
        y = int(np.argmax(avg))
    p_msa = float(np.asarray(probs_msa).ravel()[y])
    p_dial = float(np.asarray(probs_dial).ravel()[y])
    return p_msa - p_dial


def layerwise_divergence(
    layer_logits_or_probs: list[np.ndarray],
    layer_logits_or_probs_other: list[np.ndarray],
    use_probs: bool = True,
    divergence: str = "js",
) -> np.ndarray:
    """
    For each layer, compute divergence between two (vocab_size,) distributions.
    layer_*: list of (vocab_size,) arrays (e.g. from logit lens / early exit).
    If use_probs is False, assume logits and softmax internally.
    divergence in ("js", "kl").
    Returns (n_layers,) array of divergences.
    """
    divs = []
    for la, lb in zip(layer_logits_or_probs, layer_logits_or_probs_other):
        pa = np.asarray(la).ravel()
        pb = np.asarray(lb).ravel()
        if not use_probs:
            pa = np.exp(pa - pa.max())
            pa = pa / pa.sum()
            pb = np.exp(pb - pb.max())
            pb = pb / pb.sum()
        if divergence == "js":
            divs.append(js_divergence(pa, pb))
        else:
            divs.append(kl_divergence(pa, pb))
    return np.array(divs)
