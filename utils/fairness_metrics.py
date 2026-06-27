# Fairness-style disparity metrics over semantic-equivalence sets

import numpy as np
import pandas as pd


def dialect_disparity_index(values_per_dialect):
    """DDI = max_d E[f(x_d)] - min_d E[f(x_d)]."""
    if not values_per_dialect:
        return 0.0
    vals = list(values_per_dialect.values())
    return float(np.max(vals) - np.min(vals))


def flip_rate_from_paired_metrics(pairs_df, pred_src, pred_tgt, text_src_col="sent_src", text_tgt_col="sent_tgt"):
    """Flip rate: fraction of rows where pred_src != pred_tgt. pred_* align with pairs_df."""
    if len(pred_src) != len(pairs_df) or len(pred_tgt) != len(pairs_df):
        raise ValueError("pred_src and pred_tgt must have same length as pairs_df.")
    flips = [1.0 if a != b else 0.0 for a, b in zip(pred_src, pred_tgt)]
    return float(np.mean(flips))


def confidence_gap_from_paired_metrics(probs_src, probs_tgt, correct_token_ids=None):
    """Per-pair confidence gap: p(y*)_src - p(y*)_tgt. (n_pairs, vocab_size)."""
    n = probs_src.shape[0]
    if probs_tgt.shape[0] != n:
        raise ValueError("probs_src and probs_tgt must have same length.")
    if correct_token_ids is None:
        avg = 0.5 * (probs_src + probs_tgt)
        correct_token_ids = np.argmax(avg, axis=1)
    gaps = [float(probs_src[i, int(correct_token_ids[i])] - probs_tgt[i, int(correct_token_ids[i])]) for i in range(n)]
    return np.array(gaps)


def bias_directionality(pairs_df, scores_src, scores_tgt, msa_col="dialect_src", msa_value="MSA"):
    """Mean gap MSA - dialect and fraction of pairs favoring MSA."""
    n = len(pairs_df)
    if len(scores_src) != n or len(scores_tgt) != n:
        raise ValueError("scores must match pairs_df length.")
    gaps = []
    for i in range(n):
        row = pairs_df.iloc[i]
        src_is_msa = row[msa_col] == msa_value
        gaps.append(float(scores_src[i] - scores_tgt[i]) if src_is_msa else float(scores_tgt[i] - scores_src[i]))
    gaps = np.array(gaps)
    return {"mean_gap_msa_minus_dialect": float(np.mean(gaps)), "fraction_favoring_msa": float(np.mean(gaps > 0))}
