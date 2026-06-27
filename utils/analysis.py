"""Build dialect similarity matrix and compute dialect-level metrics."""

import numpy as np
import pandas as pd


def build_similarity_matrix(sim_df: pd.DataFrame, all_dialects: list[str]) -> np.ndarray:
    """Build dialect x dialect mean similarity matrix from pairs CSV."""
    n = len(all_dialects)
    idx = {d: i for i, d in enumerate(all_dialects)}
    S = np.eye(n, dtype=float)
    for (d_src, d_tgt), group in sim_df.groupby(["dialect_src", "dialect_tgt"]):
        if d_src not in idx or d_tgt not in idx:
            continue
        i, j = idx[d_src], idx[d_tgt]
        m = group["cosine_sim"].mean()
        S[i, j] = m
        S[j, i] = m
    return S


def compute_dialect_metrics(
    S: np.ndarray,
    all_dialects: list[str],
    msa_label: str = "MSA",
) -> pd.DataFrame:
    """
    From similarity matrix S (dialect x dialect), compute per-dialect:
    - centrality: mean similarity to all other dialects
    - dispersion: std of similarity to other dialects
    - sim_to_MSA: mean similarity to MSA (if MSA in all_dialects)
    """
    n = len(all_dialects)
    off = ~np.eye(n, dtype=bool)
    S_off = np.where(off, S, np.nan)
    centrality = np.nanmean(S_off, axis=1)
    dispersion = np.nanstd(S_off, axis=1)

    metrics_df = pd.DataFrame({
        "dialect": all_dialects,
        "centrality": centrality,
        "dispersion": dispersion,
    })

    if msa_label in all_dialects:
        msa_idx = all_dialects.index(msa_label)
        msa_sim = S[msa_idx].copy()
        msa_sim[msa_idx] = np.nan
        metrics_df["sim_to_MSA"] = msa_sim

    return metrics_df
