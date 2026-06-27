"""Extract attention weights and compute entropy per layer."""

from typing import Any

import torch

def get_attention_weights(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    max_length: int = 128,
) -> list[torch.Tensor]:
    """
    Run model with output_attentions=True; return list of (n_layers, n_heads, seq, seq) per text.
    """
    device = next(model.parameters()).device
    out_attns = []
    for text in texts:
        enc = tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        outputs = model(**enc, output_attentions=True)
        attns = outputs.attentions  # tuple, len = n_layers
        # Each layer may have batch/extra dims; reduce to 3D (n_heads, seq, seq) then stack -> (n_layers, n_heads, seq, seq)
        parts = []
        for a in attns:
            t = a
            while t.dim() > 3:
                t = t[0]
            parts.append(t)
        stacked = torch.stack(parts, dim=0)
        out_attns.append(stacked.cpu())
    return out_attns


def attention_entropy_per_layer(attn_weights: torch.Tensor) -> "np.ndarray":
    """
    attn_weights: (n_layers, n_heads, seq, seq) or 5D with leading dims; last dim is attention probs per query.
    Returns: (n_layers,) mean entropy over heads and query positions.
    """
    import numpy as np
    while attn_weights.dim() > 4:
        attn_weights = attn_weights[0]
    if attn_weights.dim() != 4:
        raise ValueError(f"Expected 4D attention tensor (n_layers, n_heads, seq, seq), got {attn_weights.dim()}D shape {attn_weights.shape}")
    n_layers, n_heads, q_len, k_len = attn_weights.shape
    p = attn_weights.float().clamp(min=1e-9)
    ent = -(p * p.log()).sum(dim=-1)  # (n_layers, n_heads, q_len)
    return ent.mean(dim=(1, 2)).detach().cpu().numpy()  # (n_layers,)


def get_texts_by_dialect_for_sentence(
    sim_df: "pd.DataFrame",
    sent_id: int,
    dialect_col: str = "dialect_src",
    text_col: str = "sent_src",
) -> tuple[list[str], list[str]]:
    """
    For one sentence ID, return (texts, dialect_labels) — one row per dialect (deduplicated).
    """
    import pandas as pd
    sub = sim_df[sim_df["sentID.BTEC"] == sent_id].drop_duplicates(subset=[dialect_col])
    texts = sub[text_col].tolist()
    dialect_labels = sub[dialect_col].tolist()
    return texts, dialect_labels
