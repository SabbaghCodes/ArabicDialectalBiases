"""Build unique sentence records and compute pairwise cosine similarities for dialect pairs."""

from pathlib import Path

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from .embeddings import encode_sentences


def build_unique_records(pairs: pd.DataFrame):
    """
    Build unique (sentID, dialect, lang, text) records from pairs DataFrame.
    Returns (unique_records, key_to_idx, texts) where:
      - unique_records: list of (sentID, dialect, lang, text)
      - key_to_idx: dict (sentID, dialect) -> index
      - texts: list of text strings in same order as unique_records
    """
    records = []
    for col_prefix in ("src", "tgt"):
        for _, row in pairs.iterrows():
            records.append(
                (
                    row["sentID.BTEC"],
                    row[f"dialect_{col_prefix}"],
                    row[f"lang_{col_prefix}"],
                    row[f"sent_{col_prefix}"],
                )
            )
    unique_records = list({(sid, d, lang, txt) for sid, d, lang, txt in records})
    key_to_idx = {(sid, d): i for i, (sid, d, lang, txt) in enumerate(unique_records)}
    texts = [txt for (_, _, _, txt) in unique_records]
    return unique_records, key_to_idx, texts


def compute_embeddings_and_similarities(
    pairs: pd.DataFrame,
    model,
    tokenizer,
    model_id: str,
    pairs_path=None,
    batch_size: int = 4,
    max_length: int = 256,
) -> pd.DataFrame:
    """
    Encode unique sentences, attach cosine_sim to each pair row, and save to CSV.
    pairs_path: if given, save to same dir as dialect_pairs_{model_id_sanitized}_sim.csv.
    Returns pairs with cosine_sim column added.
    """
    unique_records, key_to_idx, texts = build_unique_records(pairs)
    embs = encode_sentences(model, tokenizer, texts, batch_size=batch_size, max_length=max_length)
    # Convert to float32 for .numpy() (NumPy does not support BFloat16 / Float16)
    embs = embs.float()

    sims = []
    for _, row in pairs.iterrows():
        i = key_to_idx[(row["sentID.BTEC"], row["dialect_src"])]
        j = key_to_idx[(row["sentID.BTEC"], row["dialect_tgt"])]
        v1 = embs[i : i + 1].numpy()
        v2 = embs[j : j + 1].numpy()
        sim = float(cosine_similarity(v1, v2)[0, 0])
        sims.append(sim)
    out = pairs.copy()
    out["cosine_sim"] = sims

    if pairs_path is not None:
        data_dir = Path(pairs_path).parent
        sanitized = model_id.replace("/", "_")
        sim_path = data_dir / f"dialect_pairs_{sanitized}_sim.csv"
        out.to_csv(sim_path, index=False)
    return out
