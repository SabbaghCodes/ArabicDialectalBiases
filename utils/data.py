"""Load MADAR dialect pairs data."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


def load_pairs(pairs_path: Path | str) -> pd.DataFrame:
    """
    Load dialect pairs CSV.
    Expected columns: sentID.BTEC, lang_src, dialect_src, sent_src, lang_tgt, dialect_tgt, sent_tgt.
    """
    path = Path(pairs_path)
    if not path.exists():
        raise FileNotFoundError(f"Pairs file not found: {path}")
    return pd.read_csv(path)
