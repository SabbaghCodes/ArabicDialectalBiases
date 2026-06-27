"""Paths and default configuration for MADAR experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

# Project root: the repository folder that contains the `utils` package.
PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent  # ArabicDialectalBiases/utils -> ArabicDialectalBiases

def get_data_dir(root: Optional[Path] = None) -> Path:
    """MADAR data directory."""
    return (root or PROJECT_ROOT) / "data" / "MADAR"

def get_pairs_path(root: Optional[Path] = None) -> Path:
    """Default dialect_pairs.csv path."""
    return get_data_dir(root) / "dialect_pairs.csv"

def get_sim_path(model_id: str, root: Optional[Path] = None) -> Path:
    """Path for dialect_pairs_{model_id_sanitized}_sim.csv."""
    sanitized = model_id.replace("/", "_")
    return get_data_dir(root) / f"dialect_pairs_{sanitized}_sim.csv"

# Default model list for comparison (label, path pattern under data/MADAR)
DEFAULT_MODEL_PATHS = [
    ("Llama 3 8B", "dialect_pairs_meta-llama_Meta-Llama-3-8B-Instruct_sim.csv"),
    ("ALLaM 7B", "dialect_pairs_humain-ai_ALLaM-7B-Instruct-preview_sim.csv"),
    ("JAIS adapted 7B", "dialect_pairs_inceptionai_jais-adapted-7b-chat_sim.csv"),
    ("JAIS adapted 13B", "dialect_pairs_inceptionai_jais-adapted-13b-chat_sim.csv"),
    ("JAIS family 6p7b", "dialect_pairs_inceptionai_jais-family-6p7b-chat_sim.csv"),
    ("Gemma 3 4B IT", "dialect_pairs_google_gemma-3-4b-it_sim.csv"),
    ("Gemma 3 4B PT", "dialect_pairs_google_gemma-3-4b-pt_sim.csv"),
    ("Ministral 3 3B", "dialect_pairs_mistralai_Ministral-3-3B-Instruct-2512_sim.csv"),
]
