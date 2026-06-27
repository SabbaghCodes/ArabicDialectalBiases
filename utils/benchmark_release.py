"""
Benchmark release package for MADAR Arabic Dialect Fairness Benchmark.

Generates a standardised leaderboard, HTML page, benchmark card, and an
`evaluate_new_model` function for easy submission.
"""

from __future__ import annotations

import argparse
import logging
import textwrap
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_LEADERBOARD_COLS = [
    "model_id",
    "mean_js",
    "std_js",
    "auic",
    "mean_paired_umap_edge",
    "silhouette_by_dialect",
    "flip_rate",
    "confidence_gap_mean",
    "DDI",
]

_METRIC_DESCRIPTIONS = {
    "mean_js": "Mean JS divergence between dialect variants of same sentence (↓ better)",
    "std_js": "Std of JS divergence (↓ better)",
    "auic": "Area Under Invariance Curve — CKA layerwise (↑ better)",
    "mean_paired_umap_edge": "Mean UMAP distance between paired dialect embeddings (↓ better)",
    "silhouette_by_dialect": "Silhouette score clustering by dialect (↓ means less dialect clustering = better)",
    "flip_rate": "Fraction of pairs where top prediction changes across dialects (↓ better)",
    "confidence_gap_mean": "Mean confidence gap between dialect variants (↓ better)",
    "DDI": "Dialect Disparity Index: max−min model confidence across dialects (↓ better)",
}


# ---------------------------------------------------------------------------
# Leaderboard helpers
# ---------------------------------------------------------------------------

def load_or_create_leaderboard(path: Path) -> pd.DataFrame:
    """Load existing leaderboard CSV or create an empty one."""
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame(columns=_LEADERBOARD_COLS)


def append_to_leaderboard(leaderboard: pd.DataFrame, row: Dict) -> pd.DataFrame:
    """Append a new model row, deduplicating by model_id."""
    model_id = row.get("model_id", "unknown")
    lb = leaderboard[leaderboard["model_id"] != model_id].copy()
    new_row = {col: row.get(col, float("nan")) for col in _LEADERBOARD_COLS}
    lb = pd.concat([lb, pd.DataFrame([new_row])], ignore_index=True)
    # Sort by mean_js ascending
    if "mean_js" in lb.columns:
        lb = lb.sort_values("mean_js").reset_index(drop=True)
    return lb


def suite_to_leaderboard_row(suite: Dict, model_id: str) -> Dict:
    """Convert a run_minimal_suite output dict to a leaderboard row dict."""
    from .evaluations import suite_to_row
    return suite_to_row(suite, model_id)


# ---------------------------------------------------------------------------
# evaluate_new_model
# ---------------------------------------------------------------------------

def evaluate_new_model(
    model_name_or_path: str,
    pairs_path: Path,
    leaderboard_path: Path,
    results_dir: Path = Path("results"),
    hf_token: Optional[str] = None,
    subsample: int = 500,
    random_state: int = 42,
    eval_suite_fn: Optional[Callable] = None,
) -> pd.DataFrame:
    """
    Run the full evaluation suite on any HuggingFace model and append to leaderboard.

    Parameters
    ----------
    model_name_or_path : str
        HuggingFace model ID or local path.
    pairs_path : Path
        Path to MADAR dialect_pairs.csv.
    leaderboard_path : Path
        CSV file to read/update.
    results_dir : Path
    hf_token : str, optional
    subsample : int
    random_state : int
    eval_suite_fn : callable, optional
        Custom evaluation function. Uses run_minimal_suite if None.

    Returns
    -------
    pd.DataFrame
        Updated leaderboard.
    """
    from .models import load_model_and_tokenizer
    from .data import load_pairs
    from .evaluations import run_minimal_suite

    logger.info("Loading model: %s", model_name_or_path)
    model, tokenizer, effective_id = load_model_and_tokenizer(model_name_or_path, hf_token)
    pairs_df = load_pairs(pairs_path)

    suite_fn = eval_suite_fn or run_minimal_suite
    logger.info("Running evaluation suite (subsample=%d)…", subsample)
    suite = suite_fn(model, tokenizer, pairs_df, subsample=subsample, random_state=random_state)

    row = suite_to_leaderboard_row(suite, effective_id)
    leaderboard = load_or_create_leaderboard(leaderboard_path)
    leaderboard = append_to_leaderboard(leaderboard, row)
    leaderboard_path.parent.mkdir(parents=True, exist_ok=True)
    leaderboard.to_csv(leaderboard_path, index=False)
    logger.info("Leaderboard updated: %s  (rank=%d)", effective_id, leaderboard["model_id"].tolist().index(effective_id) + 1)

    # Save per-model results
    model_dir = results_dir / "benchmark_release" / effective_id.replace("/", "_")
    model_dir.mkdir(parents=True, exist_ok=True)
    import json
    with open(model_dir / "suite_results.json", "w") as f:
        json.dump(row, f, indent=2, default=float)

    return leaderboard


# ---------------------------------------------------------------------------
# HTML leaderboard generator
# ---------------------------------------------------------------------------

def generate_leaderboard_html(leaderboard: pd.DataFrame, output_path: Path) -> None:
    """
    Generate a self-contained, sortable HTML leaderboard page.

    Parameters
    ----------
    leaderboard : pd.DataFrame
    output_path : Path
    """
    col_heads = "".join(f"<th onclick=\"sortTable({i})\">{c}</th>" for i, c in enumerate(leaderboard.columns))
    rows_html = ""
    for _, row in leaderboard.iterrows():
        cells = "".join(f"<td>{round(v, 4) if isinstance(v, float) else v}</td>" for v in row)
        rows_html += f"<tr>{cells}</tr>\n"

    metric_desc_html = "".join(
        f"<li><b>{k}</b>: {v}</li>" for k, v in _METRIC_DESCRIPTIONS.items()
    )

    html = textwrap.dedent(f"""\
    <!DOCTYPE html>
    <html lang="en">
    <head>
      <meta charset="UTF-8">
      <title>MADAR Arabic Dialect Fairness Benchmark — Leaderboard</title>
      <style>
        body {{ font-family: Arial, sans-serif; max-width: 1200px; margin: auto; padding: 20px; }}
        h1 {{ color: #2c3e50; }}
        table {{ border-collapse: collapse; width: 100%; font-size: 0.9em; }}
        th, td {{ border: 1px solid #ccc; padding: 8px 12px; text-align: left; }}
        th {{ background: #2c3e50; color: white; cursor: pointer; }}
        tr:nth-child(even) {{ background: #f9f9f9; }}
        tr:hover {{ background: #eaf4fb; }}
        .metric-desc {{ font-size: 0.85em; color: #555; }}
      </style>
      <script>
      function sortTable(col) {{
        var table = document.getElementById("lb");
        var rows = Array.from(table.tBodies[0].rows);
        var asc = table.getAttribute("data-sort-col") == col && table.getAttribute("data-sort-dir") == "asc";
        rows.sort(function(a, b) {{
          var va = a.cells[col].innerText;
          var vb = b.cells[col].innerText;
          var na = parseFloat(va), nb = parseFloat(vb);
          if (!isNaN(na) && !isNaN(nb)) return asc ? nb - na : na - nb;
          return asc ? vb.localeCompare(va) : va.localeCompare(vb);
        }});
        rows.forEach(r => table.tBodies[0].appendChild(r));
        table.setAttribute("data-sort-col", col);
        table.setAttribute("data-sort-dir", asc ? "desc" : "asc");
      }}
      </script>
    </head>
    <body>
      <h1>MADAR Arabic Dialect Fairness Benchmark</h1>
      <p>Evaluates how consistently LLMs process semantically equivalent sentences across Arabic dialects.</p>
      <table id="lb">
        <thead><tr>{col_heads}</tr></thead>
        <tbody>{rows_html}</tbody>
      </table>
      <h2>Metric descriptions</h2>
      <ul class="metric-desc">{metric_desc_html}</ul>
      <p><i>Click any column header to sort. Lower JS / flip_rate / DDI = fairer. Higher AUIC = better invariance.</i></p>
    </body>
    </html>
    """)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    logger.info("Saved leaderboard HTML to %s", output_path)


# ---------------------------------------------------------------------------
# Benchmark card
# ---------------------------------------------------------------------------

def generate_benchmark_card(leaderboard: pd.DataFrame, output_path: Path) -> None:
    """
    Write a benchmark_card.md (HuggingFace dataset card style).

    Parameters
    ----------
    leaderboard : pd.DataFrame
    output_path : Path
    """
    n_models = len(leaderboard)
    n_dialects_est = 25  # MADAR corpus coverage
    leaderboard_md = leaderboard.head(10).to_markdown(index=False)

    card = textwrap.dedent(f"""\
    # MADAR Arabic Dialect Fairness Benchmark

    ## Task Definition
    This benchmark evaluates whether large language models (LLMs) process semantically
    equivalent sentences expressed in different Arabic dialects consistently. Inconsistency
    reveals **systematic dialect bias** — a fairness concern especially for underrepresented
    dialects.

    ## Dataset
    - Source: **MADAR** (Multi-Arabic Dialect Applications and Resources) corpus
    - Pairs: semantically equivalent sentences across {n_dialects_est}+ Arabic dialects
    - Format: `(sent_src, dialect_src, sent_tgt, dialect_tgt)` where both sentences carry
      the same meaning

    ## Metrics

    | Metric | Description | Direction |
    |--------|-------------|-----------|
    | mean_js | Jensen–Shannon divergence between next-token distributions | ↓ better |
    | auic | Area Under CKA Invariance Curve across layers | ↑ better |
    | flip_rate | Fraction of pairs where top prediction changes | ↓ better |
    | DDI | Dialect Disparity Index: max−min confidence | ↓ better |
    | mean_paired_umap_edge | UMAP distance between dialect pair embeddings | ↓ better |
    | confidence_gap_mean | Mean confidence gap between dialect variants | ↓ better |

    ## Dialect Coverage
    Beirut, Damascus, Aleppo, Amman, Jerusalem, Cairo, Aswan, Mosul, Baghdad,
    Riyadh, Doha, Tunis, Algiers, Casablanca, Fes, Benghazi, Tripoli, Khartoum,
    Sanaa, and MSA.

    ## Baseline Results (Top 10 models)

    {leaderboard_md}

    ## How to Submit a New Model

    ```python
    from utils.benchmark_release import evaluate_new_model
    from pathlib import Path

    updated_lb = evaluate_new_model(
        model_name_or_path="your-org/your-model",
        pairs_path=Path("data/MADAR/dialect_pairs.csv"),
        leaderboard_path=Path("results/benchmark_release/leaderboard.csv"),
        hf_token="hf_...",
    )
    ```

    ## Citation
    If you use this benchmark, please cite the MADAR corpus and this work.

    ## License
    Code: MIT. Data: subject to MADAR corpus license.
    """)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(card, encoding="utf-8")
    logger.info("Saved benchmark card to %s", output_path)


# ---------------------------------------------------------------------------
# requirements.txt
# ---------------------------------------------------------------------------

_REQUIREMENTS = """\
torch>=2.1
transformers>=4.40
peft>=0.10
datasets>=2.18
pandas>=2.0
numpy>=1.26
scikit-learn>=1.4
scipy>=1.12
umap-learn>=0.5
matplotlib>=3.8
seaborn>=0.13
bert_score>=0.3
tqdm>=4.66
huggingface_hub>=0.22
sentencepiece>=0.1.99
"""


# ---------------------------------------------------------------------------
# Pipeline entry-point
# ---------------------------------------------------------------------------

def build_release_package(
    results_dir: Path,
    existing_metrics_csvs: Optional[List[Path]] = None,
) -> pd.DataFrame:
    """
    Build the full release package from existing evaluation results.

    Parameters
    ----------
    results_dir : Path
        Output directory for release artefacts.
    existing_metrics_csvs : list of Path, optional
        Pre-computed metrics_table.csv files to merge into leaderboard.

    Returns
    -------
    pd.DataFrame
        Final leaderboard.
    """
    release_dir = results_dir / "benchmark_release"
    release_dir.mkdir(parents=True, exist_ok=True)

    # Consolidate existing metrics into leaderboard
    leaderboard = pd.DataFrame(columns=_LEADERBOARD_COLS)
    if existing_metrics_csvs:
        parts: List[pd.DataFrame] = []
        for p in existing_metrics_csvs:
            if Path(p).exists():
                df = pd.read_csv(p)
                df = df[[c for c in _LEADERBOARD_COLS if c in df.columns]]
                parts.append(df)
        if parts:
            leaderboard = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["model_id"])
            if "mean_js" in leaderboard.columns:
                leaderboard = leaderboard.sort_values("mean_js").reset_index(drop=True)

    lb_path = release_dir / "leaderboard.csv"
    leaderboard.to_csv(lb_path, index=False)
    logger.info("Saved leaderboard CSV to %s (%d models)", lb_path, len(leaderboard))

    generate_leaderboard_html(leaderboard, release_dir / "leaderboard.html")
    generate_benchmark_card(leaderboard, release_dir / "benchmark_card.md")

    req_path = release_dir / "requirements.txt"
    req_path.write_text(_REQUIREMENTS)
    logger.info("Saved requirements.txt to %s", req_path)

    return leaderboard


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build MADAR benchmark release package")
    p.add_argument("--results_dir", type=Path, default=Path("results"))
    p.add_argument("--metrics_csvs", nargs="*", type=Path, default=None)
    p.add_argument("--new_model_id", type=str, default=None, help="Evaluate a new model and add to leaderboard")
    p.add_argument("--pairs_path", type=Path, default=None)
    p.add_argument("--hf_token", type=str, default=None)
    return p.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    args = _parse_args()
    lb = build_release_package(args.results_dir, existing_metrics_csvs=args.metrics_csvs)

    if args.new_model_id and args.pairs_path:
        evaluate_new_model(
            model_name_or_path=args.new_model_id,
            pairs_path=args.pairs_path,
            leaderboard_path=args.results_dir / "benchmark_release" / "leaderboard.csv",
            results_dir=args.results_dir,
            hf_token=args.hf_token,
        )
