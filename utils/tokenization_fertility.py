"""
Tokenization fertility analysis across Arabic dialects and LLMs.

Computes fertility (tokens/word), compression ratio, and UNK rate per
(model, dialect) pair, then tests the causal link to JS divergence.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helper: safe matplotlib / scipy imports (not available at test time)
# ---------------------------------------------------------------------------
def _import_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _import_scipy():
    from scipy import stats
    return stats


def dialect_divergence_proxy_from_sim_csv(sim_csv: Path) -> pd.DataFrame:
    """
    Per-dialect divergence proxy from MADAR ``*_sim.csv``: mean(1 - cosine_sim)
    over all pairs where the dialect appears as ``dialect_src`` or ``dialect_tgt``.

    This aligns with ``metrics_table.csv`` which is **model-level** (no dialect
    column); true per-dialect JS requires a separate eval export.

    Parameters
    ----------
    sim_csv : Path
        e.g. ``data/MADAR/dialect_pairs_<model>_sim.csv`` from
        ``compute_embeddings_and_similarities``.

    Returns
    -------
    pd.DataFrame
        Columns ``dialect``, ``mean_js`` (values are the proxy, not JS).
    """
    df = pd.read_csv(sim_csv)
    for col in ("cosine_sim", "dialect_src", "dialect_tgt"):
        if col not in df.columns:
            raise ValueError(f"sim csv {sim_csv} missing column {col!r}")
    div = (1.0 - pd.to_numeric(df["cosine_sim"], errors="coerce")).clip(lower=0.0, upper=2.0)
    df = df.assign(_div=div)
    ds = df["dialect_src"].astype(str)
    dt = df["dialect_tgt"].astype(str)
    dialects = pd.unique(pd.concat([ds, dt], ignore_index=True))
    rows: List[Dict[str, Any]] = []
    for d in dialects:
        if d in ("nan", "NaN", ""):
            continue
        m = (ds == d) | (dt == d)
        if not m.any():
            continue
        rows.append({"dialect": d, "mean_js": float(df.loc[m, "_div"].mean())})
    return pd.DataFrame(rows)


def _find_existing_sim_csv(model_ids: List[str]) -> Optional[Path]:
    """First HuggingFace-style model_id in ``model_ids`` with a sim file on disk."""
    from . import config

    for mid in model_ids:
        if not mid or not isinstance(mid, str):
            continue
        p = Path(mid)
        if p.exists() and p.is_dir():
            continue
        if "/" not in mid:
            continue
        sim_path = config.get_sim_path(mid)
        if sim_path.exists():
            logger.info("Found sim file for fertility–divergence join: %s", sim_path)
            return sim_path
    return None


# ---------------------------------------------------------------------------
# Core class
# ---------------------------------------------------------------------------

class FertilityAnalyzer:
    """
    Tokenization fertility analyser for multi-dialect Arabic corpora.

    Parameters
    ----------
    results_dir : Path
        Root directory where all outputs are saved.
    random_state : int
        Seed used for any stochastic sampling.
    """

    def __init__(self, results_dir: Path, random_state: int = 42) -> None:
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.random_state = random_state

    # ------------------------------------------------------------------
    # Per-tokenizer fertility computation
    # ------------------------------------------------------------------

    def compute_fertility(self, sentences: List[str], tokenizer: Any) -> pd.DataFrame:
        """
        Compute token-level fertility statistics for a list of sentences.

        Parameters
        ----------
        sentences : list of str
            Raw Arabic sentences.
        tokenizer : transformers.PreTrainedTokenizer
            A HuggingFace tokenizer instance.

        Returns
        -------
        pd.DataFrame
            Columns: sentence, n_words, n_tokens, fertility,
                     compression_ratio, unk_rate.
        """
        records: List[Dict] = []
        unk_id = getattr(tokenizer, "unk_token_id", None)

        for sent in sentences:
            words = sent.split()
            n_words = max(len(words), 1)
            byte_len = len(sent.encode("utf-8"))

            # List input: required for Ministral-3 wrapper; HF tokenizers accept batch of 1.
            enc = tokenizer(
                [sent],
                return_tensors="pt",
                truncation=True,
                max_length=512,
            )
            ids = enc["input_ids"][0].tolist()
            n_tokens = max(len(ids), 1)

            n_unk = sum(1 for t in ids if t == unk_id) if unk_id is not None else 0

            records.append(
                {
                    "sentence": sent,
                    "n_words": n_words,
                    "n_tokens": n_tokens,
                    "fertility": n_tokens / n_words,
                    "compression_ratio": byte_len / n_tokens,
                    "unk_rate": n_unk / n_tokens,
                }
            )

        return pd.DataFrame(records)

    # ------------------------------------------------------------------
    # Aggregation
    # ------------------------------------------------------------------

    def aggregate(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate per-sentence fertility stats by (model_id, dialect).

        Parameters
        ----------
        df : pd.DataFrame
            Must have columns: model_id, dialect, fertility,
            compression_ratio, unk_rate.

        Returns
        -------
        pd.DataFrame
            Columns: model_id, dialect, + mean/std/min/max for each metric.
        """
        metrics = ["fertility", "compression_ratio", "unk_rate"]
        agg_fns = ["mean", "std", "min", "max"]
        grouped = (
            df.groupby(["model_id", "dialect"])[metrics]
            .agg(agg_fns)
        )
        grouped.columns = ["_".join(c) for c in grouped.columns]
        return grouped.reset_index()

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def plot_heatmap(self, agg_df: pd.DataFrame, metric: str = "fertility_mean") -> None:
        """
        Save a fertility heatmap (models × dialects).

        Parameters
        ----------
        agg_df : pd.DataFrame
            Output of :meth:`aggregate`.
        metric : str
            Column name to visualise.
        """
        plt = _import_plt()
        pivot = agg_df.pivot(index="model_id", columns="dialect", values=metric)
        fig, ax = plt.subplots(figsize=(max(10, len(pivot.columns) * 0.7), max(5, len(pivot) * 0.6)))
        im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index, fontsize=8)
        plt.colorbar(im, ax=ax, label=metric)
        ax.set_title(f"Tokenisation fertility heatmap — {metric}")
        plt.tight_layout()
        for fmt in ("png", "pdf"):
            fig.savefig(self.results_dir / f"fertility_heatmap.{fmt}", dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved fertility heatmap to %s", self.results_dir)

    def plot_boxplot_per_dialect(self, df: pd.DataFrame) -> None:
        """
        Box plot of fertility distribution per dialect, pooled over models.

        Parameters
        ----------
        df : pd.DataFrame
            Per-sentence df with columns: dialect, fertility.
        """
        plt = _import_plt()
        dialects = sorted(df["dialect"].unique())
        data = [df.loc[df["dialect"] == d, "fertility"].dropna().values for d in dialects]
        fig, ax = plt.subplots(figsize=(max(10, len(dialects) * 0.6), 5))
        ax.boxplot(data, labels=dialects, vert=True)
        ax.set_xticklabels(dialects, rotation=60, ha="right", fontsize=7)
        ax.set_ylabel("Fertility (tokens / word)")
        ax.set_title("Fertility distribution per dialect")
        plt.tight_layout()
        for fmt in ("png", "pdf"):
            fig.savefig(self.results_dir / f"fertility_boxplot.{fmt}", dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved fertility boxplot to %s", self.results_dir)

    def plot_scatter_vs_divergence(
        self,
        fertility_df: pd.DataFrame,
        divergence_df: pd.DataFrame,
        fertility_col: str = "fertility_mean",
        divergence_col: str = "mean_js",
    ) -> None:
        """
        Scatter: mean dialect fertility vs. mean JS divergence.

        Parameters
        ----------
        fertility_df : pd.DataFrame
            Aggregated fertility table with a 'dialect' column.
        divergence_df : pd.DataFrame
            Table with 'dialect' and a divergence column.
        fertility_col : str
            Column name for fertility axis.
        divergence_col : str
            Column name for divergence axis.
        """
        plt = _import_plt()
        merged = fertility_df.merge(divergence_df, on="dialect", how="inner")
        if merged.empty:
            logger.warning("No overlapping dialects for scatter plot; skipping.")
            return
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(merged[fertility_col], merged[divergence_col], alpha=0.7)
        for _, row in merged.iterrows():
            ax.annotate(row["dialect"], (row[fertility_col], row[divergence_col]), fontsize=6)
        ax.set_xlabel(fertility_col)
        ax.set_ylabel(divergence_col)
        ax.set_title("Fertility vs. JS divergence per dialect")
        plt.tight_layout()
        for fmt in ("png", "pdf"):
            fig.savefig(self.results_dir / f"fertility_vs_divergence.{fmt}", dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved scatter plot to %s", self.results_dir)

    # ------------------------------------------------------------------
    # Statistical tests
    # ------------------------------------------------------------------

    def compute_correlation_with_divergence(
        self,
        fertility_df: pd.DataFrame,
        divergence_df: pd.DataFrame,
        fertility_col: str = "fertility_mean",
        divergence_col: str = "mean_js",
    ) -> Dict:
        """
        Pearson and Spearman correlation between mean dialect fertility and mean JS.

        Parameters
        ----------
        fertility_df : pd.DataFrame
            Aggregated per-dialect fertility (must contain 'dialect' column).
        divergence_df : pd.DataFrame
            Per-dialect divergence table (must contain 'dialect' column).
        fertility_col : str
            Column in fertility_df to correlate.
        divergence_col : str
            Column in divergence_df to correlate.

        Returns
        -------
        dict
            Keys: pearson_r, pearson_p, spearman_r, spearman_p,
                  n_dialects, ci_pearson_95.
        """
        stats = _import_scipy()
        merged = fertility_df.merge(divergence_df, on="dialect", how="inner").dropna(
            subset=[fertility_col, divergence_col]
        )
        n = len(merged)
        if n < 3:
            logger.warning("Too few overlapping dialects (%d) for correlation.", n)
            return {}

        x = merged[fertility_col].values
        y = merged[divergence_col].values

        pr, pp = stats.pearsonr(x, y)
        sr, sp = stats.spearmanr(x, y)

        # 95 % CI for Pearson via Fisher z
        z = np.arctanh(pr)
        se = 1 / np.sqrt(n - 3)
        ci_lo = float(np.tanh(z - 1.96 * se))
        ci_hi = float(np.tanh(z + 1.96 * se))

        result = {
            "pearson_r": float(pr),
            "pearson_p": float(pp),
            "spearman_r": float(sr),
            "spearman_p": float(sp),
            "n_dialects": n,
            "ci_pearson_95": [ci_lo, ci_hi],
        }
        stats_path = self.results_dir / "stats_summary.json"
        existing: Dict = {}
        if stats_path.exists():
            with open(stats_path) as f:
                existing = json.load(f)
        existing["fertility_vs_js_correlation"] = result
        with open(stats_path, "w") as f:
            json.dump(existing, f, indent=2)
        logger.info("Saved correlation stats to %s", stats_path)
        return result


# ---------------------------------------------------------------------------
# Public pipeline entry-point
# ---------------------------------------------------------------------------

def run_fertility_analysis(
    pairs_path: Path,
    model_ids: List[str],
    results_dir: Path,
    divergence_csv: Optional[Path] = None,
    sim_csv: Optional[Path] = None,
    subsample: int = 2000,
    hf_token: Optional[str] = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Full fertility analysis pipeline.

    Parameters
    ----------
    pairs_path : Path
        Path to MADAR dialect_pairs.csv.
    model_ids : list of str
        HuggingFace model IDs whose tokenizers to evaluate.
    results_dir : Path
        Output directory.
    divergence_csv : Path, optional
        Table with ``dialect`` + ``mean_js`` for scatter / correlation. If it
        only has model-level rows (e.g. ``metrics_table.csv``), a sim file is
        used instead when available.
    sim_csv : Path, optional
        Explicit ``dialect_pairs_*_sim.csv``. If None, the first ``model_ids``
        entry with an existing sim file under ``data/MADAR/`` is used.
    subsample : int
        Max sentences per dialect to sample.
    hf_token : str, optional
        HuggingFace token.
    random_state : int
        RNG seed.

    Returns
    -------
    pd.DataFrame
        Aggregated fertility table saved to CSV.
    """
    from .models import load_tokenizer_only

    analyzer = FertilityAnalyzer(results_dir / "tokenization_fertility", random_state=random_state)
    pairs_df = pd.read_csv(pairs_path)

    all_rows: List[pd.DataFrame] = []
    for model_id in model_ids:
        logger.info("Loading tokenizer: %s", model_id)
        try:
            tok = load_tokenizer_only(model_id, hf_token)
        except Exception as exc:
            logger.error("Failed to load tokenizer %s: %s", model_id, exc)
            continue

        for side in ("src", "tgt"):
            dialect_col = f"dialect_{side}"
            sent_col = f"sent_{side}"
            for dialect, grp in pairs_df.groupby(dialect_col):
                sents = (
                    grp[sent_col]
                    .dropna()
                    .sample(n=min(subsample, len(grp)), random_state=random_state)
                    .tolist()
                )
                fdf = analyzer.compute_fertility(sents, tok)
                fdf["model_id"] = model_id
                fdf["dialect"] = str(dialect)
                all_rows.append(fdf)

    if not all_rows:
        logger.error("No fertility data collected; check model_ids and pairs_path.")
        return pd.DataFrame()

    full_df = pd.concat(all_rows, ignore_index=True)
    agg_df = analyzer.aggregate(full_df)

    csv_path = analyzer.results_dir / "fertility_by_model_dialect.csv"
    agg_df.to_csv(csv_path, index=False)
    logger.info("Saved %s", csv_path)

    analyzer.plot_heatmap(agg_df)
    analyzer.plot_boxplot_per_dialect(full_df)

    dial_div: Optional[pd.DataFrame] = None
    divergence_source = ""

    if sim_csv is not None and Path(sim_csv).exists():
        dial_div = dialect_divergence_proxy_from_sim_csv(Path(sim_csv))
        divergence_source = f"sim_csv:{sim_csv}"
    elif divergence_csv is not None and Path(divergence_csv).exists():
        div_df = pd.read_csv(divergence_csv)
        if "dialect" in div_df.columns and "mean_js" in div_df.columns:
            dial_div = div_df[["dialect", "mean_js"]].copy()
            divergence_source = f"dialect_csv:{divergence_csv}"
        else:
            sim_path = _find_existing_sim_csv(model_ids)
            if sim_path is not None:
                dial_div = dialect_divergence_proxy_from_sim_csv(sim_path)
                divergence_source = f"sim_proxy:{sim_path}"
                logger.info(
                    "divergence_csv has no per-dialect column; using embedding "
                    "divergence proxy mean(1 - cosine_sim) from %s",
                    sim_path,
                )
            else:
                logger.warning(
                    "divergence_csv lacks 'dialect' column and no "
                    "data/MADAR/dialect_pairs_*_sim.csv found for model_ids; "
                    "scatter/correlation skipped. Generate a sim file (see "
                    "utils.similarity.compute_embeddings_and_similarities) or "
                    "pass sim_csv=."
                )

    if dial_div is not None:
        mean_fert = agg_df.groupby("dialect")["fertility_mean"].mean().reset_index()
        analyzer.plot_scatter_vs_divergence(mean_fert, dial_div)
        corr = analyzer.compute_correlation_with_divergence(mean_fert, dial_div)
        if corr and divergence_source:
            stats_path = analyzer.results_dir / "stats_summary.json"
            if stats_path.exists():
                with open(stats_path) as f:
                    existing = json.load(f)
                if "fertility_vs_js_correlation" in existing:
                    existing["fertility_vs_js_correlation"]["divergence_source"] = divergence_source
                    existing["fertility_vs_js_correlation"]["note"] = (
                        "mean_js is JS divergence only when dialect column is present; "
                        "otherwise it is mean(1 - cosine_sim) from sim pairs."
                    )
                with open(stats_path, "w") as f:
                    json.dump(existing, f, indent=2)

    return agg_df


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Tokenisation fertility analysis for MADAR dialects")
    p.add_argument("--pairs_path", required=True, type=Path, help="Path to dialect_pairs.csv")
    p.add_argument("--model_ids", nargs="+", required=True, help="HuggingFace model IDs")
    p.add_argument("--results_dir", type=Path, default=Path("results"), help="Output root directory")
    p.add_argument("--divergence_csv", type=Path, default=None, help="Optional CSV with dialect + mean_js")
    p.add_argument("--sim_csv", type=Path, default=None, help="Optional dialect_pairs_*_sim.csv (per-dialect 1-cos proxy)")
    p.add_argument("--subsample", type=int, default=2000, help="Sentences per dialect to sample")
    p.add_argument("--hf_token", type=str, default=None, help="HuggingFace token")
    p.add_argument("--random_state", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = _parse_args()
    run_fertility_analysis(
        pairs_path=args.pairs_path,
        model_ids=args.model_ids,
        results_dir=args.results_dir,
        divergence_csv=args.divergence_csv,
        sim_csv=args.sim_csv,
        subsample=args.subsample,
        hf_token=args.hf_token,
        random_state=args.random_state,
    )
