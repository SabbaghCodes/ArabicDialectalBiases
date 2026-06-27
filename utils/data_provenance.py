"""
Training data provenance analysis.

Estimates pre-training dialect composition from a proxy corpus and
correlates estimated frequencies with observed bias metrics.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _import_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _import_scipy():
    from scipy import stats
    return stats


def sample_texts_from_madar_pairs(
    pairs_path: Path,
    n_samples: int = 5000,
    random_state: int = 42,
) -> List[str]:
    """
    Sample unique Arabic sentences from MADAR ``dialect_pairs.csv`` (src + tgt).

    Used when ``datasets`` / C4 is unavailable so dialect ID still has input text.
    """
    df = pd.read_csv(pairs_path, usecols=lambda c: c in ("sent_src", "sent_tgt"))
    texts = pd.unique(
        pd.concat([df["sent_src"].dropna(), df["sent_tgt"].dropna()], ignore_index=True).astype(str)
    )
    texts = [t for t in texts if t.strip()]
    if len(texts) == 0:
        return []
    rng = np.random.default_rng(random_state)
    k = min(n_samples, len(texts))
    idx = rng.choice(len(texts), size=k, replace=False)
    return [texts[i] for i in idx]


def dialect_frequencies_from_madar_pairs(pairs_path: Path) -> Dict[str, float]:
    """
    Relative frequency of each dialect name in MADAR (src + tgt positions).

    Use this when bias metrics are per MADAR dialect (e.g. from a sim file)
    so labels align with GlotLID/CAMeL codes from a generic Arabic corpus.
    """
    df = pd.read_csv(pairs_path)
    for col in ("dialect_src", "dialect_tgt"):
        if col not in df.columns:
            raise ValueError(f"MADAR pairs CSV missing column {col!r}: {pairs_path}")
    counts = pd.concat([df["dialect_src"], df["dialect_tgt"]], ignore_index=True).astype(str).value_counts()
    total = max(float(counts.sum()), 1.0)
    return {str(d): float(c / total) for d, c in counts.items()}


# ---------------------------------------------------------------------------
# Dialect identification helpers
# ---------------------------------------------------------------------------

def _identify_with_glotlid(texts: List[str]) -> List[str]:
    """Classify texts using GlotLID if available."""
    try:
        from glotlid import identify
        return [identify(t)[0] for t in texts]
    except ImportError:
        logger.warning("glotlid not installed; falling back to CAMeL Tools.")
        return _identify_with_camel(texts)


def _identify_with_camel(texts: List[str]) -> List[str]:
    """Classify texts using CAMeL Tools dialect identifier if available."""
    try:
        from camel_tools.dialectid import DialectIdentifier
        did = DialectIdentifier.pretrained()
        return [did.predict([t])[0].top for t in texts]
    except Exception as exc:
        logger.warning("CAMeL Tools dialect ID failed (%s); returning 'unknown'.", exc)
        return ["unknown"] * len(texts)


# ---------------------------------------------------------------------------
# Core class
# ---------------------------------------------------------------------------

class ProvenanceAnalyzer:
    """
    Estimate pre-training dialect composition and correlate with bias metrics.

    Parameters
    ----------
    results_dir : Path
        Root directory where all outputs are saved.
    identifier : str
        Dialect identifier backend: 'glotlid' or 'camel'.
    """

    def __init__(self, results_dir: Path, identifier: str = "glotlid") -> None:
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.identifier = identifier

    # ------------------------------------------------------------------
    # Dialect identification
    # ------------------------------------------------------------------

    def identify_dialects(self, corpus_sample: List[str]) -> pd.DataFrame:
        """
        Run dialect identification on a corpus sample.

        Parameters
        ----------
        corpus_sample : list of str
            Raw Arabic text sentences.

        Returns
        -------
        pd.DataFrame
            Columns: text, predicted_dialect.
            Saved to results_dir/dialect_identification.csv.
        """
        logger.info("Identifying dialects in %d sentences with %s…", len(corpus_sample), self.identifier)
        if not corpus_sample:
            logger.warning("Corpus sample is empty; skipping dialect identification.")
            df = pd.DataFrame(columns=["text", "predicted_dialect"])
            path = self.results_dir / "dialect_identification.csv"
            df.to_csv(path, index=False)
            return df

        if self.identifier == "glotlid":
            labels = _identify_with_glotlid(corpus_sample)
        else:
            labels = _identify_with_camel(corpus_sample)

        df = pd.DataFrame({"text": corpus_sample, "predicted_dialect": labels})
        path = self.results_dir / "dialect_identification.csv"
        df.to_csv(path, index=False)
        logger.info("Saved dialect identification results to %s", path)
        return df

    # ------------------------------------------------------------------
    # Frequency estimation
    # ------------------------------------------------------------------

    def estimate_frequencies(self, dialect_df: pd.DataFrame) -> Dict[str, float]:
        """
        Estimate relative dialect frequency in the corpus.

        Parameters
        ----------
        dialect_df : pd.DataFrame
            Output of :meth:`identify_dialects` (must have 'predicted_dialect' column).

        Returns
        -------
        dict
            Maps dialect label -> relative frequency in [0, 1].
            Saved to results_dir/dialect_frequencies.json.
        """
        if dialect_df.empty or "predicted_dialect" not in dialect_df.columns:
            logger.warning("Empty dialect identification table; saving empty corpus frequencies.")
            freq: Dict[str, float] = {}
            path = self.results_dir / "dialect_frequencies.json"
            with open(path, "w") as f:
                json.dump(freq, f, indent=2)
            return freq

        counts = dialect_df["predicted_dialect"].value_counts()
        total = max(float(counts.sum()), 1.0)
        freq = {str(d): float(c / total) for d, c in counts.items()}
        path = self.results_dir / "dialect_frequencies.json"
        with open(path, "w") as f:
            json.dump(freq, f, indent=2)
        logger.info("Saved dialect frequencies (%d dialects) to %s", len(freq), path)
        return freq

    # ------------------------------------------------------------------
    # Correlation with bias
    # ------------------------------------------------------------------

    def correlate_with_bias(
        self,
        freq_dict: Dict[str, float],
        bias_df: pd.DataFrame,
        dialect_col: str = "dialect",
        bias_cols: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Spearman correlation between estimated dialect frequency and bias metrics.

        Parameters
        ----------
        freq_dict : dict
            Dialect -> frequency (from :meth:`estimate_frequencies`).
        bias_df : pd.DataFrame
            Must have a 'dialect' column and numeric bias metric columns.
        dialect_col : str
        bias_cols : list of str, optional
            Bias columns to correlate with frequency. Defaults to all numeric cols.

        Returns
        -------
        pd.DataFrame
            Columns: bias_metric, spearman_r, spearman_p, pearson_r, pearson_p, n.
            Saved to results_dir/provenance_correlations.csv.
        """
        stats = _import_scipy()
        if dialect_col not in bias_df.columns:
            logger.warning(
                "bias_df has no column %r (e.g. metrics_table.csv is model-level). "
                "Skipping provenance correlation; pass a per-dialect CSV or use "
                "run_provenance_analysis(..., pairs_path=...) for sim+MADAR alignment.",
                dialect_col,
            )
            empty = pd.DataFrame(
                columns=["bias_metric", "spearman_r", "spearman_p", "pearson_r", "pearson_p", "n"]
            )
            csv_path = self.results_dir / "provenance_correlations.csv"
            empty.to_csv(csv_path, index=False)
            json_path = self.results_dir / "provenance_correlation.json"
            with open(json_path, "w") as f:
                json.dump([], f, indent=2)
            return empty

        freq_series = pd.Series(freq_dict, name="frequency")
        merged = bias_df.copy()
        merged["frequency"] = merged[dialect_col].map(freq_dict).astype(float)
        merged = merged.dropna(subset=["frequency"])

        if bias_cols is None:
            bias_cols = [c for c in bias_df.columns if c != dialect_col and pd.api.types.is_numeric_dtype(bias_df[c])]

        rows: List[Dict] = []
        for col in bias_cols:
            sub = merged[["frequency", col]].dropna()
            if len(sub) < 3:
                continue
            xf = sub["frequency"].to_numpy(dtype=float)
            yf = sub[col].to_numpy(dtype=float)
            if np.nanstd(xf) < 1e-12 or np.nanstd(yf) < 1e-12:
                logger.warning(
                    "Skipping correlation for %r: constant or near-constant "
                    "frequency or bias (n=%d). Install `datasets` + dialect ID "
                    "deps for richer corpus frequencies, or ignore if proxy is flat.",
                    col,
                    len(sub),
                )
                continue
            sr, sp = stats.spearmanr(xf, yf)
            pr, pp = stats.pearsonr(xf, yf)
            rows.append(
                {
                    "bias_metric": col,
                    "spearman_r": float(sr),
                    "spearman_p": float(sp),
                    "pearson_r": float(pr),
                    "pearson_p": float(pp),
                    "n": len(sub),
                }
            )

        corr_df = pd.DataFrame(rows)
        csv_path = self.results_dir / "provenance_correlations.csv"
        corr_df.to_csv(csv_path, index=False)

        # also write JSON
        json_path = self.results_dir / "provenance_correlation.json"
        with open(json_path, "w") as f:
            json.dump(rows, f, indent=2)
        logger.info("Saved provenance correlations to %s", json_path)
        return corr_df

    # ------------------------------------------------------------------
    # Scatter plot matrix
    # ------------------------------------------------------------------

    def plot_scatter_matrix(self, combined_df: pd.DataFrame, freq_col: str = "frequency") -> None:
        """
        Scatter plot matrix: dialect frequency vs. each bias metric.

        Parameters
        ----------
        combined_df : pd.DataFrame
            Must have columns: dialect, frequency, + bias metric columns.
        freq_col : str
        """
        plt = _import_plt()
        bias_cols = [c for c in combined_df.columns if c not in ("dialect", freq_col) and pd.api.types.is_numeric_dtype(combined_df[c])]
        n = len(bias_cols)
        if n == 0:
            logger.warning("No bias columns to plot.")
            return

        fig, axes = plt.subplots(1, n, figsize=(4 * n, 4), squeeze=False)
        for i, col in enumerate(bias_cols):
            ax = axes[0, i]
            sub = combined_df[[freq_col, col, "dialect"]].dropna()
            ax.scatter(sub[freq_col], sub[col], alpha=0.7)
            for _, row in sub.iterrows():
                ax.annotate(row["dialect"], (row[freq_col], row[col]), fontsize=6)
            ax.set_xlabel("Estimated frequency")
            ax.set_ylabel(col)
            ax.set_title(f"Freq vs {col}")

        plt.tight_layout()
        for fmt in ("png", "pdf"):
            fig.savefig(self.results_dir / f"provenance_scatter_matrix.{fmt}", dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved provenance scatter matrix.")


# ---------------------------------------------------------------------------
# Pipeline entry-point
# ---------------------------------------------------------------------------

def run_provenance_analysis(
    corpus_sample: List[str],
    bias_df: pd.DataFrame,
    results_dir: Path,
    identifier: str = "glotlid",
    dialect_col: str = "dialect",
    bias_cols: Optional[List[str]] = None,
    pairs_path: Optional[Path] = None,
    sim_csv: Optional[Path] = None,
    model_ids: Optional[List[str]] = None,
    madar_corpus_samples: int = 5000,
    random_state: int = 42,
) -> Dict:
    """
    Full provenance analysis pipeline.

    Parameters
    ----------
    corpus_sample : list of str
        Proxy pre-training corpus sentences.
    bias_df : pd.DataFrame
        Per-dialect bias metrics, or a model-level ``metrics_table.csv`` (no dialect
        column). In the latter case, pass ``pairs_path`` and optionally ``sim_csv``
        / ``model_ids`` to derive per-dialect ``mean_js`` proxy from a sim file and
        MADAR dialect frequencies for alignment.
    results_dir : Path
    identifier : str
        'glotlid' or 'camel'.
    dialect_col : str
    bias_cols : list of str, optional
    pairs_path : Path, optional
        ``dialect_pairs.csv`` — used with sim-based bias to compute MADAR dialect
        frequency counts (same labels as sim rows).
    sim_csv : Path, optional
        Explicit ``dialect_pairs_*_sim.csv`` for per-dialect ``mean_js`` proxy
        (mean 1 - cosine_sim).
    model_ids : list of str, optional
        HuggingFace ids to locate a sim file via ``tokenization_fertility._find_existing_sim_csv``.
    madar_corpus_samples : int
        When the proxy corpus is empty, sample this many sentences from ``pairs_path``.

    Returns
    -------
    dict
        Keys: dialect_df, freq_dict, corr_df, frequency_source, bias_source.
    """
    analyzer = ProvenanceAnalyzer(results_dir / "data_provenance", identifier=identifier)

    if not corpus_sample and pairs_path is not None and Path(pairs_path).exists():
        corpus_sample = sample_texts_from_madar_pairs(
            Path(pairs_path),
            n_samples=madar_corpus_samples,
            random_state=random_state,
        )
        logger.info(
            "Proxy corpus was empty; sampled %d sentences from MADAR pairs for dialect ID.",
            len(corpus_sample),
        )

    dialect_df = analyzer.identify_dialects(corpus_sample)
    freq_dict_corpus = analyzer.estimate_frequencies(dialect_df)

    bias_for_corr = bias_df
    freq_for_corr = freq_dict_corpus
    frequency_source = "corpus_identifier"
    bias_source = "bias_csv"

    if dialect_col not in bias_df.columns:
        from .tokenization_fertility import dialect_divergence_proxy_from_sim_csv, _find_existing_sim_csv

        sim_path = Path(sim_csv) if sim_csv else None
        if sim_path is None or not sim_path.exists():
            sim_path = _find_existing_sim_csv(model_ids or []) if model_ids else None

        if sim_path is not None and sim_path.exists() and pairs_path is not None and Path(pairs_path).exists():
            bias_for_corr = dialect_divergence_proxy_from_sim_csv(sim_path)
            freq_for_corr = dialect_frequencies_from_madar_pairs(Path(pairs_path))
            frequency_source = "madar_pairs"
            bias_source = f"sim_proxy:{sim_path}"
            logger.info(
                "bias_df has no %r; correlating MADAR dialect frequencies from %s "
                "with per-dialect embedding proxy from %s",
                dialect_col,
                pairs_path,
                sim_path,
            )
        else:
            logger.warning(
                "bias_df has no %r and sim+MADAR fallback unavailable "
                "(need pairs_path + sim_csv or model_ids with existing sim file). "
                "Saving corpus frequencies only; correlation skipped.",
                dialect_col,
            )
            bias_for_corr = pd.DataFrame(columns=[dialect_col])

    corr_df = analyzer.correlate_with_bias(
        freq_for_corr, bias_for_corr, dialect_col=dialect_col, bias_cols=bias_cols
    )

    if dialect_col in bias_for_corr.columns and not bias_for_corr.empty:
        bias_copy = bias_for_corr.copy()
        bias_copy["frequency"] = bias_copy[dialect_col].map(freq_for_corr)
        if bias_copy["frequency"].notna().any():
            analyzer.plot_scatter_matrix(bias_copy, freq_col="frequency")
        else:
            logger.warning("No overlapping dialect labels for provenance scatter matrix; skipping plot.")

    return {
        "dialect_df": dialect_df,
        "freq_dict": freq_dict_corpus,
        "freq_dict_for_correlation": freq_for_corr,
        "corr_df": corr_df,
        "frequency_source": frequency_source,
        "bias_source": bias_source,
    }


# ---------------------------------------------------------------------------
# Corpus loader helper
# ---------------------------------------------------------------------------

def load_proxy_corpus(
    source: str = "c4",
    language: str = "ar",
    n_samples: int = 10000,
    random_state: int = 42,
    pairs_path_fallback: Optional[Path] = None,
) -> List[str]:
    """
    Load a proxy corpus for pre-training frequency estimation.

    Parameters
    ----------
    source : str
        'c4' for allenai/c4, or a local path to a .txt file.
    language : str
    n_samples : int
    random_state : int
    pairs_path_fallback : Path, optional
        If C4 fails or ``datasets`` is missing, sample this many unique sentences
        from MADAR ``dialect_pairs.csv`` (``sent_src`` / ``sent_tgt``).

    Returns
    -------
    list of str
    """
    rng = np.random.default_rng(random_state)

    if source == "c4":
        texts: List[str] = []
        try:
            from datasets import load_dataset

            ds = load_dataset("allenai/c4", language, split="train", streaming=True, trust_remote_code=True)
            for ex in ds:
                texts.append(ex["text"])
                if len(texts) >= n_samples:
                    break
        except Exception as exc:
            logger.error("Failed to load C4 corpus: %s", exc)
        if not texts and pairs_path_fallback and Path(pairs_path_fallback).exists():
            texts = sample_texts_from_madar_pairs(
                Path(pairs_path_fallback),
                n_samples=min(n_samples, 10_000),
                random_state=random_state,
            )
            logger.info(
                "Using %d sentences from MADAR pairs as proxy corpus (install "
                "`pip install datasets` for allenai/c4).",
                len(texts),
            )
        return texts
    else:
        p = Path(source)
        if p.exists():
            lines = p.read_text(encoding="utf-8").splitlines()
            idx = rng.choice(len(lines), size=min(n_samples, len(lines)), replace=False)
            return [lines[i] for i in idx]
        logger.error("Corpus source not found: %s", source)
        return []


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Training data provenance analysis")
    p.add_argument("--corpus_source", type=str, default="c4", help="'c4' or path to .txt file")
    p.add_argument("--bias_csv", type=Path, required=True, help="Per-dialect bias metrics CSV")
    p.add_argument("--results_dir", type=Path, default=Path("results"))
    p.add_argument("--identifier", choices=["glotlid", "camel"], default="glotlid")
    p.add_argument("--n_samples", type=int, default=10000)
    p.add_argument("--random_state", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    args = _parse_args()
    corpus = load_proxy_corpus(args.corpus_source, n_samples=args.n_samples, random_state=args.random_state)
    bias_df = pd.read_csv(args.bias_csv)
    run_provenance_analysis(
        corpus_sample=corpus,
        bias_df=bias_df,
        results_dir=args.results_dir,
        identifier=args.identifier,
    )
