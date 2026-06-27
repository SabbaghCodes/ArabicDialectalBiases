"""
Sociolinguistic framing: correlate dialect prestige scores with model bias.

Prestige is defined from speaker population, official status, digital resource
availability, and NLP dataset coverage.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prestige knowledge base
# ---------------------------------------------------------------------------

# Curated prestige scores (0–1, higher = more prestigious/resourced).
# Sources: Ethnologue speaker counts, official status, Common Crawl estimates,
# and NLP dataset survey (as of 2025).
_DEFAULT_PRESTIGE: Dict[str, Dict] = {
    "MSA": {
        "speaker_population": 0.95,
        "official_status": 1.0,
        "digital_resources": 0.90,
        "nlp_dataset_coverage": 0.95,
    },
    "Cairo": {
        "speaker_population": 0.90,
        "official_status": 0.0,
        "digital_resources": 0.75,
        "nlp_dataset_coverage": 0.80,
    },
    "Aswan": {
        "speaker_population": 0.45,
        "official_status": 0.0,
        "digital_resources": 0.30,
        "nlp_dataset_coverage": 0.25,
    },
    "Beirut": {
        "speaker_population": 0.35,
        "official_status": 0.0,
        "digital_resources": 0.55,
        "nlp_dataset_coverage": 0.50,
    },
    "Damascus": {
        "speaker_population": 0.50,
        "official_status": 0.0,
        "digital_resources": 0.50,
        "nlp_dataset_coverage": 0.45,
    },
    "Aleppo": {
        "speaker_population": 0.40,
        "official_status": 0.0,
        "digital_resources": 0.35,
        "nlp_dataset_coverage": 0.30,
    },
    "Amman": {
        "speaker_population": 0.35,
        "official_status": 0.0,
        "digital_resources": 0.40,
        "nlp_dataset_coverage": 0.35,
    },
    "Jerusalem": {
        "speaker_population": 0.20,
        "official_status": 0.0,
        "digital_resources": 0.30,
        "nlp_dataset_coverage": 0.25,
    },
    "Mosul": {
        "speaker_population": 0.30,
        "official_status": 0.0,
        "digital_resources": 0.20,
        "nlp_dataset_coverage": 0.15,
    },
    "Baghdad": {
        "speaker_population": 0.55,
        "official_status": 0.0,
        "digital_resources": 0.35,
        "nlp_dataset_coverage": 0.30,
    },
    "Riyadh": {
        "speaker_population": 0.60,
        "official_status": 0.0,
        "digital_resources": 0.50,
        "nlp_dataset_coverage": 0.40,
    },
    "Doha": {
        "speaker_population": 0.15,
        "official_status": 0.0,
        "digital_resources": 0.30,
        "nlp_dataset_coverage": 0.20,
    },
    "Tunis": {
        "speaker_population": 0.25,
        "official_status": 0.0,
        "digital_resources": 0.30,
        "nlp_dataset_coverage": 0.25,
    },
    "Algiers": {
        "speaker_population": 0.45,
        "official_status": 0.0,
        "digital_resources": 0.30,
        "nlp_dataset_coverage": 0.20,
    },
    "Casablanca": {
        "speaker_population": 0.40,
        "official_status": 0.0,
        "digital_resources": 0.30,
        "nlp_dataset_coverage": 0.20,
    },
    "Fes": {
        "speaker_population": 0.20,
        "official_status": 0.0,
        "digital_resources": 0.20,
        "nlp_dataset_coverage": 0.15,
    },
    "Benghazi": {
        "speaker_population": 0.15,
        "official_status": 0.0,
        "digital_resources": 0.15,
        "nlp_dataset_coverage": 0.10,
    },
    "Tripoli": {
        "speaker_population": 0.20,
        "official_status": 0.0,
        "digital_resources": 0.15,
        "nlp_dataset_coverage": 0.10,
    },
    "Khartoum": {
        "speaker_population": 0.35,
        "official_status": 0.0,
        "digital_resources": 0.20,
        "nlp_dataset_coverage": 0.10,
    },
    "Sanaa": {
        "speaker_population": 0.30,
        "official_status": 0.0,
        "digital_resources": 0.15,
        "nlp_dataset_coverage": 0.10,
    },
}

_WEIGHTS = {
    "speaker_population": 0.30,
    "official_status": 0.25,
    "digital_resources": 0.25,
    "nlp_dataset_coverage": 0.20,
}


def _import_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _import_scipy():
    from scipy import stats
    return stats


# ---------------------------------------------------------------------------
# Core class
# ---------------------------------------------------------------------------

class SociolinguisticAnalyzer:
    """
    Analyse the relationship between sociolinguistic prestige and model bias.

    Parameters
    ----------
    results_dir : Path
        Root directory for all outputs.
    weights : dict, optional
        Component weights for the composite prestige score.
    """

    def __init__(
        self,
        results_dir: Path,
        weights: Optional[Dict[str, float]] = None,
    ) -> None:
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.weights = weights or _WEIGHTS

    # ------------------------------------------------------------------
    # Prestige scores
    # ------------------------------------------------------------------

    def load_prestige_scores(self, source: str = "default") -> Dict[str, float]:
        """
        Load and compute composite prestige scores per dialect.

        Parameters
        ----------
        source : str
            'default' uses the built-in knowledge base, or path to a JSON
            file with the same structure as _DEFAULT_PRESTIGE.

        Returns
        -------
        dict
            Maps dialect -> composite prestige score in [0, 1].
            Saved to results_dir/prestige_scores.json.
        """
        if source == "default":
            raw = _DEFAULT_PRESTIGE
        else:
            p = Path(source)
            if not p.exists():
                raise FileNotFoundError(f"Prestige file not found: {p}")
            with open(p) as f:
                raw = json.load(f)

        scores: Dict[str, float] = {}
        for dialect, components in raw.items():
            score = sum(
                self.weights.get(k, 0.25) * float(v)
                for k, v in components.items()
            )
            scores[dialect] = float(score)

        # Normalise to [0, 1]
        max_s = max(scores.values()) or 1.0
        scores = {d: v / max_s for d, v in scores.items()}

        path = self.results_dir / "prestige_scores.json"
        with open(path, "w") as f:
            json.dump(scores, f, indent=2)
        logger.info("Computed prestige scores for %d dialects; saved to %s", len(scores), path)
        return scores

    # ------------------------------------------------------------------
    # Correlation
    # ------------------------------------------------------------------

    def correlate_prestige_with_bias(
        self,
        prestige: Dict[str, float],
        bias_df: pd.DataFrame,
        dialect_col: str = "dialect",
        bias_cols: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Spearman correlation between prestige score and bias metrics.

        Parameters
        ----------
        prestige : dict
            Dialect -> prestige score.
        bias_df : pd.DataFrame
            Must have dialect column + numeric bias metric columns.
        dialect_col : str
        bias_cols : list of str, optional

        Returns
        -------
        pd.DataFrame
            Columns: bias_metric, spearman_r, spearman_p, pearson_r, pearson_p, n.
            Saved to results_dir/prestige_bias_correlations.csv.
        """
        stats = _import_scipy()
        if dialect_col not in bias_df.columns:
            logger.warning(
                "bias_df has no column %r (e.g. metrics_table.csv is model-level). "
                "Skipping prestige–bias correlation; pass per-dialect bias or "
                "run_sociolinguistic_analysis(..., pairs_path=..., model_ids=...).",
                dialect_col,
            )
            empty = pd.DataFrame(
                columns=["bias_metric", "spearman_r", "spearman_p", "pearson_r", "pearson_p", "n", "interpretation"]
            )
            empty.to_csv(self.results_dir / "prestige_bias_correlations.csv", index=False)
            return empty

        df = bias_df.copy()
        df["prestige"] = df[dialect_col].map(prestige)
        df = df.dropna(subset=["prestige"])

        if bias_cols is None:
            bias_cols = [
                c for c in bias_df.columns
                if c != dialect_col and pd.api.types.is_numeric_dtype(bias_df[c])
            ]

        rows: List[Dict] = []
        for col in bias_cols:
            sub = df[["prestige", col]].dropna()
            if len(sub) < 3:
                continue
            xp = sub["prestige"].to_numpy(dtype=float)
            yp = sub[col].to_numpy(dtype=float)
            if np.nanstd(xp) < 1e-12 or np.nanstd(yp) < 1e-12:
                logger.warning(
                    "Skipping prestige correlation for %r: near-constant prestige or bias (n=%d).",
                    col,
                    len(sub),
                )
                continue
            sr, sp = stats.spearmanr(xp, yp)
            pr, pp = stats.pearsonr(xp, yp)
            rows.append({
                "bias_metric": col,
                "spearman_r": float(sr),
                "spearman_p": float(sp),
                "pearson_r": float(pr),
                "pearson_p": float(pp),
                "n": len(sub),
                "interpretation": "higher prestige → lower bias" if float(sr) < 0 else "higher prestige → higher bias",
            })

        corr_df = pd.DataFrame(rows)
        corr_df.to_csv(self.results_dir / "prestige_bias_correlations.csv", index=False)
        logger.info("Saved prestige-bias correlations.")
        return corr_df

    # ------------------------------------------------------------------
    # Scatter plot
    # ------------------------------------------------------------------

    def plot_prestige_scatter(
        self,
        combined_df: pd.DataFrame,
        prestige_col: str = "prestige",
        bias_col: str = "mean_js",
        label_col: str = "dialect",
    ) -> None:
        """
        Scatter plot: prestige vs. bias metric per dialect.

        Parameters
        ----------
        combined_df : pd.DataFrame
            Must have prestige, bias, and label columns.
        prestige_col, bias_col, label_col : str
        """
        plt = _import_plt()
        sub = combined_df[[prestige_col, bias_col, label_col]].dropna()
        if sub.empty:
            logger.warning("No data for prestige scatter plot.")
            return

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(sub[prestige_col], sub[bias_col], alpha=0.75)
        for _, row in sub.iterrows():
            ax.annotate(row[label_col], (row[prestige_col], row[bias_col]), fontsize=7)

        # Regression line
        try:
            stats = _import_scipy()
            slope, intercept, *_ = stats.linregress(sub[prestige_col], sub[bias_col])
            xs = np.linspace(sub[prestige_col].min(), sub[prestige_col].max(), 100)
            ax.plot(xs, intercept + slope * xs, "--", color="red", linewidth=1.5, label="OLS fit")
            ax.legend()
        except Exception:
            pass

        ax.set_xlabel("Composite prestige score")
        ax.set_ylabel(bias_col)
        ax.set_title(f"Prestige vs. {bias_col}")
        plt.tight_layout()
        for fmt in ("png", "pdf"):
            fig.savefig(self.results_dir / f"prestige_vs_{bias_col}.{fmt}", dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved prestige scatter plot.")

    def plot_all_bias_metrics(
        self,
        combined_df: pd.DataFrame,
        prestige_col: str = "prestige",
        bias_cols: Optional[List[str]] = None,
        label_col: str = "dialect",
    ) -> None:
        """Multi-panel scatter matrix over all bias metrics."""
        if bias_cols is None:
            bias_cols = [c for c in combined_df.columns if c not in (prestige_col, label_col) and pd.api.types.is_numeric_dtype(combined_df[c])]
        for col in bias_cols:
            self.plot_prestige_scatter(combined_df, prestige_col=prestige_col, bias_col=col, label_col=label_col)

    # ------------------------------------------------------------------
    # Full report
    # ------------------------------------------------------------------

    def save_report(
        self,
        prestige: Dict[str, float],
        corr_df: pd.DataFrame,
        extra: Optional[Dict] = None,
    ) -> None:
        """
        Persist a structured JSON sociolinguistic report.

        Parameters
        ----------
        prestige : dict
        corr_df : pd.DataFrame
        extra : dict, optional
        """
        report: Dict = {
            "prestige_scores": prestige,
            "weight_scheme": self.weights,
            "correlations": corr_df.to_dict(orient="records"),
        }
        if extra:
            report.update(extra)
        path = self.results_dir / "sociolinguistic_report.json"
        with open(path, "w") as f:
            json.dump(report, f, indent=2, default=float)
        logger.info("Saved sociolinguistic report to %s", path)


# ---------------------------------------------------------------------------
# Pipeline entry-point
# ---------------------------------------------------------------------------

def run_sociolinguistic_analysis(
    bias_df: pd.DataFrame,
    results_dir: Path,
    prestige_source: str = "default",
    dialect_col: str = "dialect",
    bias_cols: Optional[List[str]] = None,
    pairs_path: Optional[Path] = None,
    sim_csv: Optional[Path] = None,
    model_ids: Optional[List[str]] = None,
) -> Dict:
    """
    Full sociolinguistic analysis pipeline.

    Parameters
    ----------
    bias_df : pd.DataFrame
        Per-dialect bias metrics, or model-level ``metrics_table.csv``. If there is
        no ``dialect`` column, pass ``pairs_path`` and ``model_ids`` (or ``sim_csv``)
        to build per-dialect embedding proxy (``mean_js`` = mean 1 - cosine_sim).
    results_dir : Path
    prestige_source : str
        'default' or path to JSON.
    dialect_col : str
    bias_cols : list of str, optional
    pairs_path : Path, optional
        Parent directory is searched for ``dialect_pairs*_sim.csv`` when
        ``sim_csv`` is unset and ``_find_existing_sim_csv(model_ids)`` finds nothing.
    sim_csv : Path, optional
        Explicit ``dialect_pairs_*_sim.csv``.
    model_ids : list of str, optional
        Used with ``tokenization_fertility._find_existing_sim_csv`` when ``sim_csv``
        is not set.

    Returns
    -------
    dict
        Keys: prestige, corr_df, bias_source.
    """
    analyzer = SociolinguisticAnalyzer(results_dir / "sociolinguistic_analysis")
    prestige = analyzer.load_prestige_scores(prestige_source)

    bias_for = bias_df
    bias_source = "bias_csv"
    if dialect_col not in bias_df.columns:
        from .tokenization_fertility import dialect_divergence_proxy_from_sim_csv, _find_existing_sim_csv

        sim_path = Path(sim_csv) if sim_csv else None
        if sim_path is None or not sim_path.exists():
            sim_path = _find_existing_sim_csv(model_ids or []) if model_ids else None
        if (sim_path is None or not sim_path.exists()) and pairs_path:
            parent = Path(pairs_path).parent
            matches = sorted(parent.glob("dialect_pairs*_sim.csv"))
            if matches:
                sim_path = matches[0]
                logger.info("Resolved sim csv from pairs_path parent: %s", sim_path)
        if sim_path is not None and sim_path.exists():
            bias_for = dialect_divergence_proxy_from_sim_csv(sim_path)
            bias_source = f"sim_proxy:{sim_path}"
            logger.info(
                "bias_df has no %r; using per-dialect embedding proxy from %s",
                dialect_col,
                sim_path,
            )
        else:
            logger.warning(
                "bias_df has no %r and no sim file found; correlation and plots skipped.",
                dialect_col,
            )
            bias_for = pd.DataFrame(columns=[dialect_col])

    corr_df = analyzer.correlate_prestige_with_bias(
        prestige, bias_for, dialect_col=dialect_col, bias_cols=bias_cols
    )

    if dialect_col in bias_for.columns and not bias_for.empty:
        combined = bias_for.copy()
        combined["prestige"] = combined[dialect_col].map(prestige)
        if combined["prestige"].notna().any():
            analyzer.plot_all_bias_metrics(combined, label_col=dialect_col, bias_cols=bias_cols)
        else:
            logger.warning("No dialects overlap prestige table; skipping prestige scatter plots.")
    else:
        combined = pd.DataFrame()

    analyzer.save_report(prestige, corr_df, extra={"bias_source": bias_source})
    return {"prestige": prestige, "corr_df": corr_df, "bias_source": bias_source}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sociolinguistic prestige analysis")
    p.add_argument("--bias_csv", required=True, type=Path)
    p.add_argument("--results_dir", type=Path, default=Path("results"))
    p.add_argument("--prestige_source", type=str, default="default")
    p.add_argument("--dialect_col", type=str, default="dialect")
    return p.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    args = _parse_args()
    bias_df = pd.read_csv(args.bias_csv)
    run_sociolinguistic_analysis(
        bias_df=bias_df,
        results_dir=args.results_dir,
        prestige_source=args.prestige_source,
        dialect_col=args.dialect_col,
    )
