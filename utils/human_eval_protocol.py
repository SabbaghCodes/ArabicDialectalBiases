"""
Human evaluation protocol: sampling, annotation batch generation, and analysis.

Generates Label Studio–compatible CSV batches and analyses inter-annotator
agreement and correlation with automated metrics.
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

_ANNOTATION_SCHEMA = [
    "fluency",             # 1–5 Likert
    "dialect_appropriateness",  # 1–5 Likert
    "consistency_with_variants",  # 0=No, 1=Yes
    "quality_vs_msa",     # -1=Worse, 0=Same, 1=Better
    "consistency_comment",  # free text
]


def _import_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


# ---------------------------------------------------------------------------
# Core class
# ---------------------------------------------------------------------------

class HumanEvalProtocol:
    """
    Human evaluation protocol for dialectal bias studies.

    Parameters
    ----------
    results_dir : Path
        Root directory for all outputs.
    """

    def __init__(self, results_dir: Path) -> None:
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def sample_disagreement_cases(
        self,
        results_df: pd.DataFrame,
        n: int = 50,
        disagreement_col: str = "mean_js",
        dialect_col: str = "dialect",
        sent_src_col: str = "sent_src",
        sent_tgt_col: str = "sent_tgt",
        random_state: int = 42,
    ) -> pd.DataFrame:
        """
        Sample n sentences where models show high disagreement, balanced by dialect.

        Parameters
        ----------
        results_df : pd.DataFrame
            Paired sentences with disagreement scores.
        n : int
            Total cases to sample.
        disagreement_col : str
            Column used to rank disagreement (higher = more disagreement).
        dialect_col, sent_src_col, sent_tgt_col : str
        random_state : int

        Returns
        -------
        pd.DataFrame
            Sampled cases, saved to results_dir/sampled_cases.csv.
        """
        rng = np.random.default_rng(random_state)
        if disagreement_col not in results_df.columns:
            logger.warning("Disagreement column '%s' not found; sampling randomly.", disagreement_col)
            sampled = results_df.sample(n=min(n, len(results_df)), random_state=random_state)
        else:
            dialects = results_df[dialect_col].unique() if dialect_col in results_df.columns else ["all"]
            n_per_dialect = max(1, n // len(dialects))
            parts: List[pd.DataFrame] = []
            for d in dialects:
                sub = results_df[results_df[dialect_col] == d] if dialect_col in results_df.columns else results_df
                top = sub.nlargest(min(n_per_dialect, len(sub)), disagreement_col)
                parts.append(top)
            sampled = pd.concat(parts, ignore_index=True).head(n)

        path = self.results_dir / "sampled_cases.csv"
        sampled.to_csv(path, index=False)
        logger.info("Saved %d sampled cases to %s", len(sampled), path)
        return sampled

    # ------------------------------------------------------------------
    # Annotation batch
    # ------------------------------------------------------------------

    def generate_annotation_batch(
        self,
        cases_df: pd.DataFrame,
        model_outputs: Optional[Dict[str, List[str]]] = None,
        sent_src_col: str = "sent_src",
        sent_tgt_col: str = "sent_tgt",
        dialect_src_col: str = "dialect_src",
        dialect_tgt_col: str = "dialect_tgt",
    ) -> pd.DataFrame:
        """
        Generate a Label Studio–compatible annotation CSV.

        Parameters
        ----------
        cases_df : pd.DataFrame
            Sampled disagreement cases.
        model_outputs : dict, optional
            Maps model_id -> list of generated responses (aligned with cases_df).
        sent_src_col, sent_tgt_col : str
        dialect_src_col, dialect_tgt_col : str

        Returns
        -------
        pd.DataFrame
            Annotation batch with empty annotation columns, saved to
            results_dir/annotation_batch.csv.
        """
        rows: List[Dict] = []
        for idx, row in cases_df.reset_index(drop=True).iterrows():
            base: Dict[str, Any] = {
                "item_id": f"item_{idx:04d}",
                "sent_src": row.get(sent_src_col, ""),
                "sent_tgt": row.get(sent_tgt_col, ""),
                "dialect_src": row.get(dialect_src_col, ""),
                "dialect_tgt": row.get(dialect_tgt_col, ""),
            }
            if model_outputs:
                for model_id, outputs in model_outputs.items():
                    safe_id = model_id.replace("/", "_")
                    base[f"model_output_{safe_id}"] = outputs[idx] if idx < len(outputs) else ""

            # Empty annotation columns for annotators to fill
            for col in _ANNOTATION_SCHEMA:
                base[col] = ""

            rows.append(base)

        batch_df = pd.DataFrame(rows)
        path = self.results_dir / "annotation_batch.csv"
        batch_df.to_csv(path, index=False)
        logger.info("Saved annotation batch (%d items) to %s", len(batch_df), path)
        return batch_df

    # ------------------------------------------------------------------
    # Annotation analysis
    # ------------------------------------------------------------------

    def analyze_annotations(
        self,
        annotations_df: pd.DataFrame,
        annotator_col: str = "annotator_id",
    ) -> Dict:
        """
        Compute inter-annotator agreement and per-dialect statistics.

        Parameters
        ----------
        annotations_df : pd.DataFrame
            Completed annotations. Must have annotator_id and annotation columns.
        annotator_col : str

        Returns
        -------
        dict
            Keys: cohen_kappa (pairwise), krippendorff_alpha (per dimension),
                  per_dialect_means, per_dialect_stds.
            Saved to results_dir/annotation_analysis.json.
        """
        result: Dict = {}

        # Pairwise Cohen's kappa on consistency_with_variants
        kappas: List[float] = []
        if "consistency_with_variants" in annotations_df.columns and annotator_col in annotations_df.columns:
            annotators = annotations_df[annotator_col].unique()
            from itertools import combinations
            try:
                from sklearn.metrics import cohen_kappa_score
                pivot = annotations_df.pivot_table(index="item_id", columns=annotator_col, values="consistency_with_variants", aggfunc="first")
                for a1, a2 in combinations(annotators, 2):
                    if a1 in pivot.columns and a2 in pivot.columns:
                        sub = pivot[[a1, a2]].dropna()
                        if len(sub) > 1:
                            kappas.append(float(cohen_kappa_score(sub[a1].astype(int), sub[a2].astype(int))))
            except Exception as exc:
                logger.warning("Cohen's kappa computation failed: %s", exc)

        result["cohen_kappa_mean"] = float(np.mean(kappas)) if kappas else None
        result["cohen_kappa_pairs"] = kappas

        # Krippendorff's alpha on Likert items
        alphas: Dict[str, float] = {}
        likert_cols = [c for c in ["fluency", "dialect_appropriateness"] if c in annotations_df.columns]
        if annotator_col in annotations_df.columns and likert_cols:
            for col in likert_cols:
                try:
                    pivot_l = annotations_df.pivot_table(
                        index="item_id", columns=annotator_col, values=col, aggfunc="first"
                    ).values.astype(float)
                    alphas[col] = float(_krippendorff_alpha(pivot_l, level="ordinal"))
                except Exception as exc:
                    logger.warning("Krippendorff alpha for %s failed: %s", col, exc)

        result["krippendorff_alpha"] = alphas

        # Per-dialect statistics
        per_dialect: Dict[str, Dict] = {}
        metric_cols = [c for c in ["fluency", "dialect_appropriateness", "consistency_with_variants"] if c in annotations_df.columns]
        for dial_col in ("dialect_src", "dialect_tgt", "dialect"):
            if dial_col in annotations_df.columns:
                for dialect, grp in annotations_df.groupby(dial_col):
                    per_dialect[str(dialect)] = {
                        col: {
                            "mean": float(pd.to_numeric(grp[col], errors="coerce").mean()),
                            "std": float(pd.to_numeric(grp[col], errors="coerce").std()),
                        }
                        for col in metric_cols
                    }
                break

        result["per_dialect"] = per_dialect

        path = self.results_dir / "annotation_analysis.json"
        with open(path, "w") as f:
            json.dump(result, f, indent=2, default=lambda x: None if x is None else float(x) if not np.isnan(x) else None)
        logger.info("Saved annotation analysis to %s", path)
        return result

    # ------------------------------------------------------------------
    # Correlation with automated metrics
    # ------------------------------------------------------------------

    def correlate_with_auto_metrics(
        self,
        human_df: pd.DataFrame,
        auto_df: pd.DataFrame,
        human_cols: Optional[List[str]] = None,
        auto_cols: Optional[List[str]] = None,
        join_col: str = "item_id",
    ) -> pd.DataFrame:
        """
        Pearson and Spearman correlations between human ratings and auto metrics.

        Parameters
        ----------
        human_df : pd.DataFrame
        auto_df : pd.DataFrame
        human_cols : list of str, optional
        auto_cols : list of str, optional
        join_col : str

        Returns
        -------
        pd.DataFrame
            Columns: human_metric, auto_metric, pearson_r, pearson_p, spearman_r, spearman_p.
            Saved to results_dir/human_auto_correlation.csv.
        """
        from scipy import stats as scipy_stats

        if human_cols is None:
            human_cols = [c for c in ["fluency", "dialect_appropriateness", "consistency_with_variants"] if c in human_df.columns]
        if auto_cols is None:
            auto_cols = [c for c in ["mean_js", "flip_rate", "auic", "ddi"] if c in auto_df.columns]

        merged = human_df.merge(auto_df, on=join_col, how="inner") if join_col in human_df.columns and join_col in auto_df.columns else human_df

        rows: List[Dict] = []
        for hc in human_cols:
            for ac in auto_cols:
                if hc not in merged or ac not in merged:
                    continue
                sub = merged[[hc, ac]].apply(pd.to_numeric, errors="coerce").dropna()
                if len(sub) < 3:
                    continue
                pr, pp = scipy_stats.pearsonr(sub[hc], sub[ac])
                sr, sp = scipy_stats.spearmanr(sub[hc], sub[ac])
                rows.append({"human_metric": hc, "auto_metric": ac, "pearson_r": float(pr), "pearson_p": float(pp), "spearman_r": float(sr), "spearman_p": float(sp)})

        corr_df = pd.DataFrame(rows)
        path = self.results_dir / "human_auto_correlation.csv"
        corr_df.to_csv(path, index=False)
        logger.info("Saved human-auto correlation to %s", path)
        return corr_df


# ---------------------------------------------------------------------------
# Krippendorff's alpha
# ---------------------------------------------------------------------------

def _krippendorff_alpha(data: np.ndarray, level: str = "ordinal") -> float:
    """
    Compute Krippendorff's alpha for reliability.

    Parameters
    ----------
    data : np.ndarray
        Shape (n_items, n_annotators) — NaN for missing.
    level : str
        'nominal', 'ordinal', or 'interval'.

    Returns
    -------
    float
    """
    # Flatten to annotator × item (as expected by standard formula)
    D = data.T  # (n_annotators, n_items)
    n_ann, n_items = D.shape

    def _metric(v1, v2):
        if level == "nominal":
            return float(v1 != v2)
        elif level == "ordinal":
            return float((v1 - v2) ** 2)
        else:  # interval
            return float((v1 - v2) ** 2)

    observed_disagreement = 0.0
    total_pairs = 0
    for item_j in range(n_items):
        vals = D[:, item_j]
        valid = vals[~np.isnan(vals)]
        n_u = len(valid)
        if n_u < 2:
            continue
        for i in range(n_u):
            for k in range(i + 1, n_u):
                observed_disagreement += _metric(valid[i], valid[k])
                total_pairs += 1

    if total_pairs == 0:
        return 0.0
    observed_disagreement /= total_pairs

    all_vals = D.flatten()
    all_vals = all_vals[~np.isnan(all_vals)]
    expected_disagreement = 0.0
    total_pairs_e = 0
    for i in range(len(all_vals)):
        for k in range(i + 1, len(all_vals)):
            expected_disagreement += _metric(all_vals[i], all_vals[k])
            total_pairs_e += 1

    if total_pairs_e == 0 or expected_disagreement == 0:
        return 1.0
    expected_disagreement /= total_pairs_e
    return float(1 - observed_disagreement / expected_disagreement)


# ---------------------------------------------------------------------------
# Pipeline entry-point
# ---------------------------------------------------------------------------

def run_human_eval_protocol(
    pairs_df: pd.DataFrame,
    results_dir: Path,
    n_cases: int = 50,
    model_outputs: Optional[Dict[str, List[str]]] = None,
    annotations_df: Optional[pd.DataFrame] = None,
    auto_metrics_df: Optional[pd.DataFrame] = None,
    random_state: int = 42,
) -> Dict:
    """
    Full human evaluation protocol pipeline.

    Parameters
    ----------
    pairs_df : pd.DataFrame
        MADAR pairs with any disagreement / metric columns.
    results_dir : Path
    n_cases : int
    model_outputs : dict, optional
    annotations_df : pd.DataFrame, optional
        Pre-collected annotations (if available) for analysis.
    auto_metrics_df : pd.DataFrame, optional
        Automated metrics for correlation analysis.
    random_state : int

    Returns
    -------
    dict
        Keys: sampled_cases, annotation_batch, analysis (if annotations provided).
    """
    protocol = HumanEvalProtocol(results_dir / "human_eval")
    sampled = protocol.sample_disagreement_cases(pairs_df, n=n_cases, random_state=random_state)
    batch = protocol.generate_annotation_batch(sampled, model_outputs=model_outputs)

    result: Dict = {"sampled_cases": sampled, "annotation_batch": batch}

    if annotations_df is not None and not annotations_df.empty:
        analysis = protocol.analyze_annotations(annotations_df)
        result["analysis"] = analysis
        if auto_metrics_df is not None:
            corr = protocol.correlate_with_auto_metrics(annotations_df, auto_metrics_df)
            result["human_auto_correlation"] = corr

    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Human evaluation protocol")
    p.add_argument("--pairs_path", required=True, type=Path)
    p.add_argument("--results_dir", type=Path, default=Path("results"))
    p.add_argument("--n_cases", type=int, default=50)
    p.add_argument("--annotations_csv", type=Path, default=None)
    p.add_argument("--auto_metrics_csv", type=Path, default=None)
    p.add_argument("--random_state", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    args = _parse_args()
    pairs_df = pd.read_csv(args.pairs_path)
    annotations_df = pd.read_csv(args.annotations_csv) if args.annotations_csv else None
    auto_df = pd.read_csv(args.auto_metrics_csv) if args.auto_metrics_csv else None
    run_human_eval_protocol(
        pairs_df=pairs_df,
        results_dir=args.results_dir,
        n_cases=args.n_cases,
        annotations_df=annotations_df,
        auto_metrics_df=auto_df,
        random_state=args.random_state,
    )
