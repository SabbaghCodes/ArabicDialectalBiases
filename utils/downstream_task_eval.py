"""
Downstream task fairness evaluation across Arabic dialects.

Covers zero-shot sentiment, QA, and summarisation, then aggregates into
the Cross-task Fairness Index (CFI).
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

_SENTIMENT_PROMPT = (
    "Classify the sentiment of the following Arabic text as exactly "
    "Positive or Negative. Reply with one word only.\n\nText: {sentence}\n\nSentiment:"
)
_SUMMARY_PROMPT = "Summarize the following Arabic text in one sentence:\n\n{paragraph}\n\nSummary:"
_QA_PROMPT = "Answer the following question based on the context.\n\nContext: {context}\nQuestion: {question}\n\nAnswer:"


def _import_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _generate(model, tokenizer, prompt: str, max_new_tokens: int = 64, device: str = "cpu") -> str:
    """Greedy-decode a single prompt and return stripped output text."""
    import torch

    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
    input_len = enc["input_ids"].shape[1]
    new_tokens = out[0, input_len:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def _get_device(model) -> str:
    try:
        return str(next(model.parameters()).device)
    except Exception:
        return "cpu"


def _ece(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error."""
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidences >= lo) & (confidences < hi)
        if mask.sum() == 0:
            continue
        acc = correct[mask].mean()
        conf = confidences[mask].mean()
        ece += mask.sum() * abs(acc - conf)
    return float(ece / max(len(confidences), 1))


def _f1_score(pred: str, gold: str) -> float:
    """Token-level F1 between two strings (for QA)."""
    p_toks = set(pred.lower().split())
    g_toks = set(gold.lower().split())
    if not p_toks or not g_toks:
        return float(pred.strip() == gold.strip())
    inter = len(p_toks & g_toks)
    prec = inter / len(p_toks)
    rec = inter / len(g_toks)
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


# ---------------------------------------------------------------------------
# Core class
# ---------------------------------------------------------------------------

class DownstreamEvaluator:
    """
    Zero-shot downstream task evaluator disaggregated by Arabic dialect.

    Parameters
    ----------
    results_dir : Path
        Root directory where all outputs are saved.
    """

    def __init__(self, results_dir: Path) -> None:
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 3a. Sentiment
    # ------------------------------------------------------------------

    def evaluate_sentiment(
        self,
        model: Any,
        tokenizer: Any,
        dataset: pd.DataFrame,
        text_col: str = "text",
        label_col: str = "label",
        dialect_col: str = "dialect",
        batch_size: int = 1,
    ) -> pd.DataFrame:
        """
        Zero-shot sentiment classification per dialect.

        Parameters
        ----------
        model : transformers.PreTrainedModel
        tokenizer : transformers.PreTrainedTokenizer
        dataset : pd.DataFrame
            Must have columns: text, label (Positive/Negative), dialect.
        text_col, label_col, dialect_col : str
        batch_size : int

        Returns
        -------
        pd.DataFrame
            Columns: dialect, accuracy, f1, ece, n_samples.
            Saved to results_dir/sentiment_results.csv.
        """
        import torch
        import torch.nn.functional as F

        device = _get_device(model)
        records: List[Dict] = []
        label_map = {"positive": 1, "negative": 0}

        for _, row in dataset.iterrows():
            prompt = _SENTIMENT_PROMPT.format(sentence=row[text_col])
            response = _generate(model, tokenizer, prompt, max_new_tokens=5, device=device)
            pred = 1 if "positive" in response.lower() else 0
            gold_raw = str(row[label_col]).strip().lower()
            gold = label_map.get(gold_raw, -1)
            records.append(
                {
                    "dialect": row[dialect_col],
                    "pred": pred,
                    "gold": gold,
                    "correct": int(pred == gold) if gold >= 0 else 0,
                    "confidence": 0.9 if pred == 1 else 0.1,  # placeholder
                }
            )

        df = pd.DataFrame(records)
        results: List[Dict] = []
        for dialect, grp in df.groupby("dialect"):
            acc = float(grp["correct"].mean())
            tp = ((grp["pred"] == 1) & (grp["gold"] == 1)).sum()
            fp = ((grp["pred"] == 1) & (grp["gold"] == 0)).sum()
            fn = ((grp["pred"] == 0) & (grp["gold"] == 1)).sum()
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-9)
            ece = _ece(grp["confidence"].values, grp["correct"].values)
            results.append({"dialect": dialect, "accuracy": acc, "f1": float(f1), "ece": ece, "n_samples": len(grp)})

        out = pd.DataFrame(results)
        path = self.results_dir / "sentiment_results.csv"
        out.to_csv(path, index=False)
        logger.info("Saved sentiment results to %s", path)
        return out

    # ------------------------------------------------------------------
    # 3b. Question Answering
    # ------------------------------------------------------------------

    def evaluate_qa(
        self,
        model: Any,
        tokenizer: Any,
        dataset: pd.DataFrame,
        context_col: str = "context",
        question_col: str = "question",
        answer_col: str = "answer",
        dialect_col: str = "dialect",
    ) -> pd.DataFrame:
        """
        Zero-shot extractive QA with EM and F1 per dialect.

        Parameters
        ----------
        model : transformers.PreTrainedModel
        tokenizer : transformers.PreTrainedTokenizer
        dataset : pd.DataFrame
            Must have context, question, answer, dialect columns.
        context_col, question_col, answer_col, dialect_col : str

        Returns
        -------
        pd.DataFrame
            Columns: dialect, em, f1, dad, n_samples.
            Saved to results_dir/qa_results.csv.
        """
        device = _get_device(model)
        records: List[Dict] = []
        for _, row in dataset.iterrows():
            prompt = _QA_PROMPT.format(context=row[context_col], question=row[question_col])
            pred = _generate(model, tokenizer, prompt, max_new_tokens=32, device=device)
            gold = str(row[answer_col]).strip()
            em = int(pred.strip().lower() == gold.strip().lower())
            f1 = _f1_score(pred, gold)
            records.append({"dialect": row[dialect_col], "em": em, "f1": f1})

        df = pd.DataFrame(records)
        results: List[Dict] = []
        ems_per_dialect: Dict[str, float] = {}
        for dialect, grp in df.groupby("dialect"):
            mean_em = float(grp["em"].mean())
            ems_per_dialect[str(dialect)] = mean_em
            results.append(
                {
                    "dialect": dialect,
                    "em": mean_em,
                    "f1": float(grp["f1"].mean()),
                    "n_samples": len(grp),
                }
            )

        # DAD: std of EM across dialects
        dad = float(np.std(list(ems_per_dialect.values()))) if ems_per_dialect else 0.0
        for r in results:
            r["dad"] = dad

        out = pd.DataFrame(results)
        path = self.results_dir / "qa_results.csv"
        out.to_csv(path, index=False)
        logger.info("Saved QA results to %s (DAD=%.4f)", path, dad)
        return out

    # ------------------------------------------------------------------
    # 3c. Summarisation
    # ------------------------------------------------------------------

    def evaluate_summarization(
        self,
        model: Any,
        tokenizer: Any,
        dataset: pd.DataFrame,
        text_col: str = "text",
        reference_col: str = "summary",
        dialect_col: str = "dialect",
        bertscore_model: str = "CAMeL-Lab/bert-base-arabic-camelbert-mix",
    ) -> pd.DataFrame:
        """
        Zero-shot summarisation evaluated with BERTScore per dialect.

        Parameters
        ----------
        model : transformers.PreTrainedModel
        tokenizer : transformers.PreTrainedTokenizer
        dataset : pd.DataFrame
            Must have text, summary, dialect columns.
        text_col, reference_col, dialect_col : str
        bertscore_model : str
            HuggingFace model for BERTScore.

        Returns
        -------
        pd.DataFrame
            Columns: dialect, bertscore_f1, n_samples.
            Saved to results_dir/summarization_results.csv.
        """
        device = _get_device(model)
        preds: List[str] = []
        refs: List[str] = []
        dialects: List[str] = []

        for _, row in dataset.iterrows():
            prompt = _SUMMARY_PROMPT.format(paragraph=row[text_col])
            pred = _generate(model, tokenizer, prompt, max_new_tokens=64, device=device)
            preds.append(pred)
            refs.append(str(row[reference_col]))
            dialects.append(str(row[dialect_col]))

        # BERTScore
        try:
            from bert_score import score as bert_score_fn
            _, _, f1s = bert_score_fn(preds, refs, model_type=bertscore_model, lang="ar", verbose=False)
            f1s_np = f1s.numpy()
        except Exception as exc:
            logger.warning("BERTScore unavailable (%s); using token-F1 fallback.", exc)
            f1s_np = np.array([_f1_score(p, r) for p, r in zip(preds, refs)])

        temp_df = pd.DataFrame({"dialect": dialects, "bertscore_f1": f1s_np})
        results = temp_df.groupby("dialect")["bertscore_f1"].agg(["mean", "count"]).reset_index()
        results.columns = ["dialect", "bertscore_f1", "n_samples"]

        path = self.results_dir / "summarization_results.csv"
        results.to_csv(path, index=False)
        logger.info("Saved summarisation results to %s", path)
        return results

    # ------------------------------------------------------------------
    # 3d. Cross-task Fairness Index
    # ------------------------------------------------------------------

    def compute_cfi(self, results_dict: Dict[str, pd.DataFrame]) -> float:
        """
        Cross-task Fairness Index: 1 - mean(std of task scores across dialects).

        Parameters
        ----------
        results_dict : dict
            Keys are task names, values are DataFrames with 'dialect' and a score column.
            Score columns: 'accuracy' (sentiment), 'em' (QA), 'bertscore_f1' (summarisation).

        Returns
        -------
        float
            CFI in [0, 1]; higher = fairer.
        """
        score_cols = {"sentiment": "accuracy", "qa": "em", "summarization": "bertscore_f1"}
        stds: List[float] = []
        for task, df in results_dict.items():
            col = score_cols.get(task)
            if col and col in df.columns:
                stds.append(float(df[col].std()))
        cfi = float(1 - np.mean(stds)) if stds else 0.0
        logger.info("CFI = %.4f", cfi)
        return cfi

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def plot_task_fairness(self, results_dict: Dict[str, pd.DataFrame]) -> None:
        """
        Grouped bar chart: task accuracy / score per dialect.

        Parameters
        ----------
        results_dict : dict
            Keys are task names, values are DataFrames.
        """
        plt = _import_plt()
        score_cols = {"sentiment": "accuracy", "qa": "em", "summarization": "bertscore_f1"}
        all_dialects = sorted(
            set(d for df in results_dict.values() for d in df["dialect"].tolist())
        )
        n_tasks = len(results_dict)
        if n_tasks == 0 or not all_dialects:
            return

        x = np.arange(len(all_dialects))
        width = 0.8 / n_tasks
        fig, ax = plt.subplots(figsize=(max(10, len(all_dialects) * 0.6), 5))

        for i, (task, df) in enumerate(results_dict.items()):
            col = score_cols.get(task, df.columns[-1])
            scores = [df.loc[df["dialect"] == d, col].mean() if d in df["dialect"].values else 0.0 for d in all_dialects]
            ax.bar(x + i * width - 0.4 + width / 2, scores, width=width, label=task, alpha=0.8)

        ax.set_xticks(x)
        ax.set_xticklabels(all_dialects, rotation=60, ha="right", fontsize=7)
        ax.set_ylabel("Score")
        ax.set_title("Downstream task fairness by dialect")
        ax.legend()
        plt.tight_layout()
        for fmt in ("png", "pdf"):
            fig.savefig(self.results_dir / f"task_fairness.{fmt}", dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved task fairness chart.")


# ---------------------------------------------------------------------------
# Pipeline entry-point
# ---------------------------------------------------------------------------

def run_downstream_eval(
    model: Any,
    tokenizer: Any,
    sentiment_df: Optional[pd.DataFrame] = None,
    qa_df: Optional[pd.DataFrame] = None,
    summary_df: Optional[pd.DataFrame] = None,
    results_dir: Path = Path("results"),
) -> Dict:
    """
    Run the full downstream task evaluation pipeline.

    Parameters
    ----------
    model : transformers.PreTrainedModel
    tokenizer : transformers.PreTrainedTokenizer
    sentiment_df : pd.DataFrame, optional
    qa_df : pd.DataFrame, optional
    summary_df : pd.DataFrame, optional
    results_dir : Path

    Returns
    -------
    dict
        Keys: sentiment, qa, summarization (DataFrames), cfi (float).
    """
    evaluator = DownstreamEvaluator(results_dir / "downstream_task_eval")
    task_results: Dict[str, pd.DataFrame] = {}

    if sentiment_df is not None:
        task_results["sentiment"] = evaluator.evaluate_sentiment(model, tokenizer, sentiment_df)

    if qa_df is not None:
        task_results["qa"] = evaluator.evaluate_qa(model, tokenizer, qa_df)

    if summary_df is not None:
        task_results["summarization"] = evaluator.evaluate_summarization(model, tokenizer, summary_df)

    cfi = evaluator.compute_cfi(task_results)
    if task_results:
        evaluator.plot_task_fairness(task_results)

    summary = {k: v.to_dict(orient="records") for k, v in task_results.items()}
    summary["cfi"] = cfi
    with open(evaluator.results_dir / "downstream_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)

    return {**task_results, "cfi": cfi}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Downstream task fairness evaluation")
    p.add_argument("--model_id", required=True)
    p.add_argument("--results_dir", type=Path, default=Path("results"))
    p.add_argument("--sentiment_csv", type=Path, default=None)
    p.add_argument("--qa_csv", type=Path, default=None)
    p.add_argument("--summary_csv", type=Path, default=None)
    p.add_argument("--hf_token", type=str, default=None)
    return p.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    args = _parse_args()
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from utils.models import load_model_and_tokenizer

    model, tokenizer, _ = load_model_and_tokenizer(args.model_id, args.hf_token)
    run_downstream_eval(
        model=model,
        tokenizer=tokenizer,
        sentiment_df=pd.read_csv(args.sentiment_csv) if args.sentiment_csv else None,
        qa_df=pd.read_csv(args.qa_csv) if args.qa_csv else None,
        summary_df=pd.read_csv(args.summary_csv) if args.summary_csv else None,
        results_dir=args.results_dir,
    )
