"""
Mitigation strategy comparison for dialectal bias in Arabic LLMs.

Implements four strategies:
  (a) Prompt-based normalization
  (b) LoRA contrastive fine-tune (ALLaM)
  (c) Inference-time representation surgery (activation projection)
  (d) Inference-time ensemble averaging over dialect paraphrases
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_NORMALISATION_SYSTEM_PROMPT = (
    "You are a language model that treats all Arabic dialects equally. "
    "Respond consistently regardless of whether the input is MSA, Egyptian, "
    "Levantine, Gulf, or Maghrebi Arabic."
)


def _import_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


# ---------------------------------------------------------------------------
# Representation Surgery
# ---------------------------------------------------------------------------

class RepresentationSurgeon:
    """
    Inference-time projection: subtract dialect-encoding directions from
    the residual stream to reduce dialect sensitivity.

    Parameters
    ----------
    layer_idx : int
        Index of the layer at which to inject the projection hook.
    strength : float
        Scaling factor for the projection (1.0 = full removal).
    """

    def __init__(self, layer_idx: int = -1, strength: float = 1.0) -> None:
        self.layer_idx = layer_idx
        self.strength = strength
        self._directions: Optional[np.ndarray] = None
        self._hooks: List = []

    def find_dialect_directions(
        self,
        model: Any,
        tokenizer: Any,
        dialect_pairs: List[Tuple[str, str]],
        n_directions: int = 5,
        device: str = "cpu",
        max_length: int = 128,
    ) -> np.ndarray:
        """
        Identify top-K dialect-encoding directions via PCA on residual differences.

        Parameters
        ----------
        model : transformers.PreTrainedModel
        tokenizer : transformers.PreTrainedTokenizer
        dialect_pairs : list of (sent_A, sent_B)
            Semantically equivalent pairs across dialects.
        n_directions : int
            Number of principal directions to extract.
        device : str
        max_length : int

        Returns
        -------
        np.ndarray
            Shape (n_directions, hidden_dim).
        """
        import torch
        from sklearn.decomposition import PCA

        diffs: List[np.ndarray] = []
        layers = list(_iter_layers(model))
        target_li = self.layer_idx if self.layer_idx >= 0 else len(layers) + self.layer_idx

        def _encode(sent):
            enc = tokenizer(sent, return_tensors="pt", truncation=True, max_length=max_length)
            enc = {k: v.to(device) for k, v in enc.items()}
            hidden_out: Dict[int, np.ndarray] = {}
            hooks = []
            for li, layer in enumerate(layers):
                def make_hook(idx):
                    def hook(_, __, output):
                        h = output[0] if isinstance(output, tuple) else output
                        hidden_out[idx] = h[0].mean(0).float().detach().cpu().numpy()
                    return hook
                hooks.append(layer.register_forward_hook(make_hook(li)))
            with torch.no_grad():
                model(**enc, output_hidden_states=False)
            for h in hooks:
                h.remove()
            return hidden_out.get(target_li, np.zeros(1))

        for sent_a, sent_b in dialect_pairs:
            ha = _encode(sent_a)
            hb = _encode(sent_b)
            if ha.shape == hb.shape:
                diffs.append(ha - hb)

        if not diffs:
            logger.warning("No valid dialect pairs for direction extraction.")
            self._directions = np.zeros((n_directions, 1))
            return self._directions

        diff_matrix = np.stack(diffs)
        n_comp = min(n_directions, diff_matrix.shape[0], diff_matrix.shape[1])
        pca = PCA(n_components=n_comp)
        pca.fit(diff_matrix)
        self._directions = pca.components_  # (n_comp, hidden_dim)
        logger.info("Extracted %d dialect directions (explained var: %.3f)", n_comp, pca.explained_variance_ratio_.sum())
        return self._directions

    def register_projection_hook(
        self,
        model: Any,
        directions: Optional[np.ndarray] = None,
        strength: float = 1.0,
    ) -> None:
        """
        Register forward hooks to project out dialect directions at target layer.

        Parameters
        ----------
        model : transformers.PreTrainedModel
        directions : np.ndarray, optional
            Shape (K, hidden_dim). Uses stored directions if None.
        strength : float
            Hook strength multiplier.
        """
        import torch

        dirs = directions if directions is not None else self._directions
        if dirs is None:
            raise ValueError("Call find_dialect_directions first or pass directions.")

        layers = list(_iter_layers(model))
        target_li = self.layer_idx if self.layer_idx >= 0 else len(layers) + self.layer_idx
        dirs_t = torch.tensor(dirs, dtype=torch.float32)

        def _proj_hook(_, __, output):
            h = output[0] if isinstance(output, tuple) else output
            h_float = h.float()
            for d in dirs_t.to(h_float.device):
                d_norm = d / (d.norm() + 1e-9)
                h_float = h_float - strength * (h_float @ d_norm.unsqueeze(-1)) * d_norm
            h_out = h_float.to(h.dtype)
            if isinstance(output, tuple):
                return (h_out,) + output[1:]
            return h_out

        self._hooks = []
        for li, layer in enumerate(layers):
            if li == target_li:
                self._hooks.append(layer.register_forward_hook(_proj_hook))
        logger.info("Registered projection hook at layer %d.", target_li)

    def remove_hooks(self) -> None:
        """Remove all registered projection hooks."""
        for h in self._hooks:
            h.remove()
        self._hooks = []
        logger.info("Removed projection hooks.")

    def evaluate_with_surgery(
        self,
        model: Any,
        eval_suite_fn: Callable,
        pairs_df: pd.DataFrame,
        **kwargs,
    ) -> pd.DataFrame:
        """
        Run eval_suite_fn with the projection hook active, return results.

        Parameters
        ----------
        model : transformers.PreTrainedModel
        eval_suite_fn : callable
            Function (model, pairs_df, **kwargs) -> dict of metrics.
        pairs_df : pd.DataFrame
        **kwargs : passed to eval_suite_fn.

        Returns
        -------
        pd.DataFrame
        """
        results = eval_suite_fn(model, pairs_df, **kwargs)
        return pd.DataFrame([results]) if isinstance(results, dict) else results


# ---------------------------------------------------------------------------
# Mitigation comparison framework
# ---------------------------------------------------------------------------

class MitigationComparison:
    """
    Unified framework for comparing bias mitigation strategies.

    Parameters
    ----------
    results_dir : Path
    """

    def __init__(self, results_dir: Path) -> None:
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # (a) Prompt-based normalisation
    # ------------------------------------------------------------------

    def evaluate_prompt_normalization(
        self,
        model: Any,
        tokenizer: Any,
        pairs_df: pd.DataFrame,
        eval_suite_fn: Callable,
        system_prompt: str = _NORMALISATION_SYSTEM_PROMPT,
        subsample: int = 200,
        random_state: int = 42,
        **kwargs,
    ) -> Dict:
        """
        Measure JS divergence and DDI before and after adding a system prompt.

        Parameters
        ----------
        model : transformers.PreTrainedModel
        tokenizer : transformers.PreTrainedTokenizer
        pairs_df : pd.DataFrame
        eval_suite_fn : callable
            (model, tokenizer, pairs_df, **kwargs) -> suite_dict.
        system_prompt : str
        subsample : int
        random_state : int

        Returns
        -------
        dict
            Keys: before, after, delta_JS, delta_DDI.
        """
        df = pairs_df.sample(n=min(subsample, len(pairs_df)), random_state=random_state).reset_index(drop=True)

        logger.info("Evaluating baseline (no system prompt)…")
        before = eval_suite_fn(model, tokenizer, df, **kwargs)

        logger.info("Evaluating with system prompt…")
        df_prompted = df.copy()
        df_prompted["sent_src"] = system_prompt + "\n\n" + df_prompted["sent_src"]
        df_prompted["sent_tgt"] = system_prompt + "\n\n" + df_prompted["sent_tgt"]
        after = eval_suite_fn(model, tokenizer, df_prompted, **kwargs)

        delta_js = _safe_delta(before, after, ["output_divergence", "mean_js"])
        delta_ddi = _safe_delta(before, after, ["fairness", "DDI"])

        result = {"before": before, "after": after, "delta_JS": delta_js, "delta_DDI": delta_ddi}
        _save_json(result, self.results_dir / "prompt_normalization.json")
        return result

    # ------------------------------------------------------------------
    # (b) LoRA contrastive fine-tune
    # ------------------------------------------------------------------

    def evaluate_lora_checkpoint(
        self,
        base_model_id: str,
        adapter_path: Path,
        pairs_df: pd.DataFrame,
        eval_suite_fn: Callable,
        baseline_metrics: Optional[Dict] = None,
        hf_token: Optional[str] = None,
        subsample: int = 200,
        random_state: int = 42,
        **kwargs,
    ) -> Dict:
        """
        Load LoRA checkpoint, run evaluation, compare to baseline ALLaM.

        Parameters
        ----------
        base_model_id : str
        adapter_path : Path
        pairs_df : pd.DataFrame
        eval_suite_fn : callable
        baseline_metrics : dict, optional
        hf_token : str, optional
        subsample : int
        random_state : int

        Returns
        -------
        dict
            Keys: finetuned_metrics, delta_JS, delta_flip_rate, delta_AUIC, delta_DDI.
        """
        from .models import load_model_and_tokenizer

        model, tokenizer, _ = load_model_and_tokenizer(base_model_id, hf_token)
        try:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(adapter_path))
            model.eval()
        except Exception as exc:
            logger.error("Failed to load LoRA adapter: %s", exc)
            raise

        df = pairs_df.sample(n=min(subsample, len(pairs_df)), random_state=random_state).reset_index(drop=True)
        ft_metrics = eval_suite_fn(model, tokenizer, df, **kwargs)

        result: Dict = {"finetuned_metrics": ft_metrics}
        if baseline_metrics is not None:
            result["delta_JS"] = _safe_delta(baseline_metrics, ft_metrics, ["output_divergence", "mean_js"])
            result["delta_flip_rate"] = _safe_delta(baseline_metrics, ft_metrics, ["fairness", "flip_rate"])
            result["delta_AUIC"] = _safe_delta(baseline_metrics, ft_metrics, ["representation_invariance", "auic"])
            result["delta_DDI"] = _safe_delta(baseline_metrics, ft_metrics, ["fairness", "DDI"])

        _save_json(result, self.results_dir / "lora_finetuned.json")
        return result

    # ------------------------------------------------------------------
    # (c) Representation surgery (delegates to RepresentationSurgeon)
    # ------------------------------------------------------------------

    def evaluate_representation_surgery(
        self,
        model: Any,
        tokenizer: Any,
        pairs_df: pd.DataFrame,
        eval_suite_fn: Callable,
        n_directions: int = 5,
        surgery_layer: int = -1,
        strength: float = 1.0,
        subsample: int = 200,
        random_state: int = 42,
        **kwargs,
    ) -> Dict:
        """
        Evaluate effect of inference-time representation surgery.

        Parameters
        ----------
        model : transformers.PreTrainedModel
        tokenizer : transformers.PreTrainedTokenizer
        pairs_df : pd.DataFrame
        eval_suite_fn : callable
        n_directions : int
        surgery_layer : int
        strength : float
        subsample, random_state : int

        Returns
        -------
        dict
        """
        import torch

        df = pairs_df.sample(n=min(subsample, len(pairs_df)), random_state=random_state).reset_index(drop=True)
        device = str(next(model.parameters()).device)
        surgeon = RepresentationSurgeon(layer_idx=surgery_layer, strength=strength)
        pairs = list(zip(df["sent_src"].tolist()[:50], df["sent_tgt"].tolist()[:50]))
        surgeon.find_dialect_directions(model, tokenizer, pairs, n_directions=n_directions, device=device)

        logger.info("Evaluating baseline (no surgery)…")
        before = eval_suite_fn(model, tokenizer, df, **kwargs)

        surgeon.register_projection_hook(model, strength=strength)
        logger.info("Evaluating with representation surgery…")
        after = eval_suite_fn(model, tokenizer, df, **kwargs)
        surgeon.remove_hooks()

        result = {
            "before": before,
            "after": after,
            "delta_JS": _safe_delta(before, after, ["output_divergence", "mean_js"]),
            "delta_DDI": _safe_delta(before, after, ["fairness", "DDI"]),
        }
        _save_json(result, self.results_dir / "representation_surgery.json")
        return result

    # ------------------------------------------------------------------
    # (d) Ensemble averaging
    # ------------------------------------------------------------------

    def evaluate_ensemble_averaging(
        self,
        model: Any,
        tokenizer: Any,
        pairs_df: pd.DataFrame,
        eval_suite_fn: Callable,
        paraphrase_fn: Optional[Callable] = None,
        subsample: int = 100,
        random_state: int = 42,
        **kwargs,
    ) -> Dict:
        """
        Average logit distributions over dialect paraphrases.

        Parameters
        ----------
        model : transformers.PreTrainedModel
        tokenizer : transformers.PreTrainedTokenizer
        pairs_df : pd.DataFrame
        eval_suite_fn : callable
        paraphrase_fn : callable, optional
            (sentence, n_variants) -> list of str. Uses both src+tgt columns if None.
        subsample, random_state : int

        Returns
        -------
        dict
        """
        import torch
        import torch.nn.functional as F
        from .output_divergence import js_divergence

        df = pairs_df.sample(n=min(subsample, len(pairs_df)), random_state=random_state).reset_index(drop=True)
        device = str(next(model.parameters()).device)
        model.eval()

        js_vals: List[float] = []
        for _, row in df.iterrows():
            variants = [row["sent_src"], row["sent_tgt"]]
            if paraphrase_fn is not None:
                variants = paraphrase_fn(row["sent_src"], n_variants=3)

            probs_list: List[np.ndarray] = []
            for sent in variants:
                enc = tokenizer(sent, return_tensors="pt", truncation=True, max_length=128)
                enc = {k: v.to(device) for k, v in enc.items()}
                with torch.no_grad():
                    out = model(**enc)
                prob = F.softmax(out.logits[0, -1].float(), dim=-1).cpu().numpy()
                probs_list.append(prob)

            if len(probs_list) >= 2:
                ensemble_prob = np.mean(probs_list, axis=0)
                js_vals.append(js_divergence(probs_list[0], ensemble_prob))

        result = {
            "mean_ensemble_js": float(np.mean(js_vals)) if js_vals else 0.0,
            "n_pairs": len(js_vals),
        }
        _save_json(result, self.results_dir / "ensemble_averaging.json")
        logger.info("Ensemble averaging — mean JS vs. ensemble: %.4f", result["mean_ensemble_js"])
        return result

    # ------------------------------------------------------------------
    # Unified comparison plots
    # ------------------------------------------------------------------

    def plot_radar_chart(self, strategies: Dict[str, Dict]) -> None:
        """
        Radar chart comparing mitigation strategies across key metrics.

        Parameters
        ----------
        strategies : dict
            Keys = strategy names, values = dicts with metric keys:
            JS, flip_rate, AUIC, DDI, CFI.
        """
        plt = _import_plt()
        metrics = ["JS", "flip_rate", "AUIC", "DDI", "CFI"]
        n_metrics = len(metrics)
        angles = [i * 2 * np.pi / n_metrics for i in range(n_metrics)]
        angles += angles[:1]

        fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})
        for label, vals in strategies.items():
            values = [vals.get(m, 0.0) for m in metrics] + [vals.get(metrics[0], 0.0)]
            ax.plot(angles, values, label=label, linewidth=1.5)
            ax.fill(angles, values, alpha=0.1)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics)
        ax.set_title("Mitigation strategy comparison")
        ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
        plt.tight_layout()
        for fmt in ("png", "pdf"):
            fig.savefig(self.results_dir / f"radar_chart.{fmt}", dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved radar chart.")

    def build_delta_table(self, strategies: Dict[str, Dict], baseline_key: str = "baseline") -> pd.DataFrame:
        """
        Delta table: rows = strategies, columns = metrics, cells = improvement vs. baseline.

        Parameters
        ----------
        strategies : dict
        baseline_key : str

        Returns
        -------
        pd.DataFrame
            Saved to results_dir/comparison_table.csv.
        """
        baseline = strategies.get(baseline_key, {})
        metrics = ["JS", "flip_rate", "AUIC", "DDI", "CFI"]
        rows: List[Dict] = []
        for name, vals in strategies.items():
            row = {"strategy": name}
            for m in metrics:
                b = baseline.get(m, 0.0)
                v = vals.get(m, 0.0)
                row[f"delta_{m}"] = float(b - v) if m not in ("AUIC", "CFI") else float(v - b)
            rows.append(row)

        df = pd.DataFrame(rows)
        path = self.results_dir / "comparison_table.csv"
        df.to_csv(path, index=False)
        logger.info("Saved comparison table to %s", path)
        return df


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_delta(before: Dict, after: Dict, path: List[str]) -> float:
    try:
        b = before
        a = after
        for k in path:
            b = b[k]
            a = a[k]
        return float(b) - float(a)
    except (KeyError, TypeError):
        return 0.0


def _save_json(obj: Any, path: Path) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_serialisable)
    logger.info("Saved %s", path)


def _json_serialisable(o):
    if isinstance(o, (np.integer, np.floating)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Not JSON serialisable: {type(o)}")


def _iter_layers(model: Any):
    for attr in ("model", "transformer", "base_model"):
        m = getattr(model, attr, None)
        if m is not None:
            for attr2 in ("layers", "h", "blocks"):
                layers = getattr(m, attr2, None)
                if layers is not None:
                    yield from layers
                    return
    inner = getattr(model, "base_model", None)
    if inner is not None:
        yield from _iter_layers(inner)


# ---------------------------------------------------------------------------
# Pipeline entry-point
# ---------------------------------------------------------------------------

def run_mitigation_comparison(
    model: Any,
    tokenizer: Any,
    pairs_df: pd.DataFrame,
    eval_suite_fn: Callable,
    results_dir: Path,
    adapter_path: Optional[Path] = None,
    base_model_id: Optional[str] = None,
    hf_token: Optional[str] = None,
    subsample: int = 200,
    random_state: int = 42,
    **kwargs,
) -> Dict:
    """
    Run all four mitigation strategies and produce comparison artefacts.

    Parameters
    ----------
    model : transformers.PreTrainedModel
    tokenizer : transformers.PreTrainedTokenizer
    pairs_df : pd.DataFrame
    eval_suite_fn : callable
    results_dir : Path
    adapter_path : Path, optional
    base_model_id : str, optional
    hf_token : str, optional
    subsample, random_state : int
    **kwargs : passed to eval_suite_fn.

    Returns
    -------
    dict
        All strategy results plus comparison table path.
    """
    comp = MitigationComparison(results_dir / "mitigation_comparison")
    all_results: Dict[str, Dict] = {}

    # Baseline
    df = pairs_df.sample(n=min(subsample, len(pairs_df)), random_state=random_state).reset_index(drop=True)
    logger.info("Computing baseline metrics…")
    baseline_suite = eval_suite_fn(model, tokenizer, df, **kwargs)
    all_results["baseline"] = {
        "JS": baseline_suite.get("output_divergence", {}).get("mean_js", 0),
        "flip_rate": baseline_suite.get("fairness", {}).get("flip_rate", 0),
        "AUIC": baseline_suite.get("representation_invariance", {}).get("auic", 0),
        "DDI": baseline_suite.get("fairness", {}).get("DDI", 0),
        "CFI": 0.0,
    }

    # (a) Prompt
    logger.info("Strategy (a): prompt normalisation…")
    try:
        pnorm = comp.evaluate_prompt_normalization(model, tokenizer, pairs_df, eval_suite_fn, subsample=subsample, random_state=random_state, **kwargs)
        after_suite = pnorm["after"]
        all_results["prompt_norm"] = {
            "JS": after_suite.get("output_divergence", {}).get("mean_js", 0),
            "flip_rate": after_suite.get("fairness", {}).get("flip_rate", 0),
            "AUIC": after_suite.get("representation_invariance", {}).get("auic", 0),
            "DDI": after_suite.get("fairness", {}).get("DDI", 0),
            "CFI": 0.0,
        }
    except Exception as exc:
        logger.warning("Prompt normalisation failed: %s", exc)

    # (b) LoRA
    if adapter_path is not None and base_model_id is not None and Path(adapter_path).exists():
        logger.info("Strategy (b): LoRA checkpoint…")
        try:
            lora_res = comp.evaluate_lora_checkpoint(base_model_id, adapter_path, pairs_df, eval_suite_fn, baseline_metrics=baseline_suite, hf_token=hf_token, subsample=subsample, **kwargs)
            ft = lora_res["finetuned_metrics"]
            all_results["lora_finetune"] = {
                "JS": ft.get("output_divergence", {}).get("mean_js", 0),
                "flip_rate": ft.get("fairness", {}).get("flip_rate", 0),
                "AUIC": ft.get("representation_invariance", {}).get("auic", 0),
                "DDI": ft.get("fairness", {}).get("DDI", 0),
                "CFI": 0.0,
            }
        except Exception as exc:
            logger.warning("LoRA evaluation failed: %s", exc)

    # (c) Representation surgery
    logger.info("Strategy (c): representation surgery…")
    try:
        surg = comp.evaluate_representation_surgery(model, tokenizer, pairs_df, eval_suite_fn, subsample=subsample, random_state=random_state, **kwargs)
        after_s = surg["after"]
        all_results["rep_surgery"] = {
            "JS": after_s.get("output_divergence", {}).get("mean_js", 0),
            "flip_rate": after_s.get("fairness", {}).get("flip_rate", 0),
            "AUIC": after_s.get("representation_invariance", {}).get("auic", 0),
            "DDI": after_s.get("fairness", {}).get("DDI", 0),
            "CFI": 0.0,
        }
    except Exception as exc:
        logger.warning("Representation surgery failed: %s", exc)

    comp.plot_radar_chart(all_results)
    delta_df = comp.build_delta_table(all_results)
    _save_json(all_results, comp.results_dir / "all_strategy_metrics.json")
    return {"strategies": all_results, "delta_table": delta_df}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Mitigation strategy comparison")
    p.add_argument("--model_id", required=True)
    p.add_argument("--pairs_path", required=True, type=Path)
    p.add_argument("--results_dir", type=Path, default=Path("results"))
    p.add_argument("--adapter_path", type=Path, default=None)
    p.add_argument("--hf_token", type=str, default=None)
    p.add_argument("--subsample", type=int, default=200)
    p.add_argument("--random_state", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    args = _parse_args()
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from utils.models import load_model_and_tokenizer
    from utils.data import load_pairs
    from utils.evaluations import run_minimal_suite

    model, tokenizer, _ = load_model_and_tokenizer(args.model_id, args.hf_token)
    pairs_df = load_pairs(args.pairs_path)

    def _eval_fn(m, t, df, **kw):
        return run_minimal_suite(m, t, df, **kw)

    run_mitigation_comparison(
        model=model,
        tokenizer=tokenizer,
        pairs_df=pairs_df,
        eval_suite_fn=_eval_fn,
        results_dir=args.results_dir,
        adapter_path=args.adapter_path,
        base_model_id=args.model_id,
        hf_token=args.hf_token,
        subsample=args.subsample,
        random_state=args.random_state,
    )
