"""
Mechanistic interpretability: localize dialect bias within transformer layers.

Implements logit lens, attention head sensitivity scoring, and activation
patching (causal tracing) to pinpoint where dialect information is encoded.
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


def _import_torch():
    import torch
    return torch


def _import_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


# ---------------------------------------------------------------------------
# Core class
# ---------------------------------------------------------------------------

class MechanisticAnalyzer:
    """
    Mechanistic interpretability tools for dialect bias localisation.

    Parameters
    ----------
    results_dir : Path
        Root directory where all outputs are saved.
    device : str, optional
        Torch device string ('cuda' or 'cpu'). Auto-detected if None.
    """

    def __init__(self, results_dir: Path, device: Optional[str] = None) -> None:
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        torch = _import_torch()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------------
    # 1. Logit lens
    # ------------------------------------------------------------------

    def logit_lens(
        self,
        model: Any,
        tokenizer: Any,
        sentence_pairs: List[Tuple[str, str]],
        batch_size: int = 4,
        max_length: int = 128,
    ) -> pd.DataFrame:
        """
        Project each layer's residual stream to vocabulary and measure
        JS divergence between dialect A and dialect B representations.

        Parameters
        ----------
        model : transformers.PreTrainedModel
            A causal LM with output_hidden_states support.
        tokenizer : transformers.PreTrainedTokenizer
        sentence_pairs : list of (sent_A, sent_B)
            Semantically equivalent sentence pairs.
        batch_size : int
        max_length : int

        Returns
        -------
        pd.DataFrame
            Columns: pair_idx, layer, js_divergence.
            Saved to results_dir/logit_lens_divergence.csv.
        """
        import torch
        import torch.nn.functional as F

        model.eval()
        lm_head = _get_lm_head(model)
        if lm_head is None:
            raise RuntimeError("Could not locate lm_head in model.")

        records: List[Dict] = []
        for pair_idx, (sent_a, sent_b) in enumerate(sentence_pairs):
            for side, sent in (("A", sent_a), ("B", sent_b)):
                enc = tokenizer(
                    sent,
                    return_tensors="pt",
                    truncation=True,
                    max_length=max_length,
                    padding=False,
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                with torch.no_grad():
                    out = model(**enc, output_hidden_states=True)
                    hidden = out.hidden_states  # tuple: (n_layers+1, bs, seq, dim)
                    for layer_idx, h in enumerate(hidden):
                        # mean pool over sequence, project to vocab
                        pooled = h[0].mean(0, keepdim=True)  # (1, dim)
                        logits = lm_head(pooled)  # (1, vocab)
                        probs = (
                            F.softmax(logits.float(), dim=-1).squeeze(0).detach().cpu().numpy()
                        )
                        records.append(
                            {
                                "pair_idx": pair_idx,
                                "side": side,
                                "layer": layer_idx,
                                "probs": probs,
                            }
                        )

        # compute JS divergence per pair per layer
        from .output_divergence import js_divergence

        rows: List[Dict] = []
        for pair_idx in range(len(sentence_pairs)):
            side_a = {r["layer"]: r["probs"] for r in records if r["pair_idx"] == pair_idx and r["side"] == "A"}
            side_b = {r["layer"]: r["probs"] for r in records if r["pair_idx"] == pair_idx and r["side"] == "B"}
            for layer in side_a:
                js = js_divergence(side_a[layer], side_b[layer])
                rows.append({"pair_idx": pair_idx, "layer": layer, "js_divergence": js})

        df = pd.DataFrame(rows)
        csv_path = self.results_dir / "logit_lens_divergence.csv"
        df.to_csv(csv_path, index=False)
        logger.info("Saved logit lens results to %s", csv_path)
        return df

    # ------------------------------------------------------------------
    # 2. Attention head sensitivity
    # ------------------------------------------------------------------

    def head_sensitivity(
        self,
        model: Any,
        tokenizer: Any,
        sentence_pairs: List[Tuple[str, str]],
        max_length: int = 128,
    ) -> np.ndarray:
        """
        For each attention head, compute mean L2 distance between attention
        matrices on semantically equivalent dialect pairs.

        Parameters
        ----------
        model : transformers.PreTrainedModel
        tokenizer : transformers.PreTrainedTokenizer
        sentence_pairs : list of (sent_A, sent_B)
        max_length : int

        Returns
        -------
        np.ndarray
            Shape (n_layers, n_heads). Saved as npy and heatmap PNG.
        """
        import torch

        model.eval()
        n_layers, n_heads = _get_model_shape(model)
        sum_dists = np.zeros((n_layers, n_heads))
        count = 0

        for sent_a, sent_b in sentence_pairs:
            attn_a = _get_attention(model, tokenizer, sent_a, max_length, self.device)
            attn_b = _get_attention(model, tokenizer, sent_b, max_length, self.device)
            if attn_a is None or attn_b is None:
                continue
            for li in range(min(n_layers, len(attn_a))):
                mat_a = attn_a[li]  # (n_heads, seq, seq)
                mat_b = attn_b[li]
                min_seq = min(mat_a.shape[-1], mat_b.shape[-1])
                for hi in range(min(n_heads, mat_a.shape[0])):
                    a_crop = mat_a[hi, :min_seq, :min_seq]
                    b_crop = mat_b[hi, :min_seq, :min_seq]
                    dist = float(np.linalg.norm(a_crop - b_crop))
                    sum_dists[li, hi] += dist
            count += 1

        sensitivity = sum_dists / max(count, 1)
        np.save(self.results_dir / "head_sensitivity.npy", sensitivity)
        self.plot_head_heatmap(sensitivity)
        return sensitivity

    # ------------------------------------------------------------------
    # 3. Activation patching (causal tracing)
    # ------------------------------------------------------------------

    def activation_patch(
        self,
        model: Any,
        tokenizer: Any,
        pair_a: str,
        pair_b: str,
        max_length: int = 128,
    ) -> np.ndarray:
        """
        Activation patching: for each layer, patch residual stream activations
        from pair_a into a forward pass on pair_b and measure JS logit shift.

        Parameters
        ----------
        model : transformers.PreTrainedModel
        tokenizer : transformers.PreTrainedTokenizer
        pair_a : str
            "Clean" dialect sentence (source of cached activations).
        pair_b : str
            "Corrupted" dialect sentence (baseline).
        max_length : int

        Returns
        -------
        np.ndarray
            Shape (n_layers,) — JS shift when patching each layer.
            Saved as npy and causal trace heatmap.
        """
        import torch
        import torch.nn.functional as F
        from .output_divergence import js_divergence

        model.eval()
        cached: Dict[int, torch.Tensor] = {}

        # Step 1: cache residual stream from pair_a
        hooks_a = []
        for li, layer in enumerate(_iter_layers(model)):
            def make_cache_hook(idx):
                def hook(_, __, output):
                    h = output[0] if isinstance(output, tuple) else output
                    cached[idx] = h.detach().clone()
                return hook
            hooks_a.append(layer.register_forward_hook(make_cache_hook(li)))

        enc_a = tokenizer(pair_a, return_tensors="pt", truncation=True, max_length=max_length)
        enc_a = {k: v.to(self.device) for k, v in enc_a.items()}
        with torch.no_grad():
            out_a = model(**enc_a)

        for h in hooks_a:
            h.remove()

        # Baseline: full forward on pair_b
        enc_b = tokenizer(pair_b, return_tensors="pt", truncation=True, max_length=max_length)
        enc_b = {k: v.to(self.device) for k, v in enc_b.items()}
        lm_head = _get_lm_head(model)

        with torch.no_grad():
            out_b_base = model(**enc_b)
            prob_b = F.softmax(out_b_base.logits[0, -1].float(), dim=-1).detach().cpu().numpy()

        layers = list(_iter_layers(model))
        n_layers = len(layers)
        shift = np.zeros(n_layers)

        for patch_li in range(n_layers):
            hooks_p = []

            def make_patch_hook(idx):
                def hook(_, __, output):
                    if idx != patch_li or idx not in cached:
                        return output
                    h = output[0] if isinstance(output, tuple) else output
                    min_seq = min(h.shape[1], cached[idx].shape[1])
                    patched = h.clone()
                    patched[:, :min_seq, :] = cached[idx][:, :min_seq, :].to(h.device)
                    if isinstance(output, tuple):
                        return (patched,) + output[1:]
                    return patched
                return hook

            for li, layer in enumerate(layers):
                hooks_p.append(layer.register_forward_hook(make_patch_hook(li)))

            with torch.no_grad():
                out_patched = model(**enc_b)
                prob_patched = F.softmax(
                    out_patched.logits[0, -1].float(), dim=-1
                ).detach().cpu().numpy()
            for h in hooks_p:
                h.remove()
            shift[patch_li] = js_divergence(prob_b, prob_patched)

        np.save(self.results_dir / "causal_trace.npy", shift)
        self.plot_causal_trace(shift)
        return shift

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def plot_head_heatmap(self, sensitivity_matrix: np.ndarray) -> None:
        """
        Save an attention head sensitivity heatmap.

        Parameters
        ----------
        sensitivity_matrix : np.ndarray
            Shape (n_layers, n_heads).
        """
        plt = _import_plt()
        fig, ax = plt.subplots(figsize=(max(8, sensitivity_matrix.shape[1] * 0.4), max(5, sensitivity_matrix.shape[0] * 0.3)))
        im = ax.imshow(sensitivity_matrix, aspect="auto", cmap="hot_r", origin="upper")
        plt.colorbar(im, ax=ax, label="Mean L2 distance")
        ax.set_xlabel("Head index")
        ax.set_ylabel("Layer index")
        ax.set_title("Attention head dialect sensitivity")
        plt.tight_layout()
        for fmt in ("png", "pdf"):
            fig.savefig(self.results_dir / f"head_sensitivity_heatmap.{fmt}", dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved head sensitivity heatmap.")

    def plot_causal_trace(self, patch_results: np.ndarray) -> None:
        """
        Bar chart of JS logit shift when patching each layer.

        Parameters
        ----------
        patch_results : np.ndarray
            Shape (n_layers,).
        """
        plt = _import_plt()
        fig, ax = plt.subplots(figsize=(max(8, len(patch_results) * 0.35), 4))
        ax.bar(range(len(patch_results)), patch_results)
        ax.set_xlabel("Layer patched")
        ax.set_ylabel("JS logit shift")
        ax.set_title("Causal tracing: dialect encoding by layer")
        plt.tight_layout()
        for fmt in ("png", "pdf"):
            fig.savefig(self.results_dir / f"causal_trace.{fmt}", dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved causal trace chart.")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def save_summary(
        self,
        logit_df: Optional[pd.DataFrame] = None,
        sensitivity: Optional[np.ndarray] = None,
        causal: Optional[np.ndarray] = None,
    ) -> None:
        """Persist a JSON summary of key mechanistic findings."""
        summary: Dict = {}
        if logit_df is not None and not logit_df.empty:
            by_layer = logit_df.groupby("layer")["js_divergence"].mean()
            peak_layer = int(by_layer.idxmax())
            summary["logit_lens"] = {
                "peak_divergence_layer": peak_layer,
                "peak_divergence_value": float(by_layer[peak_layer]),
                "mean_divergence_all_layers": float(by_layer.mean()),
            }
        if sensitivity is not None:
            max_li, max_hi = np.unravel_index(np.argmax(sensitivity), sensitivity.shape)
            summary["head_sensitivity"] = {
                "most_sensitive_layer": int(max_li),
                "most_sensitive_head": int(max_hi),
                "max_sensitivity": float(sensitivity.max()),
                "mean_sensitivity": float(sensitivity.mean()),
            }
        if causal is not None and len(causal):
            summary["causal_tracing"] = {
                "peak_patch_layer": int(np.argmax(causal)),
                "peak_js_shift": float(causal.max()),
                "mean_js_shift": float(causal.mean()),
            }
        path = self.results_dir / "mechanistic_summary.json"
        with open(path, "w") as f:
            json.dump(summary, f, indent=2)
        logger.info("Saved mechanistic summary to %s", path)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_lm_head(model: Any):
    for name in ("lm_head", "embed_out", "output"):
        head = getattr(model, name, None)
        if head is not None:
            return head
    # Walk base_model for PEFT
    base = getattr(model, "base_model", None)
    if base is not None:
        return _get_lm_head(base)
    return None


def _iter_layers(model: Any):
    """Yield transformer decoder layers in order."""
    for attr in ("model", "transformer", "base_model"):
        m = getattr(model, attr, None)
        if m is not None:
            for attr2 in ("layers", "h", "blocks"):
                layers = getattr(m, attr2, None)
                if layers is not None:
                    yield from layers
                    return
    # PEFT unwrap
    inner = getattr(model, "base_model", None)
    if inner is not None:
        yield from _iter_layers(inner)


def _get_model_shape(model: Any) -> Tuple[int, int]:
    cfg = getattr(model, "config", None)
    if cfg is None:
        cfg = getattr(getattr(model, "base_model", None), "config", None)
    n_layers = getattr(cfg, "num_hidden_layers", 32)
    n_heads = getattr(cfg, "num_attention_heads", 32)
    return n_layers, n_heads


def _get_attention(
    model: Any,
    tokenizer: Any,
    sentence: str,
    max_length: int,
    device: str,
) -> Optional[List[np.ndarray]]:
    """Return list of (n_heads, seq, seq) numpy arrays per layer, or None."""
    import torch

    enc = tokenizer(sentence, return_tensors="pt", truncation=True, max_length=max_length, padding=False)
    enc = {k: v.to(device) for k, v in enc.items()}
    try:
        with torch.no_grad():
            out = model(**enc, output_attentions=True)
    except Exception as exc:
        logger.debug("output_attentions not supported: %s", exc)
        return None
    attns = out.attentions
    if attns is None:
        return None
    result = []
    for layer_attn in attns:
        # (batch, heads, seq, seq)
        arr = layer_attn[0].float().detach().cpu().numpy()
        result.append(arr)
    return result


# ---------------------------------------------------------------------------
# Pipeline entry-point
# ---------------------------------------------------------------------------

def run_mechanistic_analysis(
    model: Any,
    tokenizer: Any,
    pairs_df: pd.DataFrame,
    results_dir: Path,
    subsample: int = 50,
    random_state: int = 42,
    device: Optional[str] = None,
) -> Dict:
    """
    Full mechanistic interpretability pipeline.

    Parameters
    ----------
    model : transformers.PreTrainedModel
    tokenizer : transformers.PreTrainedTokenizer
    pairs_df : pd.DataFrame
        MADAR pairs (columns: sent_src, sent_tgt, dialect_src, dialect_tgt).
    results_dir : Path
    subsample : int
        Number of pairs to use.
    random_state : int
    device : str, optional

    Returns
    -------
    dict
        Keys: logit_lens_df, head_sensitivity, causal_shift.
    """
    analyzer = MechanisticAnalyzer(results_dir / "mechanistic_interpretability", device=device)
    df = pairs_df.sample(n=min(subsample, len(pairs_df)), random_state=random_state).reset_index(drop=True)
    pairs = list(zip(df["sent_src"].tolist(), df["sent_tgt"].tolist()))

    logger.info("Running logit lens on %d pairs…", len(pairs))
    logit_df = analyzer.logit_lens(model, tokenizer, pairs)

    logger.info("Computing head sensitivity…")
    sensitivity = analyzer.head_sensitivity(model, tokenizer, pairs)

    # causal trace on a single representative pair
    logger.info("Running activation patching on one pair…")
    causal = analyzer.activation_patch(model, tokenizer, pairs[0][0], pairs[0][1])

    analyzer.save_summary(logit_df, sensitivity, causal)
    return {"logit_lens_df": logit_df, "head_sensitivity": sensitivity, "causal_shift": causal}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Mechanistic interpretability for dialect bias")
    p.add_argument("--pairs_path", required=True, type=Path)
    p.add_argument("--model_id", required=True, type=str)
    p.add_argument("--results_dir", type=Path, default=Path("results"))
    p.add_argument("--subsample", type=int, default=50)
    p.add_argument("--hf_token", type=str, default=None)
    p.add_argument("--random_state", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    args = _parse_args()
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from utils.models import load_model_and_tokenizer
    from utils.data import load_pairs

    model, tokenizer, _ = load_model_and_tokenizer(args.model_id, args.hf_token)
    pairs_df = load_pairs(args.pairs_path)
    run_mechanistic_analysis(
        model=model,
        tokenizer=tokenizer,
        pairs_df=pairs_df,
        results_dir=args.results_dir,
        subsample=args.subsample,
        random_state=args.random_state,
    )
