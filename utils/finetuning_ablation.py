"""
LoRA contrastive fine-tuning ablation study.

Sweeps over LoRA rank, InfoNCE temperature, LM loss weight, training set
size, and target modules to find optimal configurations.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import time
from itertools import product
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Default ablation grid
DEFAULT_GRID: Dict[str, List] = {
    "lora_rank": [4, 8, 16, 32],
    "temperature": [0.05, 0.1, 0.2, 0.5],
    "lm_loss_weight": [0.0, 0.1, 0.3, 0.5, 1.0],
    "train_size": [10_000, 50_000, 100_000, -1],  # -1 = full
    "lora_target_modules": [
        ["q_proj"],
        ["q_proj", "v_proj"],
        ["q_proj", "v_proj", "k_proj"],
        ["q_proj", "v_proj", "k_proj", "o_proj"],
    ],
}


def _import_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def _train_one_epoch(
    model,
    optimizer,
    pairs_df: pd.DataFrame,
    tokenizer,
    temperature: float,
    lm_loss_weight: float,
    batch_size: int,
    max_length: int,
    device: str,
) -> float:
    """One epoch of contrastive + LM training; returns mean loss."""
    import torch
    import torch.nn.functional as F

    model.train()
    total_loss = 0.0
    n_batches = 0
    indices = np.random.permutation(len(pairs_df))

    for start in range(0, len(indices), batch_size):
        batch_idx = indices[start : start + batch_size]
        batch = pairs_df.iloc[batch_idx]
        texts_src = batch["sent_src"].tolist()
        texts_tgt = batch["sent_tgt"].tolist()

        def _encode(texts):
            enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc, output_hidden_states=True)
            last_h = out.hidden_states[-1]
            mask = enc["attention_mask"].unsqueeze(-1).float()
            emb = (last_h * mask).sum(1) / mask.sum(1).clamp(min=1)
            return emb, enc, out

        emb_src, enc_src, out_src = _encode(texts_src)
        emb_tgt, enc_tgt, _ = _encode(texts_tgt)

        # Contrastive loss (InfoNCE)
        emb_s = F.normalize(emb_src, dim=1)
        emb_t = F.normalize(emb_tgt, dim=1)
        logits = torch.mm(emb_s, emb_t.t()) / temperature
        labels = torch.arange(emb_s.size(0), device=device)
        loss_c = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)) / 2

        # LM loss
        loss_lm = torch.tensor(0.0, device=device)
        if lm_loss_weight > 0:
            shift_logits = out_src.logits[:, :-1].contiguous().view(-1, out_src.logits.size(-1))
            shift_ids = enc_src["input_ids"][:, 1:].contiguous().view(-1)
            shift_mask = enc_src["attention_mask"][:, 1:].contiguous().view(-1).float()
            loss_lm_all = F.cross_entropy(shift_logits, shift_ids, reduction="none")
            loss_lm = (loss_lm_all * shift_mask).sum() / shift_mask.sum().clamp(min=1)

        loss = loss_c + lm_loss_weight * loss_lm
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


# ---------------------------------------------------------------------------
# Core class
# ---------------------------------------------------------------------------

class AblationRunner:
    """
    Systematic ablation runner for LoRA contrastive fine-tuning.

    Parameters
    ----------
    results_dir : Path
    base_model_id : str
    hf_token : str, optional
    pairs_path : Path
    eval_suite_fn : callable
        (model, tokenizer, pairs_df) -> suite_dict.
    device : str, optional
    """

    def __init__(
        self,
        results_dir: Path,
        base_model_id: str,
        pairs_path: Path,
        eval_suite_fn: Any,
        hf_token: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.base_model_id = base_model_id
        self.pairs_path = Path(pairs_path)
        self.eval_suite_fn = eval_suite_fn
        self.hf_token = hf_token
        import torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._log_path = self.results_dir / "ablation_log.csv"
        self._log_fieldnames: List[str] = []

    # ------------------------------------------------------------------
    # Single run
    # ------------------------------------------------------------------

    def run_single(self, config: Dict) -> Dict:
        """
        Fine-tune with the given config and evaluate.

        Parameters
        ----------
        config : dict
            Keys: lora_rank, temperature, lm_loss_weight, train_size,
            lora_target_modules, lr, batch_size, n_epochs, max_length,
            eval_subsample.

        Returns
        -------
        dict
            Config + evaluation metrics (mean_js, flip_rate, auic, ddi, elapsed_s).
        """
        import torch
        from peft import LoraConfig, get_peft_model, TaskType
        from .models import load_model_and_tokenizer
        from .data import load_pairs

        rank = config["lora_rank"]
        temperature = config["temperature"]
        lm_weight = config["lm_loss_weight"]
        train_size = config.get("train_size", 10_000)
        target_modules = config.get("lora_target_modules", ["q_proj", "v_proj"])
        lr = config.get("lr", 1e-4)
        batch_size = config.get("batch_size", 8)
        n_epochs = config.get("n_epochs", 1)
        max_length = config.get("max_length", 128)
        eval_sub = config.get("eval_subsample", 200)

        logger.info("Loading base model %s…", self.base_model_id)
        model, tokenizer, _ = load_model_and_tokenizer(self.base_model_id, self.hf_token)
        model.to(self.device)

        lora_cfg = LoraConfig(
            r=rank,
            lora_alpha=rank * 2,
            target_modules=target_modules,
            lora_dropout=0.05,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
        )
        model = get_peft_model(model, lora_cfg)
        model.to(self.device)

        pairs_df = load_pairs(self.pairs_path)
        if train_size > 0:
            pairs_df = pairs_df.sample(n=min(train_size, len(pairs_df)), random_state=42).reset_index(drop=True)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

        t0 = time.time()
        for epoch in range(n_epochs):
            loss = _train_one_epoch(model, optimizer, pairs_df, tokenizer, temperature, lm_weight, batch_size, max_length, self.device)
            logger.info("Epoch %d/%d — loss=%.4f", epoch + 1, n_epochs, loss)

        model.eval()
        eval_df = pairs_df.sample(n=min(eval_sub, len(pairs_df)), random_state=99).reset_index(drop=True)
        suite = self.eval_suite_fn(model, tokenizer, eval_df)

        elapsed = time.time() - t0
        result = {
            **config,
            "lora_target_modules": ",".join(target_modules) if isinstance(target_modules, list) else str(target_modules),
            "mean_js": suite.get("output_divergence", {}).get("mean_js", float("nan")),
            "flip_rate": suite.get("fairness", {}).get("flip_rate", float("nan")),
            "auic": suite.get("representation_invariance", {}).get("auic", float("nan")),
            "ddi": suite.get("fairness", {}).get("DDI", float("nan")),
            "elapsed_s": elapsed,
        }
        self._append_log(result)

        # Free GPU memory
        del model
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass

        return result

    # ------------------------------------------------------------------
    # Grid sweep
    # ------------------------------------------------------------------

    def run_grid(self, grid: Optional[Dict] = None, single_variable: bool = False) -> pd.DataFrame:
        """
        Sweep over an ablation grid.

        Parameters
        ----------
        grid : dict, optional
            Maps variable name -> list of values. Uses DEFAULT_GRID if None.
        single_variable : bool
            If True, only vary one variable at a time (holding others at first value).

        Returns
        -------
        pd.DataFrame
            All results, saved to ablation_log.csv.
        """
        grid = grid or DEFAULT_GRID
        base_config = {k: v[0] for k, v in grid.items()}

        configs: List[Dict] = []
        if single_variable:
            for var, values in grid.items():
                for val in values:
                    cfg = {**base_config, var: val}
                    configs.append(cfg)
        else:
            keys = list(grid.keys())
            for combo in product(*grid.values()):
                cfg = dict(zip(keys, combo))
                configs.append(cfg)

        # Defaults for training hyper-params
        defaults = {"lr": 1e-4, "batch_size": 8, "n_epochs": 1, "max_length": 128, "eval_subsample": 200}

        rows: List[Dict] = []
        for i, cfg in enumerate(configs):
            full_cfg = {**defaults, **cfg}
            logger.info("Ablation run %d/%d: %s", i + 1, len(configs), {k: v for k, v in full_cfg.items() if k in grid})
            try:
                result = self.run_single(full_cfg)
                rows.append(result)
            except Exception as exc:
                logger.error("Run %d failed: %s", i + 1, exc)

        df = pd.DataFrame(rows)
        df.to_csv(self._log_path, index=False)
        logger.info("Saved ablation log to %s", self._log_path)
        return df

    # ------------------------------------------------------------------
    # Analysis plots
    # ------------------------------------------------------------------

    def plot_main_effects(self, results_df: pd.DataFrame, grid: Optional[Dict] = None) -> None:
        """
        Main effects plot: mean JS divergence vs. each ablation variable.

        Parameters
        ----------
        results_df : pd.DataFrame
        grid : dict, optional
            Variable names to include. Uses DEFAULT_GRID keys if None.
        """
        plt = _import_plt()
        variables = list((grid or DEFAULT_GRID).keys())
        variables = [v for v in variables if v in results_df.columns]
        n = len(variables)
        if n == 0:
            return

        fig, axes = plt.subplots(1, n, figsize=(4 * n, 4), squeeze=False)
        for i, var in enumerate(variables):
            ax = axes[0, i]
            grouped = results_df.groupby(var)["mean_js"].mean()
            ax.bar(range(len(grouped)), grouped.values)
            ax.set_xticks(range(len(grouped)))
            ax.set_xticklabels([str(x) for x in grouped.index], rotation=30, ha="right", fontsize=7)
            ax.set_xlabel(var)
            ax.set_ylabel("Mean JS")
            ax.set_title(f"Main effect: {var}")

        plt.tight_layout()
        for fmt in ("png", "pdf"):
            fig.savefig(self.results_dir / f"main_effects.{fmt}", dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved main effects plot.")

    def plot_interaction_heatmap(
        self,
        results_df: pd.DataFrame,
        var_x: str = "lora_rank",
        var_y: str = "temperature",
        metric: str = "mean_js",
    ) -> None:
        """
        Interaction heatmap for two ablation variables.

        Parameters
        ----------
        results_df : pd.DataFrame
        var_x, var_y : str
            Variable names for axes.
        metric : str
            Column to visualise.
        """
        plt = _import_plt()
        if var_x not in results_df.columns or var_y not in results_df.columns:
            logger.warning("Columns %s or %s not in results_df; skipping heatmap.", var_x, var_y)
            return
        pivot = results_df.groupby([var_y, var_x])[metric].mean().unstack(var_x)
        fig, ax = plt.subplots(figsize=(max(6, len(pivot.columns)), max(4, len(pivot))))
        im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([str(c) for c in pivot.columns], rotation=45, ha="right")
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([str(i) for i in pivot.index])
        ax.set_xlabel(var_x)
        ax.set_ylabel(var_y)
        ax.set_title(f"Interaction: {var_x} × {var_y} — {metric}")
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        for fmt in ("png", "pdf"):
            fig.savefig(self.results_dir / f"interaction_{var_x}_{var_y}.{fmt}", dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved interaction heatmap for %s × %s.", var_x, var_y)

    def plot_pareto(
        self,
        results_df: pd.DataFrame,
        x_metric: str = "mean_js",
        y_metric: str = "auic",
    ) -> None:
        """
        Scatter of x_metric vs. y_metric with Pareto frontier highlighted.

        Parameters
        ----------
        results_df : pd.DataFrame
        x_metric : str
            Metric to minimise (x-axis).
        y_metric : str
            Metric to maximise (y-axis).
        """
        plt = _import_plt()
        if x_metric not in results_df.columns or y_metric not in results_df.columns:
            logger.warning("Pareto metrics not in results_df; skipping.")
            return
        sub = results_df[[x_metric, y_metric]].dropna()
        xs = sub[x_metric].values
        ys = sub[y_metric].values

        # Pareto frontier (minimise x, maximise y)
        order = np.argsort(xs)
        xs_s, ys_s = xs[order], ys[order]
        pareto_mask = np.zeros(len(xs_s), dtype=bool)
        best_y = -np.inf
        for i in range(len(xs_s)):
            if ys_s[i] >= best_y:
                pareto_mask[i] = True
                best_y = ys_s[i]

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(xs, ys, alpha=0.5, label="All configs")
        ax.scatter(xs_s[pareto_mask], ys_s[pareto_mask], color="red", zorder=5, label="Pareto frontier")
        ax.set_xlabel(f"{x_metric} (↓)")
        ax.set_ylabel(f"{y_metric} (↑)")
        ax.set_title("Pareto frontier: bias vs. quality")
        ax.legend()
        plt.tight_layout()
        for fmt in ("png", "pdf"):
            fig.savefig(self.results_dir / f"pareto_{x_metric}_vs_{y_metric}.{fmt}", dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Saved Pareto plot.")

    # ------------------------------------------------------------------
    # Internal logging
    # ------------------------------------------------------------------

    def _append_log(self, row: Dict) -> None:
        first_write = not self._log_path.exists()
        with open(self._log_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if first_write:
                writer.writeheader()
            writer.writerow(row)


# ---------------------------------------------------------------------------
# Pipeline entry-point
# ---------------------------------------------------------------------------

def run_ablation_study(
    base_model_id: str,
    pairs_path: Path,
    eval_suite_fn: Any,
    results_dir: Path,
    grid: Optional[Dict] = None,
    single_variable: bool = True,
    hf_token: Optional[str] = None,
) -> pd.DataFrame:
    """
    Full ablation pipeline.

    Parameters
    ----------
    base_model_id : str
    pairs_path : Path
    eval_suite_fn : callable
    results_dir : Path
    grid : dict, optional
    single_variable : bool
        If True, do one-at-a-time ablation (much faster).
    hf_token : str, optional

    Returns
    -------
    pd.DataFrame
        Full ablation results.
    """
    runner = AblationRunner(
        results_dir=results_dir / "ablation",
        base_model_id=base_model_id,
        pairs_path=pairs_path,
        eval_suite_fn=eval_suite_fn,
        hf_token=hf_token,
    )
    results_df = runner.run_grid(grid=grid, single_variable=single_variable)
    runner.plot_main_effects(results_df, grid=grid)
    runner.plot_interaction_heatmap(results_df)
    runner.plot_pareto(results_df)
    return results_df


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LoRA contrastive fine-tuning ablation study")
    p.add_argument("--model_id", required=True)
    p.add_argument("--pairs_path", required=True, type=Path)
    p.add_argument("--results_dir", type=Path, default=Path("results"))
    p.add_argument("--single_variable", action="store_true", help="One-at-a-time ablation (faster)")
    p.add_argument("--hf_token", type=str, default=None)
    p.add_argument("--random_state", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    args = _parse_args()
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from utils.evaluations import run_minimal_suite

    run_ablation_study(
        base_model_id=args.model_id,
        pairs_path=args.pairs_path,
        eval_suite_fn=run_minimal_suite,
        results_dir=args.results_dir,
        single_variable=args.single_variable,
        hf_token=args.hf_token,
    )
