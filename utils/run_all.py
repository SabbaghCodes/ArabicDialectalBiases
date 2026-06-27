"""
Master pipeline: runs all 9 analysis modules in dependency order.

Usage::

    python run_all.py --config configs/full_pipeline.yaml

Dependency order: 1 → 5 → 7 → 2 → 3 → 4 → 6 → 8 → 9
  (provenance before sociolinguistic; mechanistic before mitigation)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Reproducibility seeding
# ---------------------------------------------------------------------------

def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_config(config_path: Path) -> Dict:
    """
    Load YAML pipeline configuration.

    Parameters
    ----------
    config_path : Path

    Returns
    -------
    dict
        Parsed configuration.
    """
    try:
        import yaml
        with open(config_path) as f:
            return yaml.safe_load(f)
    except ImportError:
        import json as _json
        with open(config_path) as f:
            return _json.load(f)


def _default_config() -> Dict:
    return {
        "pairs_path": "data/MADAR/dialect_pairs.csv",
        "results_dir": "results",
        "model_ids": ["humain-ai/ALLaM-7B-Instruct-preview"],
        "hf_token": None,
        "random_state": 42,
        "subsample": 500,
        "modules": [1, 2, 3, 4, 5, 6, 7, 8, 9],
        "adapter_path": "checkpoints/allam_contrastive_finetuned",
        "lora_base_model_id": "humain-ai/ALLaM-7B-Instruct-preview",
        "n_human_eval_cases": 50,
        "ablation_single_variable": True,
        "fertility_divergence_csv": "eval_results/new/metrics_table.csv",
        "existing_metrics_csvs": ["eval_results/new/metrics_table.csv"],
    }


# ---------------------------------------------------------------------------
# Environment metadata
# ---------------------------------------------------------------------------

def _collect_env_info() -> Dict:
    info: Dict = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_node": os.environ.get("SLURMD_NODENAME"),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    try:
        import torch
        info["torch_version"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["cuda_device"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    try:
        import transformers
        info["transformers_version"] = transformers.__version__
    except ImportError:
        pass
    return info


# ---------------------------------------------------------------------------
# Master orchestrator
# ---------------------------------------------------------------------------

def run_pipeline(cfg: Dict) -> Dict:
    """
    Execute the full analysis pipeline according to cfg['modules'].

    Parameters
    ----------
    cfg : dict
        Pipeline configuration (see _default_config for keys).

    Returns
    -------
    dict
        Master summary aggregating all module outputs.
    """
    results_dir = Path(cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    _seed_everything(cfg.get("random_state", 42))
    env_info = _collect_env_info()
    logger.info("Environment: %s", json.dumps(env_info, indent=2))

    modules_to_run: List[int] = cfg.get("modules", list(range(1, 10)))
    pairs_path = Path(cfg["pairs_path"])
    hf_token: Optional[str] = cfg.get("hf_token") or os.environ.get("HF_TOKEN")
    random_state: int = cfg.get("random_state", 42)
    subsample: int = cfg.get("subsample", 500)
    primary_model_id: str = cfg["model_ids"][0]

    # Add experiments directory to sys.path
    experiments_dir = Path(__file__).resolve().parent.parent
    if str(experiments_dir) not in sys.path:
        sys.path.insert(0, str(experiments_dir))

    master_summary: Dict = {"env": env_info, "modules": {}}
    _t0 = time.time()

    # ------------------------------------------------------------------
    # Module 1: Tokenisation Fertility
    # ------------------------------------------------------------------
    if 1 in modules_to_run:
        logger.info("=" * 60)
        logger.info("MODULE 1: Tokenisation Fertility")
        t = time.time()
        try:
            from utils.tokenization_fertility import run_fertility_analysis
            div_csv = cfg.get("fertility_divergence_csv")
            agg_df = run_fertility_analysis(
                pairs_path=pairs_path,
                model_ids=cfg["model_ids"],
                results_dir=results_dir,
                divergence_csv=Path(div_csv) if div_csv else None,
                subsample=cfg.get("fertility_subsample", 1000),
                hf_token=hf_token,
                random_state=random_state,
            )
            master_summary["modules"]["1_fertility"] = {
                "status": "ok",
                "n_rows": len(agg_df),
                "elapsed_s": round(time.time() - t, 1),
            }
        except Exception as exc:
            logger.error("Module 1 failed: %s", exc, exc_info=True)
            master_summary["modules"]["1_fertility"] = {"status": "error", "error": str(exc)}

    # ------------------------------------------------------------------
    # Module 5: Data Provenance  (before 7)
    # ------------------------------------------------------------------
    provenance_freq: Optional[Dict] = None
    if 5 in modules_to_run:
        logger.info("=" * 60)
        logger.info("MODULE 5: Data Provenance")
        t = time.time()
        try:
            from utils.data_provenance import run_provenance_analysis, load_proxy_corpus
            import pandas as pd
            bias_csv = cfg.get("bias_csv") or cfg.get("fertility_divergence_csv")
            if bias_csv and Path(bias_csv).exists():
                bias_df = pd.read_csv(bias_csv)
                corpus = load_proxy_corpus(
                    cfg.get("corpus_source", "c4"),
                    n_samples=cfg.get("corpus_n_samples", 5000),
                    random_state=random_state,
                    pairs_path_fallback=pairs_path,
                )
                prov = run_provenance_analysis(
                    corpus_sample=corpus,
                    bias_df=bias_df,
                    results_dir=results_dir,
                    identifier=cfg.get("dialect_identifier", "glotlid"),
                    pairs_path=pairs_path,
                    sim_csv=Path(p) if (p := cfg.get("provenance_sim_csv")) else None,
                    model_ids=cfg.get("model_ids"),
                    madar_corpus_samples=cfg.get("corpus_n_samples", 5000),
                    random_state=random_state,
                )
                provenance_freq = prov["freq_dict"]
                master_summary["modules"]["5_provenance"] = {"status": "ok", "n_dialects": len(provenance_freq), "elapsed_s": round(time.time() - t, 1)}
            else:
                logger.warning("bias_csv not found; skipping Module 5.")
        except Exception as exc:
            logger.error("Module 5 failed: %s", exc, exc_info=True)
            master_summary["modules"]["5_provenance"] = {"status": "error", "error": str(exc)}

    # ------------------------------------------------------------------
    # Module 7: Sociolinguistic Analysis  (uses provenance)
    # ------------------------------------------------------------------
    if 7 in modules_to_run:
        logger.info("=" * 60)
        logger.info("MODULE 7: Sociolinguistic Analysis")
        t = time.time()
        try:
            from utils.sociolinguistic_analysis import run_sociolinguistic_analysis
            import pandas as pd
            bias_csv = cfg.get("bias_csv") or cfg.get("fertility_divergence_csv")
            if bias_csv and Path(bias_csv).exists():
                bias_df = pd.read_csv(bias_csv)
                _soc_sim = cfg.get("sociolinguistic_sim_csv") or cfg.get("provenance_sim_csv")
                _pairs = cfg.get("pairs_path")
                soc = run_sociolinguistic_analysis(
                    bias_df=bias_df,
                    results_dir=results_dir,
                    prestige_source=cfg.get("prestige_source", "default"),
                    pairs_path=Path(_pairs) if _pairs else None,
                    sim_csv=Path(_soc_sim) if _soc_sim else None,
                    model_ids=cfg.get("model_ids") or [],
                )
                master_summary["modules"]["7_sociolinguistic"] = {"status": "ok", "n_dialects": len(soc["prestige"]), "elapsed_s": round(time.time() - t, 1)}
            else:
                logger.warning("bias_csv not found; skipping Module 7.")
        except Exception as exc:
            logger.error("Module 7 failed: %s", exc, exc_info=True)
            master_summary["modules"]["7_sociolinguistic"] = {"status": "error", "error": str(exc)}

    # ------------------------------------------------------------------
    # Load primary model (shared by modules 2, 3, 4, 8)
    # ------------------------------------------------------------------
    primary_model = None
    primary_tokenizer = None
    if any(m in modules_to_run for m in [2, 3, 4, 8]):
        logger.info("Loading primary model: %s", primary_model_id)
        try:
            from utils.models import load_model_and_tokenizer
            primary_model, primary_tokenizer, _ = load_model_and_tokenizer(primary_model_id, hf_token)
        except Exception as exc:
            logger.error("Failed to load primary model: %s", exc, exc_info=True)

    # ------------------------------------------------------------------
    # Module 2: Mechanistic Interpretability  (before mitigation)
    # ------------------------------------------------------------------
    if 2 in modules_to_run and primary_model is not None:
        logger.info("=" * 60)
        logger.info("MODULE 2: Mechanistic Interpretability")
        t = time.time()
        try:
            from utils.mechanistic_interpretability import run_mechanistic_analysis
            from utils.data import load_pairs
            pairs_df = load_pairs(pairs_path)
            mech = run_mechanistic_analysis(
                model=primary_model,
                tokenizer=primary_tokenizer,
                pairs_df=pairs_df,
                results_dir=results_dir,
                subsample=cfg.get("mech_subsample", 30),
                random_state=random_state,
            )
            master_summary["modules"]["2_mechanistic"] = {"status": "ok", "elapsed_s": round(time.time() - t, 1)}
        except Exception as exc:
            logger.error("Module 2 failed: %s", exc, exc_info=True)
            master_summary["modules"]["2_mechanistic"] = {"status": "error", "error": str(exc)}

    # ------------------------------------------------------------------
    # Module 3: Downstream Task Evaluation
    # ------------------------------------------------------------------
    if 3 in modules_to_run and primary_model is not None:
        logger.info("=" * 60)
        logger.info("MODULE 3: Downstream Task Evaluation")
        t = time.time()
        try:
            import pandas as pd
            from utils.downstream_task_eval import run_downstream_eval
            sentiment_df = pd.read_csv(cfg["sentiment_csv"]) if cfg.get("sentiment_csv") and Path(cfg["sentiment_csv"]).exists() else None
            qa_df = pd.read_csv(cfg["qa_csv"]) if cfg.get("qa_csv") and Path(cfg["qa_csv"]).exists() else None
            summary_df = pd.read_csv(cfg["summary_csv"]) if cfg.get("summary_csv") and Path(cfg["summary_csv"]).exists() else None
            downstream = run_downstream_eval(primary_model, primary_tokenizer, sentiment_df, qa_df, summary_df, results_dir)
            master_summary["modules"]["3_downstream"] = {"status": "ok", "cfi": downstream.get("cfi", 0.0), "elapsed_s": round(time.time() - t, 1)}
        except Exception as exc:
            logger.error("Module 3 failed: %s", exc, exc_info=True)
            master_summary["modules"]["3_downstream"] = {"status": "error", "error": str(exc)}

    # ------------------------------------------------------------------
    # Module 4: Mitigation Comparison
    # ------------------------------------------------------------------
    if 4 in modules_to_run and primary_model is not None:
        logger.info("=" * 60)
        logger.info("MODULE 4: Mitigation Comparison")
        t = time.time()
        try:
            from utils.data import load_pairs
            from utils.evaluations import run_minimal_suite
            from utils.mitigation_comparison import run_mitigation_comparison
            pairs_df = load_pairs(pairs_path)
            adapter_path = Path(cfg["adapter_path"]) if cfg.get("adapter_path") else None
            mit = run_mitigation_comparison(
                model=primary_model,
                tokenizer=primary_tokenizer,
                pairs_df=pairs_df,
                eval_suite_fn=run_minimal_suite,
                results_dir=results_dir,
                adapter_path=adapter_path,
                base_model_id=cfg.get("lora_base_model_id", primary_model_id),
                hf_token=hf_token,
                subsample=subsample,
                random_state=random_state,
            )
            master_summary["modules"]["4_mitigation"] = {"status": "ok", "n_strategies": len(mit["strategies"]), "elapsed_s": round(time.time() - t, 1)}
        except Exception as exc:
            logger.error("Module 4 failed: %s", exc, exc_info=True)
            master_summary["modules"]["4_mitigation"] = {"status": "error", "error": str(exc)}

    # Free primary model memory before ablation
    if primary_model is not None:
        try:
            import torch
            del primary_model, primary_tokenizer
            torch.cuda.empty_cache()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Module 6: Fine-tuning Ablation
    # ------------------------------------------------------------------
    if 6 in modules_to_run:
        logger.info("=" * 60)
        logger.info("MODULE 6: Fine-tuning Ablation")
        t = time.time()
        try:
            from utils.evaluations import run_minimal_suite
            from utils.finetuning_ablation import run_ablation_study
            ablation_df = run_ablation_study(
                base_model_id=cfg.get("lora_base_model_id", primary_model_id),
                pairs_path=pairs_path,
                eval_suite_fn=run_minimal_suite,
                results_dir=results_dir,
                single_variable=cfg.get("ablation_single_variable", True),
                hf_token=hf_token,
            )
            master_summary["modules"]["6_ablation"] = {"status": "ok", "n_runs": len(ablation_df), "elapsed_s": round(time.time() - t, 1)}
        except Exception as exc:
            logger.error("Module 6 failed: %s", exc, exc_info=True)
            master_summary["modules"]["6_ablation"] = {"status": "error", "error": str(exc)}

    # ------------------------------------------------------------------
    # Module 8: Human Evaluation Protocol
    # ------------------------------------------------------------------
    if 8 in modules_to_run:
        logger.info("=" * 60)
        logger.info("MODULE 8: Human Evaluation Protocol")
        t = time.time()
        try:
            import pandas as pd
            from utils.data import load_pairs
            from utils.human_eval_protocol import run_human_eval_protocol
            pairs_df = load_pairs(pairs_path)
            human = run_human_eval_protocol(
                pairs_df=pairs_df,
                results_dir=results_dir,
                n_cases=cfg.get("n_human_eval_cases", 50),
                random_state=random_state,
            )
            master_summary["modules"]["8_human_eval"] = {"status": "ok", "n_cases": len(human["sampled_cases"]), "elapsed_s": round(time.time() - t, 1)}
        except Exception as exc:
            logger.error("Module 8 failed: %s", exc, exc_info=True)
            master_summary["modules"]["8_human_eval"] = {"status": "error", "error": str(exc)}

    # ------------------------------------------------------------------
    # Module 9: Benchmark Release
    # ------------------------------------------------------------------
    if 9 in modules_to_run:
        logger.info("=" * 60)
        logger.info("MODULE 9: Benchmark Release Package")
        t = time.time()
        try:
            from utils.benchmark_release import build_release_package
            existing = [Path(p) for p in (cfg.get("existing_metrics_csvs") or []) if Path(p).exists()]
            leaderboard = build_release_package(results_dir, existing_metrics_csvs=existing)
            master_summary["modules"]["9_release"] = {"status": "ok", "n_models": len(leaderboard), "elapsed_s": round(time.time() - t, 1)}
        except Exception as exc:
            logger.error("Module 9 failed: %s", exc, exc_info=True)
            master_summary["modules"]["9_release"] = {"status": "error", "error": str(exc)}

    # ------------------------------------------------------------------
    # Master summary
    # ------------------------------------------------------------------
    master_summary["total_elapsed_s"] = round(time.time() - _t0, 1)
    summary_path = results_dir / "master_summary.json"
    with open(summary_path, "w") as f:
        json.dump(master_summary, f, indent=2, default=str)
    logger.info("=" * 60)
    logger.info("Pipeline complete in %.0fs. Summary: %s", master_summary["total_elapsed_s"], summary_path)
    return master_summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="MADAR Dialectal Arabic Fairness — master pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", type=Path, default=None, help="YAML/JSON config file")
    p.add_argument("--pairs_path", type=Path, default=None)
    p.add_argument("--model_ids", nargs="+", default=None)
    p.add_argument("--results_dir", type=Path, default=None)
    p.add_argument("--modules", nargs="+", type=int, default=None, help="Module numbers to run (1–9)")
    p.add_argument("--hf_token", type=str, default=None)
    p.add_argument("--subsample", type=int, default=None)
    p.add_argument("--random_state", type=int, default=None)
    return p.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
        ],
    )
    args = _parse_args()

    if args.config and Path(args.config).exists():
        cfg = load_config(args.config)
    else:
        cfg = _default_config()
        logger.info("No config file provided; using defaults.")

    # CLI args override config
    if args.pairs_path:
        cfg["pairs_path"] = str(args.pairs_path)
    if args.model_ids:
        cfg["model_ids"] = args.model_ids
    if args.results_dir:
        cfg["results_dir"] = str(args.results_dir)
    if args.modules:
        cfg["modules"] = args.modules
    if args.hf_token:
        cfg["hf_token"] = args.hf_token
    if args.subsample:
        cfg["subsample"] = args.subsample
    if args.random_state:
        cfg["random_state"] = args.random_state

    run_pipeline(cfg)
