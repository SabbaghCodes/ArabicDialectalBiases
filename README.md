# ArabicDialectalBiases

Tooling to measure and analyze dialectal biases in Arabic language models, built around the
**MADAR** parallel dialect corpus. The repository bundles a reusable analysis package
(`utils/`) together with two end-to-end notebooks for contrastive fine-tuning and
similarity-matrix analysis.

## Contents

```
ArabicDialectalBiases/
├── utils/                              # Analysis package (data, models, metrics, viz, pipeline)
├── contrastive_finetune_and_eval.ipynb # Contrastive LoRA fine-tuning + evaluation across models
├── finetuned_similarity_matrices.ipynb # Build dialect similarity matrices from fine-tuned models
├── requirements.txt
└── .gitignore
```

The `utils` package exposes embedding/similarity computation, output-divergence and
representation-similarity metrics, geometry- and fairness-based bias measures, attention
analysis, and a master pipeline (`utils/run_all.py`) that orchestrates nine analysis modules.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Some backends are optional and imported lazily (optimal transport, DTW, BERTScore, dialect
identifiers, the Ministral tokenizer, YAML configs). Uncomment the relevant lines in
`requirements.txt` if you need them.

## Authentication and caching

Models are loaded from the Hugging Face Hub. **No tokens are committed** — provide your own
via environment variables before launching Jupyter:

```bash
export HF_TOKEN=hf_xxx        # required only for gated models
export HF_HOME=/path/to/cache # optional; defaults to ~/.cache/huggingface
```

The notebooks read the token with `os.environ.get("HF_TOKEN")` and never hardcode it.

## Running the notebooks

Launch Jupyter **from this folder** (the directory containing this README and the `utils`
package) so that `from utils import ...` resolves:

```bash
jupyter lab   # or: jupyter notebook
```

1. `contrastive_finetune_and_eval.ipynb` — select a `MODEL_ID`, fine-tune a contrastive LoRA
   adapter on MADAR dialect pairs, then evaluate dialect similarity/divergence.
2. `finetuned_similarity_matrices.ipynb` — load base or fine-tuned models and emit per-model
   dialect similarity matrices and heatmaps.

## Data

Everything is self-contained inside this `ArabicDialectalBiases/` folder. `utils/config.py`
sets `PROJECT_ROOT` to this folder, so the package reads and writes data relative to it:

```
ArabicDialectalBiases/
├── data/MADAR/dialect_pairs.csv   # input dialect pairs (you provide this)
├── checkpoints/                   # fine-tuned LoRA adapters (created by the notebooks)
└── eval_results/                  # similarity matrices, metrics, plots (created by the notebooks)
```

The MADAR dialect-pair CSVs are **not** included. Place your `dialect_pairs.csv` at
`ArabicDialectalBiases/data/MADAR/dialect_pairs.csv`. To point at data stored elsewhere, edit
`PROJECT_ROOT` (or the `get_*` path helpers) in `utils/config.py`.

