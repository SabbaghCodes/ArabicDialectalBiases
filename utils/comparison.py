# Compare all available models: heatmaps (one per model), difference maps, centrality bar

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from . import config
from .analysis import build_similarity_matrix
from .viz import plot_heatmap

try:
    import seaborn as sns
except ImportError:
    sns = None


def run_comparison(data_dir=None, model_paths=None):
    data_dir = Path(data_dir or config.get_data_dir())
    if model_paths is None:
        model_paths = [(label, data_dir / fn) for label, fn in config.DEFAULT_MODEL_PATHS]
    available = [(label, path) for label, path in model_paths if path.exists()]
    if not available:
        print("No similarity files found.")
        return
    labels = [l for l, _ in available]
    sim_dfs = [pd.read_csv(p) for _, p in available]
    dialect_series = [df["dialect_src"] for df in sim_dfs] + [df["dialect_tgt"] for df in sim_dfs]
    all_dialects = sorted(pd.unique(pd.concat(dialect_series, ignore_index=True)))
    S_list = [build_similarity_matrix(df, all_dialects) for df in sim_dfs]

    # One figure per model (separate heatmaps)
    for S, label in zip(S_list, labels):
        fig, ax = plt.subplots(1, 1, figsize=(10, 8))
        if sns:
            sns.heatmap(S, xticklabels=all_dialects, yticklabels=all_dialects, cmap="viridis", ax=ax)
        else:
            ax.imshow(S)
            ax.set_xticks(range(len(all_dialects)))
            ax.set_xticklabels(all_dialects, rotation=90)
            ax.set_yticks(range(len(all_dialects)))
            ax.set_yticklabels(all_dialects)
        ax.set_title(label)
        ax.invert_xaxis()
        ax.invert_yaxis()
        plt.tight_layout()
        plt.show()

    # Pairwise difference heatmaps
    from itertools import combinations
    for i, j in combinations(range(len(S_list)), 2):
        diff = S_list[i] - S_list[j]
        fig, ax = plt.subplots(1, 1, figsize=(10, 8))
        if sns:
            sns.heatmap(diff, xticklabels=all_dialects, yticklabels=all_dialects, cmap="RdBu_r", center=0, ax=ax)
        else:
            ax.imshow(diff, cmap="RdBu_r")
        ax.set_title(f"{labels[i]} minus {labels[j]}")
        ax.invert_xaxis()
        ax.invert_yaxis()
        plt.tight_layout()
        plt.show()

    # Centrality comparison bar
    off = ~np.eye(len(all_dialects), dtype=bool)
    comp = pd.DataFrame({"dialect": all_dialects})
    for label, S in zip(labels, S_list):
        comp[label] = np.nanmean(np.where(off, S, np.nan), axis=1)
    comp = comp.sort_values(labels[0], ascending=False).reset_index(drop=True)
    print(comp.head(10))
    return comp
