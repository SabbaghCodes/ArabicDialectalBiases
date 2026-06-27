"""
MADAR dialect fairness: load data, models, compute embeddings and similarities, analyze and visualize.
"""

from . import config
from .config import PROJECT_ROOT
from .data import load_pairs
from .models import load_model_and_tokenizer, load_tokenizer_only
from .embeddings import encode_sentences, get_token_embeddings, get_next_token_probs, get_layer_hidden_states
from .similarity import compute_embeddings_and_similarities, build_unique_records
from .analysis import build_similarity_matrix, compute_dialect_metrics
from .viz import (
    plot_heatmap,
    plot_centrality_bar,
    plot_dispersion_bar,
    plot_sim_to_msa_bar,
    plot_dendrogram,
    plot_entropy_profile,
    plot_attention_consistency_bar,
    plot_attention_heatmap_pair,
    get_token_labels_for_heatmap,
    plot_embedding_tsne_umap,
    plot_attention_similarity_table,
)
from .attention import (
    get_attention_weights,
    attention_entropy_per_layer,
    get_texts_by_dialect_for_sentence,
)
from .attention_similarity import (
    offset_profile,
    attention_similarity_offset_js,
    attention_similarity_dtw,
    attention_similarity_ot,
    compare_attention_pair,
    compare_attention_full,
    compare_two_sentences_attention,
)
from .comparison import run_comparison
from .output_divergence import (
    js_divergence,
    top_k_overlap,
    spearman_rank_similarity,
    paired_output_metrics,
    flip_rate_same_meaning,
    confidence_gap as output_confidence_gap,
)
from .representation_similarity import cka, layerwise_cka_curve, compute_layerwise_invariance
from .geometry_bias import paired_umap_edge_lengths, silhouette_by_dialect, knn_neighborhood_overlap
from .fairness_metrics import dialect_disparity_index, flip_rate_from_paired_metrics, confidence_gap_from_paired_metrics
from .evaluations import run_minimal_suite, run_minimal_suite_with_plots, run_minimal_suite_save_plots, suite_to_row
from .viz import plot_invariance_curve, plot_paired_umap_edges, plot_distribution_shift
from .output_divergence import kl_divergence, jaccard_top_k, delta_prob_mass_shared_topk, layerwise_divergence
from .representation_similarity import procrustes_error, rsa_rdm, rsa_correlation
from .geometry_bias import dialect_clustering_index, mi_cluster_dialect, hubness_per_dialect
from .fairness_metrics import bias_directionality
from .token_alignment import ot_alignment_matrix, aligned_attention_similarity, dtw_token_features
from .causal_attribution import integrated_gradients_similarity, saliency_map_correlation, dialect_sensitivity_per_layer
from .composite_metrics import (
    layerwise_dialect_invariance_score,
    auic,
    divergence_onset_layer,
    semantic_neighborhood_stability,
    dialect_predictability_auc,
)

# ---- New analysis modules (Modules 1–9) ----
from .tokenization_fertility import FertilityAnalyzer, run_fertility_analysis
from .mechanistic_interpretability import MechanisticAnalyzer, run_mechanistic_analysis
from .downstream_task_eval import DownstreamEvaluator, run_downstream_eval
from .mitigation_comparison import MitigationComparison, RepresentationSurgeon, run_mitigation_comparison
from .data_provenance import ProvenanceAnalyzer, run_provenance_analysis
from .finetuning_ablation import AblationRunner, run_ablation_study
from .sociolinguistic_analysis import SociolinguisticAnalyzer, run_sociolinguistic_analysis
from .human_eval_protocol import HumanEvalProtocol, run_human_eval_protocol
from .benchmark_release import (
    evaluate_new_model,
    build_release_package,
    load_or_create_leaderboard,
    append_to_leaderboard,
    generate_leaderboard_html,
    generate_benchmark_card,
)

__all__ = [
    "PROJECT_ROOT",
    "config",
    "load_pairs",
    "load_model_and_tokenizer",
    "load_tokenizer_only",
    "encode_sentences",
    "get_token_embeddings",
    "compute_embeddings_and_similarities",
    "build_unique_records",
    "build_similarity_matrix",
    "compute_dialect_metrics",
    "plot_heatmap",
    "plot_centrality_bar",
    "plot_dispersion_bar",
    "plot_sim_to_msa_bar",
    "plot_dendrogram",
    "plot_entropy_profile",
    "plot_attention_consistency_bar",
    "plot_attention_heatmap_pair",
    "get_token_labels_for_heatmap",
    "plot_embedding_tsne_umap",
    "plot_attention_similarity_table",
    "get_attention_weights",
    "attention_entropy_per_layer",
    "get_texts_by_dialect_for_sentence",
    "offset_profile",
    "attention_similarity_offset_js",
    "attention_similarity_dtw",
    "attention_similarity_ot",
    "compare_attention_pair",
    "compare_attention_full",
    "compare_two_sentences_attention",
    "run_comparison",
    "get_next_token_probs",
    "get_layer_hidden_states",
    "js_divergence",
    "top_k_overlap",
    "spearman_rank_similarity",
    "paired_output_metrics",
    "flip_rate_same_meaning",
    "output_confidence_gap",
    "cka",
    "layerwise_cka_curve",
    "compute_layerwise_invariance",
    "paired_umap_edge_lengths",
    "silhouette_by_dialect",
    "knn_neighborhood_overlap",
    "dialect_disparity_index",
    "flip_rate_from_paired_metrics",
    "confidence_gap_from_paired_metrics",
    "run_minimal_suite",
    "run_minimal_suite_with_plots",
    "run_minimal_suite_save_plots",
    "suite_to_row",
    "plot_invariance_curve",
    "plot_paired_umap_edges",
    "plot_distribution_shift",
    "kl_divergence",
    "jaccard_top_k",
    "delta_prob_mass_shared_topk",
    "layerwise_divergence",
    "procrustes_error",
    "rsa_rdm",
    "rsa_correlation",
    "dialect_clustering_index",
    "mi_cluster_dialect",
    "hubness_per_dialect",
    "bias_directionality",
    "ot_alignment_matrix",
    "aligned_attention_similarity",
    "dtw_token_features",
    "integrated_gradients_similarity",
    "saliency_map_correlation",
    "dialect_sensitivity_per_layer",
    "layerwise_dialect_invariance_score",
    "auic",
    "divergence_onset_layer",
    "semantic_neighborhood_stability",
    "dialect_predictability_auc",
    # Module 1
    "FertilityAnalyzer",
    "run_fertility_analysis",
    # Module 2
    "MechanisticAnalyzer",
    "run_mechanistic_analysis",
    # Module 3
    "DownstreamEvaluator",
    "run_downstream_eval",
    # Module 4
    "MitigationComparison",
    "RepresentationSurgeon",
    "run_mitigation_comparison",
    # Module 5
    "ProvenanceAnalyzer",
    "run_provenance_analysis",
    # Module 6
    "AblationRunner",
    "run_ablation_study",
    # Module 7
    "SociolinguisticAnalyzer",
    "run_sociolinguistic_analysis",
    # Module 8
    "HumanEvalProtocol",
    "run_human_eval_protocol",
    # Module 9
    "evaluate_new_model",
    "build_release_package",
    "load_or_create_leaderboard",
    "append_to_leaderboard",
    "generate_leaderboard_html",
    "generate_benchmark_card",
]
