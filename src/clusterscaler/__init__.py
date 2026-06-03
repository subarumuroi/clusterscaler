"""clusterscaler — alpha-cluster scaling for ratio-preserving compound design.

Public API
----------
Core
    :class:`ClusterScaler`               alpha ↔ concentration translator
    :func:`recommend_space`              heuristic for log10 vs linear

Pipeline
    :func:`compute_compound_stats`       per-compound min/max/median/mean
    :func:`expand_bounds` / :func:`expand_all_bounds`
    :func:`compute_log_ratio_distance_matrix`
    :func:`hierarchical_cluster` / :func:`merge_events`
    :func:`assign_clusters`              threshold-based cluster assignment
    :func:`lhs_alpha_samples` / :func:`decode_alpha_samples`
    :func:`save_setup` / :func:`load_setup`

Dataclasses
    :class:`CompoundStats`, :class:`MergeEvent`, :class:`ClusterAssignment`

Optional submodule
    ``clusterscaler.plotting`` — opt-in matplotlib visualisations.
"""

from .scaler import ClusterScaler, recommend_space
from .stats import (
    CompoundStats,
    compute_compound_stats,
    expand_bounds,
    expand_all_bounds,
)
from .distance import compute_log_ratio_distance_matrix
from .clustering import MergeEvent, hierarchical_cluster, merge_events
from .assignment import ClusterAssignment, assign_clusters
from .sampling import lhs_alpha_samples, decode_alpha_samples
from .io import save_setup, load_setup
from .migration import (
    migrate_alpha_from_legacy,
    migrate_alphas_from_legacy,
    migrate_alpha_to_legacy,
)

__version__ = "0.1.0"

__all__ = [
    # core
    "ClusterScaler",
    "recommend_space",
    # stats
    "CompoundStats",
    "compute_compound_stats",
    "expand_bounds",
    "expand_all_bounds",
    # distance
    "compute_log_ratio_distance_matrix",
    # clustering
    "MergeEvent",
    "hierarchical_cluster",
    "merge_events",
    # assignment
    "ClusterAssignment",
    "assign_clusters",
    # sampling
    "lhs_alpha_samples",
    "decode_alpha_samples",
    # io
    "save_setup",
    "load_setup",
    # migration (legacy alpha convention)
    "migrate_alpha_from_legacy",
    "migrate_alphas_from_legacy",
    "migrate_alpha_to_legacy",
]
