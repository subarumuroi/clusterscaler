"""Threshold-based cluster assignment from a linkage matrix.

Stage 4 of the pipeline.  Cuts the dendrogram at a chosen linkage-distance
threshold to assign each compound to a cluster, then builds the named
cluster registry used downstream by samplers, IO, and the BO setup.

Compounds that end up as singletons under the threshold are returned as
*individual* compounds, not as 1-member clusters — they typically become
their own BO dimensions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
from scipy.cluster.hierarchy import fcluster


@dataclass(frozen=True)
class ClusterAssignment:
    """Result of cutting a dendrogram at a distance threshold.

    Attributes
    ----------
    clusters
        ``{cluster_name: [compounds]}`` — multi-compound clusters only.
        Naming: clusters are sorted by their compound lists lexicographically
        then named ``f"{prefix}{i + 1}"``, matching the upstream Yarrowia
        convention.
    individuals
        Compounds that did not end up in any multi-compound cluster, sorted
        alphabetically.  Typically each becomes its own BO dimension.
    threshold
        The linkage-distance threshold used to produce this assignment.
    prefix
        The prefix used for cluster names.
    """
    clusters: Dict[str, List[str]] = field(default_factory=dict)
    individuals: List[str] = field(default_factory=list)
    threshold: float = 0.0
    prefix: str = "cluster_"

    @property
    def dimensions(self) -> List[str]:
        """All BO dimension names — cluster names plus individual compounds.

        Order: clusters in their naming order, then individuals alphabetically.
        """
        return list(self.clusters.keys()) + list(self.individuals)


def assign_clusters(
    Z: np.ndarray,
    names: List[str],
    threshold: float,
    prefix: str = "cluster_",
) -> ClusterAssignment:
    """Cut a linkage matrix at ``threshold`` and produce named cluster groups.

    Parameters
    ----------
    Z
        Linkage matrix from :func:`clusterscaler.clustering.hierarchical_cluster`.
    names
        Compound names in the same order used to compute the distance matrix
        (row/column order of the matrix passed to ``hierarchical_cluster``).
    threshold
        Linkage-distance threshold.  Two compounds are placed in the same
        cluster iff their linkage-tree merge distance is ``<= threshold``.
    prefix
        Prefix for generated cluster names (default ``"cluster_"``, so the
        first cluster is named ``"cluster_1"``).

    Returns
    -------
    ClusterAssignment
    """
    if len(names) < 2:
        raise ValueError("Need at least 2 compounds to assign clusters.")

    # fcluster returns an array of cluster IDs (1-indexed) per input.
    raw_ids = fcluster(Z, t=threshold, criterion="distance")

    # Group compounds by raw cluster ID
    by_id: Dict[int, List[str]] = {}
    for name, cid in zip(names, raw_ids):
        by_id.setdefault(int(cid), []).append(name)

    # Sort each group's members alphabetically (so cluster comparisons are
    # order-independent), then separate singletons.
    multi = [sorted(members) for members in by_id.values() if len(members) > 1]
    singles = sorted(
        [members[0] for members in by_id.values() if len(members) == 1]
    )

    # Order multi-clusters by their compound lists lexicographically,
    # then assign names with the prefix.
    multi.sort()
    named = {f"{prefix}{i + 1}": members for i, members in enumerate(multi)}

    return ClusterAssignment(
        clusters=named,
        individuals=singles,
        threshold=float(threshold),
        prefix=prefix,
    )
