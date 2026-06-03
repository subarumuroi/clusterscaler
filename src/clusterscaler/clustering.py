"""Hierarchical clustering of compounds based on a distance matrix.

Stage 3 of the clustering pipeline.  Wraps ``scipy.cluster.hierarchy``
with explicit, plot-free APIs.  Visualisation (dendrograms, elbow plots)
lives in :mod:`clusterscaler.plotting` — these analysis functions never
call ``plt.show()``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform


@dataclass(frozen=True)
class MergeEvent:
    """One step in the hierarchical clustering merge history."""
    step: int
    left: List[str]      # compounds in the left subcluster (before merge)
    right: List[str]     # compounds in the right subcluster
    merged: List[str]    # union of left + right
    distance: float      # linkage distance at which this merge occurred
    n_members: int       # len(merged)


def hierarchical_cluster(
    distance_matrix: np.ndarray,
    method: str = "average",
) -> np.ndarray:
    """Run hierarchical agglomerative clustering on a distance matrix.

    Parameters
    ----------
    distance_matrix
        Symmetric ``(n, n)`` matrix with zeros on the diagonal.
    method
        scipy linkage method — ``'average'`` (default), ``'single'``,
        ``'complete'``, ``'ward'`` (Ward requires Euclidean distances; the
        rest don't).

    Returns
    -------
    Z : np.ndarray
        scipy linkage matrix, shape ``(n - 1, 4)``.  See
        ``scipy.cluster.hierarchy.linkage`` for column semantics.
    """
    D = np.asarray(distance_matrix, dtype=float)
    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ValueError(f"distance_matrix must be square 2D; got shape {D.shape}")
    if not np.allclose(D, D.T, atol=1e-12):
        raise ValueError("distance_matrix must be symmetric.")
    if np.any(np.diag(D) > 1e-12):
        raise ValueError("distance_matrix must have zeros on the diagonal.")

    condensed = squareform(D, checks=False)
    return linkage(condensed, method=method)


def merge_events(Z: np.ndarray, names: List[str]) -> List[MergeEvent]:
    """Convert a linkage matrix into an ordered list of merge events.

    Each event records which subclusters were merged, the resulting union,
    and the linkage distance at which the merge occurred.  Sorted by
    increasing distance (the order in which scipy emitted them).

    Useful for inspection, plotting (elbow plot), and as input to the
    threshold-based assignment step.
    """
    if Z.ndim != 2 or Z.shape[1] != 4:
        raise ValueError(f"Z must be shape (k, 4); got {Z.shape}")

    n = len(names)
    if Z.shape[0] != n - 1:
        raise ValueError(
            f"Z has {Z.shape[0]} merges but {n} names "
            f"implies {n - 1} merges."
        )

    # Cluster index → list of member compound names.  Indices 0..n-1 are
    # singletons; indices n..n+k start as we merge.
    clusters: dict = {i: [names[i]] for i in range(n)}

    events: List[MergeEvent] = []
    for step, (idx1, idx2, dist, _count) in enumerate(Z):
        i1, i2 = int(idx1), int(idx2)
        left = clusters[i1]
        right = clusters[i2]
        merged = left + right
        clusters[n + step] = merged
        events.append(MergeEvent(
            step=step + 1,
            left=list(left),
            right=list(right),
            merged=list(merged),
            distance=float(dist),
            n_members=len(merged),
        ))
    return events
