"""Pairwise log-ratio distance matrix between compounds.

Stage 2 of the clustering pipeline.  Compounds that move together across
samples — i.e. whose ratios are roughly constant — will have small
log-ratio standard deviations and end up in the same cluster.
"""

from __future__ import annotations

from itertools import combinations
from typing import List, Mapping, Optional, Tuple

import numpy as np


def compute_log_ratio_distance_matrix(
    data: Mapping[str, np.ndarray],
    eps: Optional[float] = None,
    treat_zero_as_missing: bool = False,
) -> Tuple[np.ndarray, List[str]]:
    """Pairwise compound distance based on std of log10 ratios across samples.

    For each pair ``(A, B)`` the distance is::

        d(A, B) = std_over_samples( | log10(A_i + eps) - log10(B_i + eps) | )

    Compounds whose ratios stay roughly constant across samples have small
    distance; compounds whose ratios vary widely have large distance.

    Parameters
    ----------
    data
        ``{compound: 1D array of measurements}``.  Arrays must all have the
        same length (sample axis aligned across compounds).
    eps
        Pseudocount added before taking log, to avoid ``log10(0)``.  If
        None, defaults to 1/1000 of the smallest non-zero value seen
        anywhere in ``data`` — matches the upstream Yarrowia convention.
    treat_zero_as_missing
        Default ``False`` — matches the upstream Yarrowia behaviour where
        zero entries are passed through as ``log10(eps)`` (i.e. a large
        negative value), letting them contribute to the distance.  Set
        True to instead mask zeros to NaN and exclude them from the
        ratio computation; this is arguably more correct when 0 g/L in
        the input means "not used in this recipe", but it produces
        different distances and will not reproduce existing legacy
        cluster assignments.

    Returns
    -------
    (distance_matrix, compound_names)
        A symmetric ``(n, n)`` distance matrix with zeros on the diagonal,
        and the list of compound names defining its row/column order
        (matches the iteration order of ``data``).
    """
    compounds = list(data.keys())
    if len(compounds) < 2:
        raise ValueError("Need at least 2 compounds to compute distances.")

    # Stack into (n_compounds, n_samples) array
    arrays = [np.asarray(data[c], dtype=float).ravel() for c in compounds]
    n_samples = len(arrays[0])
    for c, a in zip(compounds, arrays):
        if len(a) != n_samples:
            raise ValueError(
                f"All compounds must have the same number of samples; "
                f"{c!r} has {len(a)} vs first compound's {n_samples}."
            )
    stack = np.vstack(arrays)  # shape (n_compounds, n_samples)

    # eps inference always uses strictly-positive values, regardless of how
    # zeros are treated downstream.  Otherwise eps would collapse to zero
    # whenever any sample is zero, breaking the pseudocount.
    if eps is None:
        positive = stack[(stack > 0) & ~np.isnan(stack)]
        if positive.size == 0:
            raise ValueError("No strictly positive observations; cannot infer eps.")
        eps = float(np.min(positive) * 1e-3)

    if treat_zero_as_missing:
        stack = np.where(stack == 0, np.nan, stack)

    log_stack = np.log10(stack + eps)

    n = len(compounds)
    D = np.zeros((n, n), dtype=float)
    for i, j in combinations(range(n), 2):
        diff = np.abs(log_stack[i] - log_stack[j])
        # std over valid samples (both compounds non-NaN); zero diffs are also
        # masked to match the upstream convention (which used
        # ``replace(0, np.nan).std(skipna=True)``).
        diff_masked = np.where(diff == 0, np.nan, diff)
        valid_count = int(np.sum(~np.isnan(diff_masked)))
        if valid_count < 2:
            d = 0.0
        else:
            d = float(np.nanstd(diff_masked, ddof=1))
            if np.isnan(d):
                d = 0.0
        D[i, j] = D[j, i] = d

    return D, compounds
