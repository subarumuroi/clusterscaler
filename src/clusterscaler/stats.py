"""Per-compound descriptive statistics and bound-expansion helpers.

Stage 1 of the clustering pipeline.  Takes a per-compound measurements
dictionary and computes the summary statistics used downstream to build
distance matrices and ClusterScaler bounds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Tuple

import numpy as np


@dataclass(frozen=True)
class CompoundStats:
    """Summary statistics for one compound across replicate measurements.

    All values are computed in linear units.  Missing / masked entries are
    excluded from every statistic.
    """
    min: float
    max: float
    median: float
    mean: float
    n: int  # number of non-missing observations


def compute_compound_stats(
    data: Mapping[str, np.ndarray],
    treat_zero_as_missing: bool = True,
) -> Dict[str, CompoundStats]:
    """Compute per-compound stats from a measurements dict.

    Parameters
    ----------
    data
        ``{compound: 1D array of measurements}``.  Arrays may contain NaN
        for explicitly missing values.
    treat_zero_as_missing
        If True (default), zero values are also treated as missing.  This
        matches the upstream Yarrowia convention where 0 g/L in the media
        matrix means "not used in this recipe", not "used at zero
        concentration".

    Returns
    -------
    {compound: CompoundStats}
        One entry per compound in ``data``, in the same iteration order.

    Raises
    ------
    ValueError
        If a compound has zero valid (non-missing) observations.
    """
    out: Dict[str, CompoundStats] = {}
    for compound, values in data.items():
        arr = np.asarray(values, dtype=float).ravel()
        if treat_zero_as_missing:
            arr = np.where(arr == 0, np.nan, arr)
        valid_count = int(np.sum(~np.isnan(arr)))
        if valid_count == 0:
            raise ValueError(
                f"Compound {compound!r} has no valid observations "
                f"(treat_zero_as_missing={treat_zero_as_missing})."
            )
        out[compound] = CompoundStats(
            min=float(np.nanmin(arr)),
            max=float(np.nanmax(arr)),
            median=float(np.nanmedian(arr)),
            mean=float(np.nanmean(arr)),
            n=valid_count,
        )
    return out


def expand_bounds(
    bounds: Tuple[float, float],
    factor: float = 0.1,
) -> Tuple[float, float]:
    """Symmetric multiplicative expansion of a bounds pair.

    For ``factor=0.1``, returns ``(lo / 1.1, hi * 1.1)`` — equivalent to
    expanding by ``log10(1 + factor)`` in log space.  Used to give a BO
    room to explore slightly beyond the observed bench data.

    Parameters
    ----------
    bounds
        ``(lo, hi)`` in linear units, both positive, ``lo < hi``.
    factor
        Expansion factor; ``0.1`` (default) expands by ~10% each side.

    Returns
    -------
    (expanded_lo, expanded_hi)
    """
    lo, hi = bounds
    if lo <= 0 or hi <= 0:
        raise ValueError(f"bounds must be positive; got {bounds}")
    if lo >= hi:
        raise ValueError(f"bounds must have lo < hi; got {bounds}")
    if factor < 0:
        raise ValueError(f"factor must be non-negative; got {factor}")
    return (lo / (1.0 + factor), hi * (1.0 + factor))


def expand_all_bounds(
    bounds: Mapping[str, Tuple[float, float]],
    factor: float = 0.1,
) -> Dict[str, Tuple[float, float]]:
    """Convenience: apply :func:`expand_bounds` to every entry in a dict."""
    return {c: expand_bounds(b, factor) for c, b in bounds.items()}
