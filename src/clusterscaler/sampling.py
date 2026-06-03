"""Latin Hypercube sampling in alpha space + decoding to concentrations.

Stage 5 of the pipeline.  Once you have a registry of ClusterScalers (one
per BO dimension), generate an initial space-filling sample set in alpha
space, then decode each sample to its per-compound concentration recipe
for the wetlab.

Decoding is uniform: a single registry maps every dimension name (cluster
or individual) to a ClusterScaler.  No name-prefix magic — the registry
is the source of truth for which dimensions exist and how to decode them.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional

import numpy as np
from scipy.stats.qmc import LatinHypercube

from .scaler import ClusterScaler


def lhs_alpha_samples(
    scalers: Mapping[str, ClusterScaler],
    n_samples: int,
    seed: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Generate Latin Hypercube samples in alpha space.

    One column per BO dimension (i.e. per scaler in ``scalers``), sampled
    across the dimension's :attr:`ClusterScaler.alpha_bounds`.  Every
    scaler must have bounds.

    Parameters
    ----------
    scalers
        ``{dim_name: ClusterScaler}``.  Each scaler defines one BO
        dimension and must have bounds (so its alpha range is known).
    n_samples
        Number of samples to draw.
    seed
        Reproducibility seed for the sampler.

    Returns
    -------
    {dim_name: 1D numpy array of length n_samples}
        Alpha samples per dimension, ready to decode with
        :func:`decode_alpha_samples`.
    """
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1; got {n_samples}")
    if not scalers:
        raise ValueError("scalers must be non-empty.")

    names = list(scalers.keys())
    dim_count = len(names)
    bounds = []
    for n in names:
        ab = scalers[n].alpha_bounds
        if ab is None:
            raise ValueError(
                f"Scaler {n!r} has no alpha bounds; cannot LHS-sample."
            )
        bounds.append(ab)

    sampler = LatinHypercube(d=dim_count, seed=seed)
    unit = sampler.random(n=n_samples)  # (n_samples, dim_count) in [0, 1]

    out: Dict[str, np.ndarray] = {}
    for j, name in enumerate(names):
        lo, hi = bounds[j]
        out[name] = lo + unit[:, j] * (hi - lo)
    return out


def decode_alpha_samples(
    samples: Mapping[str, np.ndarray],
    scalers: Mapping[str, ClusterScaler],
) -> List[Dict[str, float]]:
    """Decode alpha samples into per-compound concentration recipes.

    Each input row (across all dimensions) becomes one output recipe —
    a dict mapping compound name to concentration in linear units.  When a
    dimension's scaler covers multiple compounds, all of them appear in the
    output dict for every row.

    Parameters
    ----------
    samples
        ``{dim_name: 1D array}``.  Every dim in ``scalers`` must be
        present; arrays must all have the same length (the number of
        samples in the batch).
    scalers
        ``{dim_name: ClusterScaler}``.  Each scaler must match its dim in
        ``samples``.

    Returns
    -------
    List[Dict[str, float]]
        One dict per sample row, each mapping every compound (across all
        dimensions) to its decoded concentration.
    """
    if set(samples.keys()) != set(scalers.keys()):
        missing = set(scalers) - set(samples)
        extra = set(samples) - set(scalers)
        raise ValueError(
            f"samples / scalers dimension mismatch.  "
            f"missing from samples: {sorted(missing)}; extra: {sorted(extra)}"
        )

    lengths = {n: len(np.asarray(samples[n]).ravel()) for n in samples}
    if len(set(lengths.values())) != 1:
        raise ValueError(
            f"All sample arrays must have the same length; got {lengths}"
        )
    n_rows = next(iter(lengths.values()))

    arrays = {n: np.asarray(samples[n], dtype=float).ravel() for n in samples}

    recipes: List[Dict[str, float]] = []
    for i in range(n_rows):
        recipe: Dict[str, float] = {}
        for dim_name, scaler in scalers.items():
            alpha = float(arrays[dim_name][i])
            recipe.update(scaler.concentration_from_alpha(alpha))
        recipes.append(recipe)
    return recipes
