"""Visualisation helpers for ClusterScaler-based design spaces.

These are *opt-in* — matplotlib is a soft dependency.  The functions take
ClusterScaler objects and alpha-sample arrays and produce per-compound
concentration-range plots, similar to the diagnostic plots the upstream
Yarrowia workflow used, but with no domain-specific coupling.

Design principles
-----------------
* **Domain-agnostic.**  No knowledge of Delft, Yarrowia, "trace metals",
  CSV column names, etc.  The package speaks in terms of ClusterScaler
  dimensions and alpha samples; everything else is the caller's choice.
* **No side effects.**  Functions return a matplotlib Figure (or accept a
  caller-supplied Axes for embedding).  They do not call ``plt.show()``.
* **Composable.**  Per-cluster, per-compound, and design-space views are
  separate functions you can mix in your own dashboards.
* **Decoupled from sampling.**  Alpha samples can come from anywhere — LHS,
  a BO suggestion, a manual recipe.  This module doesn't care.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Tuple

import numpy as np

try:
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    _HAS_MPL = True
except ImportError:  # pragma: no cover
    _HAS_MPL = False

from .scaler import ClusterScaler


_INSTALL_HINT = (
    "matplotlib is required for clusterscaler.plotting. "
    'Install with:  pip install "clusterscaler[plotting]"'
)


def _require_mpl():
    if not _HAS_MPL:
        raise ImportError(_INSTALL_HINT)


# --------------------------------------------------------------------------- #
# Per-compound design-space plot
# --------------------------------------------------------------------------- #

def plot_concentration_ranges(
    scalers: Mapping[str, ClusterScaler],
    samples_alpha: Optional[Mapping[str, np.ndarray]] = None,
    suggestions_alpha: Optional[Mapping[str, np.ndarray]] = None,
    *,
    title: str = "Compound concentration ranges",
    log_x: bool = True,
    show_jitter: bool = True,
    show_median: bool = True,
    show_mean: bool = True,
    show_reference: bool = True,
    suggestions_label: str = "Suggestion",
    ax: "Optional[Axes]" = None,
    rng: Optional[np.random.Generator] = None,
) -> "Figure":
    """Per-compound design-space plot, one row per compound.

    Each row shows, for one compound:

    - the cluster's reachable concentration range at this compound (faint
      sky-blue band) — derived from the scaler's ``alpha_bounds``;
    - the observed sample range across ``samples_alpha`` (steelblue line);
    - the individual sample points (steelblue dots, optionally jittered in y);
    - the sample median (green circle) and mean (orange cross);
    - the cluster's reference concentration for the compound — its median
      from construction (black diamond);
    - any suggested points from a downstream optimiser (red triangles).

    Parameters
    ----------
    scalers
        ``{dim_name: ClusterScaler}``.  Each scaler's compounds appear as
        separate rows.  A non-clustered single compound is just a 1-compound
        ClusterScaler — handled identically.
    samples_alpha
        ``{dim_name: 1D array of alpha values}``.  Decoded per-compound via
        the matching scaler.  Omit a dim to suppress its sample overlay.
    suggestions_alpha
        Same shape as ``samples_alpha`` but rendered with a distinct marker
        (red triangles) — e.g. for BO suggestions, candidate verifications,
        or hand-picked recipes.
    title, log_x, show_jitter, show_median, show_mean, show_reference
        Display options.  ``log_x`` defaults True because concentrations in
        media optimisation typically span orders of magnitude.
    suggestions_label
        Legend label for the suggestions layer (default ``"Suggestion"``).
    ax
        Existing matplotlib Axes to draw into.  If ``None``, a new figure
        is created sized to the number of compounds.
    rng
        ``numpy.random.Generator`` used for jitter.  Pass a seeded one for
        reproducible figures.

    Returns
    -------
    matplotlib.figure.Figure
        The figure containing ``ax``.  No ``plt.show()`` is called.
    """
    _require_mpl()
    if rng is None:
        rng = np.random.default_rng(0)

    rows = _expand_rows(scalers, samples_alpha, suggestions_alpha)
    if not rows:
        raise ValueError("scalers is empty — nothing to plot.")

    if ax is None:
        fig, ax = plt.subplots(figsize=(14, max(4.0, 0.5 * len(rows))))
    else:
        fig = ax.figure

    n = len(rows)
    for i, row in enumerate(rows):
        y = i

        # Cluster's reachable range for this compound (faint band)
        if row["bound_lo"] is not None and row["bound_hi"] is not None:
            ax.plot(
                [row["bound_lo"], row["bound_hi"]], [y, y],
                color="skyblue", lw=8, alpha=0.35,
                label="Cluster bounds" if i == 0 else "",
            )

        # Observed sample range and individual points
        samples = row["samples"]
        if samples is not None and samples.size > 0:
            ax.plot(
                [samples.min(), samples.max()], [y, y],
                color="steelblue", lw=2,
                label="Sampled range" if i == 0 else "",
            )
            if show_jitter:
                yj = y + rng.uniform(-0.15, 0.15, size=samples.size)
            else:
                yj = np.full(samples.size, y)
            ax.scatter(
                samples, yj,
                color="steelblue", alpha=0.35, s=14, zorder=2,
                label="Samples" if i == 0 else "",
            )
            if show_median:
                ax.plot(
                    np.median(samples), y, "o",
                    color="green", markersize=7, zorder=5,
                    label="Sample median" if i == 0 else "",
                )
            if show_mean:
                ax.plot(
                    samples.mean(), y, "x",
                    color="orange", markersize=8, markeredgewidth=2, zorder=5,
                    label="Sample mean" if i == 0 else "",
                )

        # Reference concentration (the cluster's median for this compound)
        if show_reference:
            ax.axvline(row["reference"], color="grey", lw=0.5, ls=":", alpha=0.4)
            ax.plot(
                row["reference"], y, "D",
                color="black", markersize=7, zorder=6,
                label="Reference (median)" if i == 0 else "",
            )

        # Suggestions overlay
        bo = row["suggestions"]
        if bo is not None and bo.size > 0:
            ax.scatter(
                bo, np.full(bo.size, y),
                color="red", marker="^", s=60, zorder=7,
                label=suggestions_label if i == 0 else "",
            )

    # Y-axis: compound labels grouped visually by cluster (compound + cluster name)
    ytick_labels = [
        f"{r['compound']}"
        + (f"  [{r['dimension']}]" if r["dimension"] != r["compound"] else "")
        for r in rows
    ]
    ax.set_yticks(range(n))
    ax.set_yticklabels(ytick_labels, fontsize=10)
    ax.set_xlabel("Concentration", fontsize=11)
    ax.set_title(title, fontsize=12)
    if log_x:
        ax.set_xscale("log")
    ax.grid(True, which="both", linestyle="--", linewidth=0.4, alpha=0.6)

    # Deduplicate legend entries while preserving order
    handles, labels = ax.get_legend_handles_labels()
    seen = set()
    uniq = []
    for h, l in zip(handles, labels):
        if l and l not in seen:
            uniq.append((h, l))
            seen.add(l)
    if uniq:
        ax.legend(*zip(*uniq), loc="upper right", fontsize=9, framealpha=0.9)

    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Per-cluster trajectory plot
# --------------------------------------------------------------------------- #

def plot_cluster_trajectory(
    scaler: ClusterScaler,
    alpha_range: Optional[Tuple[float, float]] = None,
    n_points: int = 100,
    *,
    title: Optional[str] = None,
    ax: "Optional[Axes]" = None,
    annotate_natural_alpha: bool = True,
) -> "Figure":
    """Plot how each compound's concentration varies as alpha sweeps.

    A diagnostic view of "what does one alpha dimension do" — useful for
    confirming that ratios are preserved (lines stay parallel in log y)
    and for sanity-checking a cluster's reachable range.

    Parameters
    ----------
    scaler
        The cluster to visualise.
    alpha_range
        ``(alpha_lo, alpha_hi)``.  Defaults to ``scaler.alpha_bounds`` if
        bounds are set, otherwise raises.
    n_points
        Number of alpha values to plot.
    annotate_natural_alpha
        If True, draws a vertical dotted line at the natural alpha (0 for
        log10, 1 for linear) where concentrations equal medians.
    """
    _require_mpl()

    if alpha_range is None:
        ab = scaler.alpha_bounds
        if ab is None:
            raise ValueError(
                "alpha_range must be provided when the scaler has no bounds."
            )
        alpha_range = ab

    alphas = np.linspace(alpha_range[0], alpha_range[1], n_points)
    # Vectorise by stacking dict outputs into a 2D array (n_points, n_compounds)
    decoded = np.array([
        [scaler.concentration_from_alpha(float(a))[c] for c in scaler.compounds]
        for a in alphas
    ])

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    else:
        fig = ax.figure

    for j, c in enumerate(scaler.compounds):
        ax.plot(alphas, decoded[:, j], lw=2, label=c)

    if annotate_natural_alpha:
        nat = scaler.natural_alpha
        if alpha_range[0] <= nat <= alpha_range[1]:
            ax.axvline(nat, color="grey", lw=0.8, ls=":")
            ax.text(
                nat, ax.get_ylim()[1], "  α = medians",
                ha="left", va="top", fontsize=9, color="grey",
            )

    ax.set_xlabel(f"alpha ({scaler.space} space)", fontsize=11)
    ax.set_ylabel("Concentration", fontsize=11)
    ax.set_yscale("log" if scaler.space == "log10" else "linear")
    ax.set_title(title or f"Cluster trajectory ({len(scaler.compounds)} compounds)")
    ax.grid(True, which="both", linestyle="--", linewidth=0.4, alpha=0.5)
    ax.legend(fontsize=9, framealpha=0.9)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #

def _expand_rows(
    scalers: Mapping[str, ClusterScaler],
    samples_alpha: Optional[Mapping[str, np.ndarray]],
    suggestions_alpha: Optional[Mapping[str, np.ndarray]],
) -> list:
    """Flatten {dim: scaler} into per-compound rows with all overlay data."""
    rows = []
    for dim_name, scaler in scalers.items():
        # Per-compound bounds from cluster's alpha_bounds
        ab = scaler.alpha_bounds
        if ab is not None:
            lo_concs = scaler.concentration_from_alpha(ab[0])
            hi_concs = scaler.concentration_from_alpha(ab[1])
        else:
            lo_concs = {c: None for c in scaler.compounds}
            hi_concs = {c: None for c in scaler.compounds}

        # Decode alpha samples (if any) to per-compound concentrations
        samples = _decode_alpha_array(scaler, samples_alpha, dim_name)
        suggestions = _decode_alpha_array(scaler, suggestions_alpha, dim_name)

        for c in scaler.compounds:
            rows.append({
                "compound": c,
                "dimension": dim_name,
                "reference": scaler.medians[c],
                # Cluster bounds can be inverted per-compound depending on the
                # union convention; normalise so lo <= hi for display.
                "bound_lo": _safe_min(lo_concs[c], hi_concs[c]),
                "bound_hi": _safe_max(lo_concs[c], hi_concs[c]),
                "samples": samples[c] if samples else None,
                "suggestions": suggestions[c] if suggestions else None,
            })
    return rows


def _decode_alpha_array(
    scaler: ClusterScaler,
    src: Optional[Mapping[str, np.ndarray]],
    dim_name: str,
) -> Optional[Dict[str, np.ndarray]]:
    """Decode a 1D alpha array for one dim into {compound: 1D conc array}."""
    if src is None or dim_name not in src:
        return None
    alphas = np.asarray(src[dim_name], dtype=float).ravel()
    if alphas.size == 0:
        return None
    out = {c: np.empty(alphas.size) for c in scaler.compounds}
    for k, a in enumerate(alphas):
        concs = scaler.concentration_from_alpha(float(a))
        for c, v in concs.items():
            out[c][k] = v
    return out


def _safe_min(a, b):
    if a is None or b is None:
        return None
    return min(a, b)


def _safe_max(a, b):
    if a is None or b is None:
        return None
    return max(a, b)
