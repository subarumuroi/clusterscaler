"""Core ClusterScaler class.

A ``ClusterScaler`` represents a group of compounds whose concentrations move
together along a single scalar parameter, *alpha*, while preserving their
relative ratios in linear concentration space.  This is the mathematical
heart of the package — everything else (clustering, sampling, IO) ultimately
produces, consumes, or composes these objects.

Purpose
-------
A Bayesian Optimiser optimises a single scalar per dimension.  But a cluster
of compounds shares one constraint — fixed concentration ratios — and so
becomes a single *parameterised* dimension whose value is alpha.  The
``ClusterScaler`` is the bidirectional translator:

* ``alpha → concentrations``  for decoding a BO suggestion into a recipe
* ``concentrations → alpha``  for encoding observed concentrations back
  into the BO's parameter space

Math (medians-centred convention)
---------------------------------
Let :math:`m_i` be the median (reference) concentration of compound :math:`i`
in the cluster.  Then::

    log10 space:    c_i(α) = m_i × 10^α      α = log10(target_i / m_i)
    linear space:   c_i(α) = m_i × α         α = target_i / m_i

At the "natural alpha" (``α = 0`` for log, ``α = 1`` for linear), every
compound sits at its median.  Both spaces preserve ratios exactly:

    c_A / c_B = m_A / m_B  for any α

Choice of space
---------------
``log10`` is the default and appropriate when the cluster's reachable
concentration range spans an order of magnitude or more.  ``linear`` is
appropriate for narrow ranges (<1 OOM) where additive alpha smoothness is
more natural for the BO's GP kernel.  Use :func:`recommend_space` to pick
based on the cluster's bounds.

Both spaces parameterise the *same* set of reachable concentrations — only
how the BO traverses the parameter is different.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple


# Storage-format version — bumped when the on-disk dict format changes.
_FORMAT_VERSION = 1

# Convention identifier — bumped when alpha conventions change.
# Old (geomean-centred) artifacts are explicitly NOT supported by this
# package; the convention name guards against silent misinterpretation.
_CONVENTION = "medians-centered"


# Per-space (ratio → alpha) / (alpha → ratio) maps.  Both spaces operate on
# the dimensionless ratio ``c_i / m_i`` — the actual concentration is then
# obtained by multiplying back by m_i.
_SPACES: Dict[str, Tuple] = {
    "log10":  (math.log10,         lambda a: 10.0 ** a),
    "linear": (lambda r: float(r), lambda a: float(a)),
}


# --------------------------------------------------------------------------- #
# Module-level helper
# --------------------------------------------------------------------------- #

def recommend_space(
    medians: Dict[str, float],
    bounds: Dict[str, Tuple[float, float]],
    threshold_oom: float = 1.0,
) -> Tuple[str, float]:
    """Suggest ``log10`` vs ``linear`` based on the cluster's dynamic range.

    The recommendation is based on the multiplicative span of the cluster
    when expressed as a single alpha (in linear space).  If the span exceeds
    ``threshold_oom`` orders of magnitude, ``log10`` is recommended; below,
    ``linear`` is recommended.

    Parameters
    ----------
    medians
        ``{compound: median_concentration}`` in linear units.
    bounds
        ``{compound: (min, max)}`` in linear units.  Must include every
        compound named in ``medians`` (extras are ignored).
    threshold_oom
        OOM threshold.  Default 1.0 — i.e. a cluster spanning ≥10× is
        considered "wide" and gets log10.

    Returns
    -------
    (space, span_oom)
        The recommended space and the actual span in orders of magnitude,
        so the decision is auditable.

    Examples
    --------
    >>> rec, span = recommend_space(
    ...     medians={"a": 1.0, "b": 2.0},
    ...     bounds={"a": (0.5, 2.0), "b": (1.0, 4.0)},
    ... )
    >>> rec
    'linear'
    """
    if not medians:
        raise ValueError("medians must be non-empty.")
    missing = [c for c in medians if c not in bounds]
    if missing:
        raise ValueError(f"bounds missing for compounds: {missing}")

    # Per-compound linear-alpha extremes
    alpha_los = [bounds[c][0] / medians[c] for c in medians]
    alpha_his = [bounds[c][1] / medians[c] for c in medians]
    alpha_lo = min(alpha_los)
    alpha_hi = max(alpha_his)

    if alpha_lo <= 0:
        raise ValueError(
            f"Cluster linear-alpha lower bound is non-positive ({alpha_lo}); "
            f"check for non-positive medians/bounds."
        )

    span_oom = math.log10(alpha_hi / alpha_lo)
    space = "log10" if span_oom >= threshold_oom else "linear"
    return space, span_oom


# --------------------------------------------------------------------------- #
# ClusterScaler
# --------------------------------------------------------------------------- #

class ClusterScaler:
    """A single ratio-preserving compound cluster controlled by one alpha.

    Parameters
    ----------
    compounds
        Names of compounds in this cluster.  Must be non-empty and unique.
    medians
        ``{compound: median_concentration}`` in linear (untransformed) space.
        Must contain a positive value for every compound in ``compounds``.
        The medians define the cluster's reference point: at the natural
        alpha (``0`` for log10, ``1`` for linear) all compounds sit at their
        medians.
    bounds
        Optional ``{compound: (min, max)}`` in linear space.  Used by
        :attr:`alpha_bounds` to compute the cluster's reachable alpha range.
    space
        ``"log10"`` (default) or ``"linear"``.  Both preserve ratios exactly;
        choice affects how the BO experiences the parameter — see module
        docstring and :func:`recommend_space`.
    """

    # ----- Construction -----

    def __init__(
        self,
        compounds: List[str],
        medians: Dict[str, float],
        bounds: Optional[Dict[str, Tuple[float, float]]] = None,
        space: str = "log10",
    ):
        if not compounds:
            raise ValueError("compounds must be non-empty.")
        if len(set(compounds)) != len(compounds):
            dupes = sorted({c for c in compounds if compounds.count(c) > 1})
            raise ValueError(f"compounds must be unique; duplicates: {dupes}")
        if space not in _SPACES:
            raise ValueError(
                f"space must be one of {sorted(_SPACES)}; got {space!r}"
            )

        missing_med = [c for c in compounds if c not in medians]
        if missing_med:
            raise ValueError(f"medians missing for compounds: {missing_med}")

        non_positive = [c for c in compounds if medians[c] <= 0]
        if non_positive:
            raise ValueError(
                f"medians must be strictly positive; non-positive for: "
                f"{non_positive}"
            )

        self._compounds: List[str] = list(compounds)
        self._space: str = space
        self._ratio_to_alpha, self._alpha_to_ratio = _SPACES[space]
        self._medians: Dict[str, float] = {c: float(medians[c]) for c in self._compounds}

        if bounds is not None:
            extras = [c for c in bounds if c not in self._compounds]
            if extras:
                raise ValueError(
                    f"bounds includes compounds not in this cluster: {extras}"
                )
            for c, pair in bounds.items():
                lo, hi = pair
                if lo <= 0 or hi <= 0:
                    raise ValueError(
                        f"bounds must be positive for compound {c!r}; got {pair}"
                    )
                if lo >= hi:
                    raise ValueError(
                        f"bounds for {c!r} must have lo < hi; got {pair}"
                    )
            self._bounds: Optional[Dict[str, Tuple[float, float]]] = {
                c: (float(lo), float(hi)) for c, (lo, hi) in bounds.items()
            }
        else:
            self._bounds = None

    # ----- Read-only views -----

    @property
    def compounds(self) -> List[str]:
        """Compound names in this cluster, in registration order."""
        return list(self._compounds)

    @property
    def medians(self) -> Dict[str, float]:
        """Reference (median) concentrations as supplied at construction."""
        return dict(self._medians)

    @property
    def space(self) -> str:
        """The alpha parameterisation (``'log10'`` or ``'linear'``)."""
        return self._space

    @property
    def bounds(self) -> Optional[Dict[str, Tuple[float, float]]]:
        """Per-compound concentration bounds, if supplied.  Read-only copy."""
        return None if self._bounds is None else dict(self._bounds)

    @property
    def natural_alpha(self) -> float:
        """The alpha value at which all concentrations equal their medians.

        * ``log10``: ``0.0``
        * ``linear``: ``1.0``
        """
        return 0.0 if self._space == "log10" else 1.0

    @property
    def reference_geomean(self) -> float:
        """The geometric mean of the median concentrations, in linear units.

        This is the cluster's "natural scale" and the anchor point for
        translating between the medians-centred alpha (this package's
        convention) and the legacy log10-geomean-concentration view.
        """
        log_meds = [math.log10(self._medians[c]) for c in self._compounds]
        mean_log = sum(log_meds) / len(log_meds)
        return 10.0 ** mean_log

    def geomean_concentration(self, alpha: float) -> float:
        """Geometric mean of cluster concentrations at the given alpha.

        Reproduces the value that the *legacy* (geomean-centred) convention
        used to call "alpha" — i.e. the cluster's central concentration in
        g/L.  For log10 space::

            geomean_concentration(α) = reference_geomean × 10**α

        For linear space the geomean concentration is ``reference_geomean × α``.

        Useful when you want a single "what concentration scale is this
        cluster currently at" number in physical units, rather than the
        dimensionless fold-change that alpha now represents.
        """
        ratio = self._alpha_to_ratio(alpha)
        return self.reference_geomean * ratio

    def alpha_as_log10_geomean(self, alpha: float) -> float:
        """Translate this package's alpha to the legacy "log10 g/L" view.

        Returns ``log10(geomean_concentration(alpha))`` — the value that
        the original geomean-centred implementation used to expose as alpha.

        Useful for cross-referencing legacy artifacts, plots labelled in
        the old convention, or reading off a concentration scale at a
        glance.  This package's own alpha API remains the medians-centred
        one — this method is purely a viewing aid.
        """
        return math.log10(self.geomean_concentration(alpha))

    @property
    def multipliers(self) -> Dict[str, float]:
        """Dimensionless ratios ``m_i / geomean(m)`` — the cluster's identity.

        Independent of alpha and of choice of ``space``.  Two clusters with
        equal multipliers are equivalent up to a global scale factor.
        """
        log_meds = [math.log10(self._medians[c]) for c in self._compounds]
        mean_log = sum(log_meds) / len(log_meds)
        geomean = 10.0 ** mean_log
        return {c: self._medians[c] / geomean for c in self._compounds}

    # ----- Core math -----

    def concentration_from_alpha(self, alpha: float) -> Dict[str, float]:
        """Decode an alpha into per-compound concentrations (linear space).

        At the natural alpha (``0`` for log10, ``1`` for linear) every
        compound is at its median.
        """
        ratio = self._alpha_to_ratio(alpha)
        return {c: self._medians[c] * ratio for c in self._compounds}

    def alpha_for_target(self, compound: str, target: float) -> float:
        """Solve for the alpha that places ``compound`` at ``target``.

        Inverts :meth:`concentration_from_alpha` for a chosen compound.
        Useful for encoding a wetlab-side target concentration back into
        the BO's parameter space.
        """
        if compound not in self._medians:
            raise KeyError(f"{compound!r} not in this cluster.")
        if target <= 0:
            raise ValueError(
                f"target must be strictly positive; got {target}"
            )
        return self._ratio_to_alpha(float(target) / self._medians[compound])

    @property
    def alpha_bounds(self) -> Optional[Tuple[float, float]]:
        """Reachable alpha range across all per-compound bounds.

        Returns ``None`` if no bounds were supplied at construction.

        Convention
        ----------
        ``alpha_min = min_c ratio_to_alpha(lo_c / m_c)`` — the *union*
        (most permissive) lower bound across compounds.  Symmetrically for
        ``alpha_max``.  At these extremes some compounds will sit outside
        their individual ranges.  This matches the original Yarrowia
        workflow's convention.
        """
        if self._bounds is None:
            return None
        alpha_los = []
        alpha_his = []
        for c, (lo, hi) in self._bounds.items():
            m = self._medians[c]
            alpha_los.append(self._ratio_to_alpha(lo / m))
            alpha_his.append(self._ratio_to_alpha(hi / m))
        amin = min(alpha_los)
        amax = max(alpha_his)
        if amin >= amax:
            raise ValueError(
                f"Alpha bounds collapse: computed range ({amin}, {amax}) "
                f"is empty or degenerate."
            )
        return (amin, amax)

    # ----- Serialisation -----

    def to_dict(self) -> dict:
        """Plain-dict representation, suitable for JSON serialisation.

        Includes a ``version`` and ``convention`` header so old artifacts
        (with different alpha conventions) cannot be silently misloaded.
        """
        out: dict = {
            "version": _FORMAT_VERSION,
            "convention": _CONVENTION,
            "compounds": list(self._compounds),
            "medians": dict(self._medians),
            "space": self._space,
        }
        if self._bounds is not None:
            out["bounds"] = {c: list(pair) for c, pair in self._bounds.items()}
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "ClusterScaler":
        """Reconstruct a ClusterScaler from its dict representation.

        Rejects unknown versions / conventions explicitly so legacy
        (geomean-centred) artifacts cannot be silently misloaded.
        """
        v = d.get("version", None)
        if v is not None and v != _FORMAT_VERSION:
            raise ValueError(
                f"Unsupported ClusterScaler format version {v!r}; "
                f"this build expects {_FORMAT_VERSION}."
            )
        conv = d.get("convention", None)
        if conv is not None and conv != _CONVENTION:
            raise ValueError(
                f"Unsupported alpha convention {conv!r}; "
                f"this build expects {_CONVENTION!r}.  "
                f"Old geomean-centred artifacts must be regenerated."
            )

        bounds = d.get("bounds")
        if bounds is not None:
            bounds = {c: tuple(pair) for c, pair in bounds.items()}
        return cls(
            compounds=list(d["compounds"]),
            medians=dict(d["medians"]),
            bounds=bounds,
            space=d.get("space", "log10"),
        )

    # ----- Dunders -----

    def __repr__(self) -> str:
        return (
            f"ClusterScaler(compounds={self._compounds!r}, "
            f"space={self._space!r}, bounded={self._bounds is not None})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ClusterScaler):
            return NotImplemented
        return self.to_dict() == other.to_dict()
