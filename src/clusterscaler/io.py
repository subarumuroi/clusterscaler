"""JSON persistence for a complete BO setup.

Stage 6: write/read a single self-contained JSON file containing the
cluster assignment plus every ClusterScaler.  No pickle anywhere.  The
file carries a version + convention marker so old artifacts cannot be
silently misloaded across breaking changes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Mapping, Tuple

from .assignment import ClusterAssignment
from .scaler import ClusterScaler


_FORMAT_VERSION = 1


def save_setup(
    path: Path | str,
    scalers: Mapping[str, ClusterScaler],
    assignment: ClusterAssignment | None = None,
) -> Path:
    """Save a complete BO setup to a single JSON file.

    Parameters
    ----------
    path
        Destination ``.json`` path.  Parent directory is created if missing.
    scalers
        ``{dim_name: ClusterScaler}`` — every BO dimension, including
        1-compound "scalers" representing individual non-clustered compounds.
    assignment
        Optional :class:`ClusterAssignment` for the higher-level grouping
        info (threshold used, individuals list, etc.).  If omitted, the
        loaded setup will not have assignment metadata.

    Returns
    -------
    Path
        The path that was written (resolved absolute).
    """
    p = Path(path).resolve()
    p.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "version": _FORMAT_VERSION,
        "scalers": {name: sc.to_dict() for name, sc in scalers.items()},
    }
    if assignment is not None:
        payload["assignment"] = {
            "clusters": {k: list(v) for k, v in assignment.clusters.items()},
            "individuals": list(assignment.individuals),
            "threshold": assignment.threshold,
            "prefix": assignment.prefix,
        }

    with open(p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=False)
    return p


def load_setup(
    path: Path | str,
) -> Tuple[Dict[str, ClusterScaler], ClusterAssignment | None]:
    """Load a BO setup from a JSON file produced by :func:`save_setup`.

    Returns
    -------
    (scalers, assignment)
        ``scalers`` is ``{dim_name: ClusterScaler}``; ``assignment`` is the
        :class:`ClusterAssignment` if it was saved, otherwise ``None``.

    Raises
    ------
    ValueError
        If the file's version field is missing or unsupported.
    """
    p = Path(path)
    with open(p, "r", encoding="utf-8") as f:
        payload = json.load(f)

    v = payload.get("version")
    if v != _FORMAT_VERSION:
        raise ValueError(
            f"Unsupported clusterscaler setup format version {v!r}; "
            f"this build expects {_FORMAT_VERSION}."
        )

    scalers = {
        name: ClusterScaler.from_dict(d)
        for name, d in payload["scalers"].items()
    }

    a = payload.get("assignment")
    assignment: ClusterAssignment | None = None
    if a is not None:
        assignment = ClusterAssignment(
            clusters={k: list(v) for k, v in a["clusters"].items()},
            individuals=list(a["individuals"]),
            threshold=float(a["threshold"]),
            prefix=str(a["prefix"]),
        )

    return scalers, assignment
