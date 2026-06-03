"""Reproduce the original MediaOpt-ExperimentGenerator Yarrowia workflow.

This example rebuilds the legacy ``test.py`` end-to-end using the new
``clusterscaler`` API:

    1. Load the Yarrowia media matrix (CSV)
    2. Filter to elements and vitamins (caller-supplied logic — not in core)
    3. Compute per-compound stats and expanded bounds
    4. Build the log-ratio distance matrix
    5. Hierarchical clustering + threshold-based assignment
    6. Construct one ClusterScaler per BO dimension
    7. Latin Hypercube samples in alpha space
    8. Decode samples into per-compound concentration recipes
    9. Plot the design space
   10. Save the BO setup as a single JSON file

The Yarrowia-specific data-loading logic (compound blacklist, ``_YAR``
column filter, ``Annotate`` column convention) lives here in the example,
**not in the package** — `clusterscaler` itself is domain-agnostic.

Run from the repo root::

    python examples/yarrowia_workflow.py

Requires the upstream CSV at
``../MediaOpt-ExperimentGenerator/data/Media-Matrix-Combined-grams-per-litre-Annotate.csv``
(or set ``--csv`` to a custom path).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from clusterscaler import (
    ClusterScaler,
    assign_clusters,
    compute_compound_stats,
    compute_log_ratio_distance_matrix,
    decode_alpha_samples,
    expand_all_bounds,
    hierarchical_cluster,
    lhs_alpha_samples,
    save_setup,
)


# --------------------------------------------------------------------------- #
# Yarrowia-specific data loader (kept out of the package on purpose)
# --------------------------------------------------------------------------- #

# Compounds dropped before clustering — duplicates with other forms,
# buffer salts, or compounds not used as BO variables.
_BLACKLIST = {
    "Dipotassium phosphate", "Disodium edta dihydrate", "EDTA",
    "Monopotassium phosphate", "Potassium hydroxide",
    "Sodium citrate dihydrate", "Sodium phosphate", "Uracil",
    "Calcium sulphate dihydrate", "Iron (III) chloride tetrahydrate",
    "Manganese (II) sulphate monohydrate", "Nickel sulphate heptahydrate",
    "Sodium chloride", "Zinc chloride",
}


def load_yarrowia_matrix(csv_path: Path):
    """Load the Yarrowia media matrix and split into element / vitamin frames.

    Returns
    -------
    (element_df, vitamin_df)
        Each frame has columns ``Compound``, ``Annotate``, plus one
        column per sample (``*_YAR``).
    """
    df = pd.read_csv(csv_path)
    df = df[~df["Compound"].isin(_BLACKLIST)].copy()
    df.drop(df.columns[1], axis=1, inplace=True)  # drop pubchem id

    labels = df[["Compound", "Annotate"]]
    yar = df.filter(like="_YAR")
    df = pd.concat([labels, yar], axis=1)

    sample_cols = df.columns.difference(["Compound", "Annotate"])
    df = df[
        df["Annotate"].isin(["Vitamin", "Element"])
        & ~(df[sample_cols] == 0).all(axis=1)
    ].copy()
    return (
        df[df["Annotate"] == "Element"].copy(),
        df[df["Annotate"] == "Vitamin"].copy(),
    )


def df_to_data_dict(df: pd.DataFrame, drop_cols=None) -> dict:
    """Convert the Yarrowia DataFrame into ``{compound: np.array(samples)}``."""
    drop_cols = set(drop_cols or [])
    sample_cols = [
        c for c in df.columns
        if c.endswith("_YAR") and c not in drop_cols
    ]
    return {
        row["Compound"]: row[sample_cols].to_numpy(dtype=float)
        for _, row in df.iterrows()
    }


# --------------------------------------------------------------------------- #
# Generic build helper — would be the same for any organism
# --------------------------------------------------------------------------- #

def build_dimension_group(
    df: pd.DataFrame,
    drop_cols: list,
    threshold: float,
    prefix: str,
    expand_factor: float = 0.1,
):
    """Run the full pipeline for one group (elements / vitamins).

    Returns
    -------
    (scalers, assignment)
        ``scalers`` is ``{dim_name: ClusterScaler}`` ready for sampling;
        ``assignment`` is the :class:`ClusterAssignment` metadata.
    """
    data = df_to_data_dict(df, drop_cols)

    # Stats + bounds
    stats = compute_compound_stats(data)
    medians = {c: s.median for c, s in stats.items()}
    raw_bounds = {c: (s.min, s.max) for c, s in stats.items()}
    bounds = expand_all_bounds(raw_bounds, factor=expand_factor)

    # Cluster
    D, names = compute_log_ratio_distance_matrix(data)
    Z = hierarchical_cluster(D)
    assignment = assign_clusters(Z, names, threshold=threshold, prefix=prefix)

    # Build one ClusterScaler per BO dimension
    scalers = {}
    for cname, members in assignment.clusters.items():
        scalers[cname] = ClusterScaler(
            compounds=members,
            medians={c: medians[c] for c in members},
            bounds={c: bounds[c] for c in members},
        )
    for c in assignment.individuals:
        scalers[c] = ClusterScaler(
            compounds=[c],
            medians={c: medians[c]},
            bounds={c: bounds[c]},
        )
    return scalers, assignment


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--csv",
        default=r"C:\Users\uqkmuroi\gitcode\MediaOpt-ExperimentGenerator"
                r"\data\Media-Matrix-Combined-grams-per-litre-Annotate.csv",
        help="Path to the Yarrowia media matrix CSV.",
    )
    parser.add_argument("--out-dir", default="outputs", help="Output directory.")
    parser.add_argument("--n-samples", type=int, default=192, help="LHS sample count.")
    parser.add_argument("--seed", type=int, default=42, help="LHS seed.")
    parser.add_argument(
        "--plot", action="store_true",
        help="Generate diagnostic plots (requires matplotlib).",
    )
    args = parser.parse_args()

    csv = Path(args.csv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Loading Yarrowia matrix from {csv}")
    element_df, vitamin_df = load_yarrowia_matrix(csv)
    print(f"  {len(element_df)} elements, {len(vitamin_df)} vitamins")

    # Replicate test.py's drop-column conventions and per-group thresholds
    drop_e = ["1_YAR", "2b_YAR", "2c_YAR", "2d_YAR", "3b_YAR", "3c_YAR", "6_YAR"]
    drop_v = ["1_YAR", "2b_YAR", "2c_YAR", "2d_YAR", "3c_YAR", "6_YAR"]

    print("\nBuilding element dimensions (threshold=0.45)...")
    e_scalers, e_assign = build_dimension_group(
        element_df, drop_e, threshold=0.45, prefix="cluster_e",
    )
    print(f"  clusters: {list(e_assign.clusters)}")
    for k, v in e_assign.clusters.items():
        print(f"    {k}: {v}")
    print(f"  individuals: {e_assign.individuals}")

    print("\nBuilding vitamin dimensions (threshold=0.50)...")
    v_scalers, v_assign = build_dimension_group(
        vitamin_df, drop_v, threshold=0.50, prefix="cluster_v",
    )
    print(f"  clusters: {list(v_assign.clusters)}")
    for k, v in v_assign.clusters.items():
        print(f"    {k}: {v}")
    print(f"  individuals: {v_assign.individuals}")

    # Combine the two groups
    all_scalers = {**e_scalers, **v_scalers}
    print(f"\nTotal BO dimensions: {len(all_scalers)}")

    # LHS sampling in alpha space
    print(f"\nLHS sampling: {args.n_samples} samples, seed={args.seed}")
    samples = lhs_alpha_samples(all_scalers, n_samples=args.n_samples, seed=args.seed)
    recipes = decode_alpha_samples(samples, all_scalers)
    print(f"  decoded {len(recipes)} recipes; each {len(recipes[0])} compounds")

    # Save the BO setup
    setup_path = out / "bo_setup.json"
    save_setup(setup_path, all_scalers)
    print(f"\nSaved BO setup -> {setup_path}")

    # Save decoded recipes as CSV
    recipes_df = pd.DataFrame(recipes)
    recipes_path = out / "lhs_recipes.csv"
    recipes_df.to_csv(recipes_path, index_label="sample")
    print(f"Saved decoded LHS recipes -> {recipes_path}")

    # Save raw alpha samples as JSON (for traceability)
    alphas_path = out / "lhs_alphas.json"
    with open(alphas_path, "w") as f:
        json.dump({k: v.tolist() for k, v in samples.items()}, f, indent=2)
    print(f"Saved raw alpha samples   -> {alphas_path}")

    # Optional plotting
    if args.plot:
        try:
            from clusterscaler.plotting import plot_concentration_ranges
        except ImportError as e:
            print(f"\nPlotting skipped: {e}")
            return
        fig = plot_concentration_ranges(
            all_scalers,
            samples_alpha=samples,
            title=f"Yarrowia design space (n={args.n_samples} LHS)",
        )
        plot_path = out / "design_space.png"
        fig.savefig(plot_path, dpi=120, bbox_inches="tight")
        print(f"Saved diagnostic plot      -> {plot_path}")


if __name__ == "__main__":
    main()
