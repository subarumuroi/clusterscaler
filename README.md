# clusterscaler

Alpha-cluster scaling for ratio-preserving compound concentration design.

`clusterscaler` lets you treat a group of compounds that scale together — with
fixed concentration ratios — as a **single scalar dimension** (called
*alpha*), so a Bayesian optimiser (or any other scalar-valued search) can
optimise over them. The package is the bidirectional translator:

- `alpha → concentrations` for decoding a BO suggestion into a recipe
- `concentrations → alpha` for encoding a desired concentration target
  back into the BO's parameter space

It was extracted and rebuilt from a Yarrowia media-optimisation workflow but
the math is domain-agnostic.

## Status

Phase 2 of refactor complete. Core `ClusterScaler` class is stable and tested;
clustering / sampling / IO modules to follow.

## Quick start

```python
from clusterscaler import ClusterScaler

# A two-compound trace-element cluster
scaler = ClusterScaler(
    compounds=["Potassium iodide", "Copper (II) sulphate"],
    medians={"Potassium iodide": 8.83e-5, "Copper (II) sulphate": 1.13e-4},
    bounds={
        "Potassium iodide":     (2e-5, 5e-4),
        "Copper (II) sulphate": (3e-5, 6e-4),
    },
)

# alpha = 0 puts every compound at its median
scaler.concentration_from_alpha(0.0)
# {'Potassium iodide': 8.83e-05, 'Copper (II) sulphate': 1.13e-4}

# alpha = +1 multiplies every compound by 10 (log10 space)
scaler.concentration_from_alpha(1.0)
# {'Potassium iodide': 8.83e-04, 'Copper (II) sulphate': 1.13e-3}

# Encode a target back to alpha
scaler.alpha_for_target("Potassium iodide", 1e-3)
# ≈ 1.054  (because 10^1.054 ≈ 11.3 ≈ 1e-3 / 8.83e-5)

# The cluster's reachable alpha range (from supplied bounds)
scaler.alpha_bounds
# (−0.645, 0.751)
```

## The alpha convention

This is the most important thing to understand about the package, so it gets
its own section.

### What alpha means here (medians-centred)

For a cluster with median concentrations `m_i`:

| Space    | Formula                | Natural alpha | Alpha at "medians" |
|:--------:|:----------------------:|:-------------:|:------------------:|
| `log10`  | `c_i(α) = m_i × 10^α`  | `α = 0`       | `α = 0`            |
| `linear` | `c_i(α) = m_i × α`     | `α = 1`       | `α = 1`            |

So **at the natural alpha, every compound sits exactly at its median**. Alpha
is a dimensionless fold-change from that reference.

### The legacy convention (geomean-centred)

The original Yarrowia workflow used a different convention where alpha was
*literally* `log10` of the cluster's geomean concentration in g/L:

```
α_legacy = log10( geomean(c_i) )
```

That had the advantage of being a direct physical reading — `α = −4` meant
"this cluster's central concentration is ~10⁻⁴ g/L" — but the disadvantages:

- `α = 0` is unphysical (would mean geomean concentration = 1 g/L)
- Bounds end up in weird ranges like `[−4.7, −3.6]` for trace elements
- You can't tell at a glance whether you're above or below typical levels

The medians-centred convention used here is more BO-ergonomic: alpha bounds
sit in a `[−2, +2]` ballpark, `α = 0` is the natural reference, and the sign
of alpha tells you immediately whether you're scaling up or down.

### If you need the legacy view

Three helpers expose the legacy interpretation without changing the core API:

```python
scaler.reference_geomean
# 9.99e-05  — the cluster's "natural scale" in g/L (geomean of medians)

scaler.geomean_concentration(alpha=0.5)
# 3.16e-04  — what the cluster's geomean concentration is at α=0.5, in g/L

scaler.alpha_as_log10_geomean(alpha=0.5)
# -3.50    — the same alpha expressed in the legacy "log10 g/L" view
```

The BO always operates on the medians-centred alpha. These helpers are for
**plots, logs, sanity checks, and cross-referencing legacy artifacts** — any
time you want to know "what concentration scale is this cluster currently
at" in physical units.

### Why this isn't a free choice (and why parity still holds)

Both conventions parameterise the *same* set of reachable concentrations.
Switching between them is a constant additive shift in alpha per cluster:

```
α_new = α_legacy − log10(reference_geomean)
```

The package guarantees:

- **Concentrations** at corresponding alphas are bit-identical to the legacy
  implementation (verified to floating-point noise floor against all five
  pickled scalers from the original Yarrowia setup).
- **Ratios** between any two compounds are preserved exactly across all alphas.
- **`to_dict()`** marks the convention explicitly (`"convention":
  "medians-centered"`); legacy artifacts cannot be silently misloaded.

## Choosing `log10` vs `linear`

| Cluster dynamic range | Recommended space | Why |
|---|---|---|
| ≥ 1 order of magnitude | `log10` | Equal alpha steps = equal multiplicative changes. Matches biology's typical multiplicative response. |
| < 1 order of magnitude | `linear` | Equal alpha steps = equal additive changes. Locally equivalent to log10 for narrow ranges; more natural for the BO's GP kernel. |

Both spaces preserve ratios exactly — the choice is purely about *how the BO
experiences the parameter*, not what concentrations are reachable.

If you're unsure, the package picks for you:

```python
from clusterscaler import recommend_space

space, span_oom = recommend_space(
    medians={"A": 1.0, "B": 2.0},
    bounds={"A": (0.5, 2.0), "B": (1.0, 4.0)},
)
# space   = "linear"
# span_oom = 0.602   (the cluster spans 4× in linear scale, < 1 OOM)
```

`recommend_space` returns *both* the recommendation and the actual span, so
the decision is auditable and reproducible.

## Visualisation (opt-in)

`clusterscaler.plotting` provides two diagnostic plots aimed at downstream
scientific users — designed to make the design space and BO suggestions
legible without requiring the viewer to understand alpha-space.

Install the optional `plotting` extra (matplotlib):

```bash
pip install "clusterscaler[plotting]"
```

### Per-compound design-space plot

One row per compound, with each cluster expanded into its constituent
compounds.  Shows the cluster's reachable range, the observed samples,
sample summary stats, the reference (medians), and any suggested
points from a downstream optimiser:

```python
from clusterscaler.plotting import plot_concentration_ranges

fig = plot_concentration_ranges(
    scalers={"cluster_e1": scaler_e1, "Inositol": scaler_inositol},
    samples_alpha={"cluster_e1": lhs_alphas_e1, "Inositol": lhs_alphas_in},
    suggestions_alpha={"cluster_e1": bo_alphas_e1},  # optional
    suggestions_label="BO round 1",
    title="Design space — LHS samples + BO suggestions",
)
fig.savefig("round_1_design.png", dpi=120, bbox_inches="tight")
```

- Sky-blue band = cluster's reachable range for that compound
- Steelblue line + dots = sampled range and individual samples (with optional jitter)
- Green circle = sample median, orange ✕ = sample mean
- Black diamond = the reference (the compound's median from construction)
- Red triangle = suggested point (e.g. BO suggestion for next round)
- Compound labels gain a `[dim_name]` suffix when they belong to a multi-compound cluster

The plot uses a log x-axis by default (concentrations in media optimisation
typically span orders of magnitude); pass `log_x=False` for linear.

### Per-cluster trajectory plot

A single-cluster diagnostic: how does each compound's concentration vary as
alpha sweeps the cluster's reachable range?

```python
from clusterscaler.plotting import plot_cluster_trajectory

fig = plot_cluster_trajectory(scaler_e1)
fig.savefig("cluster_e1_trajectory.png", dpi=120, bbox_inches="tight")
```

In log10 space the compound lines should be **perfectly parallel in log-y**
— that's the defining property of ratio preservation, and a useful visual
sanity check.  The natural alpha (`α = 0` for log10, `α = 1` for linear)
is annotated with a vertical line.

### Design notes

- Both functions take ClusterScaler objects and alpha-sample arrays — no
  CSV column conventions, no Yarrowia-specific assumptions.
- Neither calls `plt.show()`; both return a `matplotlib.figure.Figure`.
  Caller controls display and saving.
- An `ax=` parameter lets you embed plots in larger dashboards.
- Jitter is reproducible: pass a seeded `numpy.random.Generator` via `rng=`.

## Serialisation

Plain JSON-friendly dicts — no pickle. The format carries a version and
convention marker so old artifacts can't be silently misloaded.

```python
d = scaler.to_dict()
# {
#   "version": 1,
#   "convention": "medians-centered",
#   "compounds": [...],
#   "medians": {...},
#   "bounds": {...},
#   "space": "log10",
# }

restored = ClusterScaler.from_dict(d)
assert restored == scaler
```

## Migrating alpha values from a legacy (geomean-centred) workflow

If you have alpha values produced by the original
`MediaOpt-ExperimentGenerator` — saved LHS samples, recorded BO
suggestions, historical experiment labels — they were generated under
the geomean-centred convention.  **Decoding them with a new
`ClusterScaler` directly will produce concentrations that are wrong by
orders of magnitude** for trace-element clusters.

Use the migration helpers to convert them before decoding:

```python
from clusterscaler.migration import (
    migrate_alpha_from_legacy,
    migrate_alphas_from_legacy,
)

# Single value
new_alpha = migrate_alpha_from_legacy(-4.687, scaler_cluster_e1)
concs = scaler_cluster_e1.concentration_from_alpha(new_alpha)

# Batch (e.g. a dict of LHS arrays keyed by dimension)
new_samples = migrate_alphas_from_legacy(legacy_samples, scalers_registry)
new_recipes = decode_alpha_samples(new_samples, scalers_registry)
```

The shift applied is `α_new = α_legacy + (−log10(geomean(medians)))` per
dimension.  For a 1-compound "cluster" representing an individual compound,
this reduces to `α_new = α_legacy − log10(median)`, which correctly maps
the legacy "alpha = log10(concentration)" individual-compound convention.

A reverse helper `migrate_alpha_to_legacy` exists for interoperating with
downstream tooling that still expects geomean-centred alphas.

The migration module is intentionally separate from the core API so this
concern is auditable and can be removed once no legacy data remains in
any downstream pipeline.

## Reproducible example: Yarrowia workflow

`examples/yarrowia_workflow.py` rebuilds the original
`MediaOpt-ExperimentGenerator` `test.py` workflow on the new API:

```bash
python examples/yarrowia_workflow.py --plot
```

It loads the Yarrowia media matrix, computes stats, builds the distance
matrix, runs hierarchical clustering, assigns clusters at thresholds
0.45 (elements) and 0.50 (vitamins), constructs one `ClusterScaler` per
BO dimension, draws 192 LHS samples, decodes them to per-compound
recipes, saves the BO setup as JSON, and renders the design-space plot.

Cluster memberships and decoded concentrations are bit-identical to the
legacy implementation (verified by the parity tests).  The
Yarrowia-specific data-loading logic (compound blacklist, `_YAR` column
filter, `Annotate` requirement) lives in the example, not in the
package — `clusterscaler` itself is domain-agnostic.

## Installation

```bash
git clone <repo>
cd clusterscaler
python -m venv .venv
source .venv/Scripts/activate   # Windows
pip install -e ".[dev]"
pytest
```

Dependencies are `numpy` and `scipy` only. Pandas is **not** a dependency of
the package itself (only of the Yarrowia example, when present).

## License

MIT.
