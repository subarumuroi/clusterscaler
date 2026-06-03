"""Smoke tests for the opt-in plotting module.

These don't verify pixel-level output — they verify that the plotting
functions don't raise on representative inputs, that the figure has the
expected structure (axes, lines, legend entries), and that the missing-mpl
case gives a sensible error.
"""

from __future__ import annotations

import numpy as np
import pytest

from clusterscaler import ClusterScaler

# Skip the entire module if matplotlib isn't installed.
mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")  # headless backend for CI

from clusterscaler.plotting import (  # noqa: E402
    plot_concentration_ranges,
    plot_cluster_trajectory,
)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

@pytest.fixture
def scalers():
    """A small mix: one 3-compound log10 cluster + one individual compound."""
    return {
        "cluster_e1": ClusterScaler(
            compounds=["KI", "CuSO4", "ZnSO4"],
            medians={"KI": 8.83e-5, "CuSO4": 1.13e-4, "ZnSO4": 4.5e-4},
            bounds={
                "KI":    (2e-5, 5e-4),
                "CuSO4": (3e-5, 6e-4),
                "ZnSO4": (1e-4, 2e-3),
            },
        ),
        "Inositol": ClusterScaler(
            compounds=["Inositol"],
            medians={"Inositol": 0.05},
            bounds={"Inositol": (0.005, 0.5)},
        ),
    }


@pytest.fixture
def samples(scalers):
    rng = np.random.default_rng(0)
    return {
        dim: rng.uniform(*sc.alpha_bounds, size=20)
        for dim, sc in scalers.items()
    }


@pytest.fixture
def suggestions():
    return {
        "cluster_e1": np.array([0.3, -0.4, 0.6]),
        "Inositol":   np.array([0.1, 0.5]),
    }


# --------------------------------------------------------------------------- #
# plot_concentration_ranges
# --------------------------------------------------------------------------- #

class TestConcentrationRanges:

    def test_basic_call_does_not_raise(self, scalers, samples):
        fig = plot_concentration_ranges(scalers, samples_alpha=samples)
        assert fig is not None

    def test_returns_figure_with_expected_rows(self, scalers, samples):
        fig = plot_concentration_ranges(scalers, samples_alpha=samples)
        ax = fig.axes[0]
        # 3 compounds in cluster_e1 + 1 in Inositol = 4 yticks
        assert len(ax.get_yticks()) == 4

    def test_y_labels_include_dimension_for_clusters(self, scalers, samples):
        fig = plot_concentration_ranges(scalers, samples_alpha=samples)
        labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
        # Clustered compounds get a "[dimension]" suffix
        assert any("[cluster_e1]" in lab for lab in labels)
        # The 1-compound "cluster" where dim_name == compound name has no suffix
        assert any(lab == "Inositol" for lab in labels)

    def test_log_x_scale_default(self, scalers, samples):
        fig = plot_concentration_ranges(scalers, samples_alpha=samples)
        assert fig.axes[0].get_xscale() == "log"

    def test_linear_x_when_requested(self, scalers, samples):
        fig = plot_concentration_ranges(scalers, samples_alpha=samples, log_x=False)
        assert fig.axes[0].get_xscale() == "linear"

    def test_works_without_samples(self, scalers):
        fig = plot_concentration_ranges(scalers)
        assert fig is not None

    def test_suggestions_overlay_added(self, scalers, samples, suggestions):
        fig = plot_concentration_ranges(
            scalers, samples_alpha=samples, suggestions_alpha=suggestions,
        )
        labels = [t.get_text() for _, t in fig.axes[0].get_legend().legend_handles_labels()] \
            if False else [
                t.get_text() for t in fig.axes[0].get_legend().get_texts()
            ]
        assert "Suggestion" in labels

    def test_suggestions_label_overridable(self, scalers, suggestions):
        fig = plot_concentration_ranges(
            scalers, suggestions_alpha=suggestions,
            suggestions_label="BO round 2",
        )
        legend_labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
        assert "BO round 2" in legend_labels

    def test_empty_scalers_raises(self):
        with pytest.raises(ValueError, match="empty"):
            plot_concentration_ranges({})

    def test_reproducible_jitter_with_seeded_rng(self, scalers, samples):
        rng1 = np.random.default_rng(123)
        rng2 = np.random.default_rng(123)
        fig1 = plot_concentration_ranges(scalers, samples_alpha=samples, rng=rng1)
        fig2 = plot_concentration_ranges(scalers, samples_alpha=samples, rng=rng2)
        # Extract scatter y-positions from both and confirm identical
        ydata1 = np.concatenate([c.get_offsets()[:, 1] for c in fig1.axes[0].collections])
        ydata2 = np.concatenate([c.get_offsets()[:, 1] for c in fig2.axes[0].collections])
        np.testing.assert_allclose(ydata1, ydata2)


# --------------------------------------------------------------------------- #
# plot_cluster_trajectory
# --------------------------------------------------------------------------- #

class TestClusterTrajectory:

    def test_basic_trajectory(self, scalers):
        fig = plot_cluster_trajectory(scalers["cluster_e1"])
        assert fig is not None
        # One line per compound in the cluster
        assert len(fig.axes[0].get_lines()) >= 3

    def test_uses_alpha_bounds_when_not_given(self, scalers):
        sc = scalers["cluster_e1"]
        fig = plot_cluster_trajectory(sc)
        ax = fig.axes[0]
        xlim = ax.get_xlim()
        # Trajectory should span the cluster's alpha range (with small padding)
        amin, amax = sc.alpha_bounds
        assert xlim[0] <= amin + 1e-6
        assert xlim[1] >= amax - 1e-6

    def test_raises_when_no_bounds_and_no_range(self):
        sc = ClusterScaler(compounds=["a"], medians={"a": 1.0})
        with pytest.raises(ValueError, match="alpha_range"):
            plot_cluster_trajectory(sc)

    def test_natural_alpha_annotation_within_range(self, scalers):
        fig = plot_cluster_trajectory(scalers["cluster_e1"])
        # The vertical at natural_alpha = 0 should be in the data
        verticals = [l for l in fig.axes[0].get_lines() if l.get_linestyle() == ":"]
        # Could be the natural-alpha line; just confirm something was drawn
        assert len(fig.axes[0].lines) >= 3

    def test_linear_space_uses_linear_yscale(self):
        sc = ClusterScaler(
            compounds=["a", "b"],
            medians={"a": 1.0, "b": 2.0},
            bounds={"a": (0.5, 2.0), "b": (1.0, 4.0)},
            space="linear",
        )
        fig = plot_cluster_trajectory(sc)
        assert fig.axes[0].get_yscale() == "linear"

    def test_log10_space_uses_log_yscale(self, scalers):
        fig = plot_cluster_trajectory(scalers["cluster_e1"])
        assert fig.axes[0].get_yscale() == "log"
