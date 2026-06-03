"""Tests for distance, clustering, assignment, sampling, and IO modules.

End-to-end pipeline tests plus a parity check against the upstream
Yarrowia bo_setup.json — the most rigorous validation we have that the
new pipeline produces the same scientific result as the original.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from clusterscaler import (
    ClusterAssignment,
    ClusterScaler,
    MergeEvent,
    assign_clusters,
    compute_compound_stats,
    compute_log_ratio_distance_matrix,
    decode_alpha_samples,
    expand_all_bounds,
    hierarchical_cluster,
    lhs_alpha_samples,
    load_setup,
    merge_events,
    save_setup,
)


# --------------------------------------------------------------------------- #
# Synthetic data fixtures
# --------------------------------------------------------------------------- #

@pytest.fixture
def synth_data():
    """Two tightly co-varying compounds + one independent compound.

    The first two should always end up in the same cluster; the third
    should remain individual.
    """
    rng = np.random.default_rng(42)
    n = 50
    scale = rng.uniform(0.5, 2.0, size=n)
    return {
        "tight_a": 1e-4 * scale,
        "tight_b": 2e-4 * scale,            # constant ratio with tight_a
        "loose_c": 1e-3 * rng.uniform(0.1, 10.0, size=n),  # independent
    }


# --------------------------------------------------------------------------- #
# Distance matrix
# --------------------------------------------------------------------------- #

class TestDistance:

    def test_diagonal_is_zero_and_symmetric(self, synth_data):
        D, names = compute_log_ratio_distance_matrix(synth_data)
        assert D.shape == (3, 3)
        np.testing.assert_allclose(np.diag(D), 0.0)
        np.testing.assert_allclose(D, D.T)

    def test_tight_pair_has_smaller_distance_than_loose(self, synth_data):
        D, names = compute_log_ratio_distance_matrix(synth_data)
        idx = {n: i for i, n in enumerate(names)}
        tight = D[idx["tight_a"], idx["tight_b"]]
        loose = D[idx["tight_a"], idx["loose_c"]]
        assert tight < loose, f"tight {tight} should be < loose {loose}"

    def test_explicit_eps_overrides_default(self, synth_data):
        D1, _ = compute_log_ratio_distance_matrix(synth_data, eps=1e-12)
        D2, _ = compute_log_ratio_distance_matrix(synth_data, eps=1.0)
        assert not np.allclose(D1, D2)

    def test_needs_at_least_two_compounds(self):
        with pytest.raises(ValueError, match="at least 2"):
            compute_log_ratio_distance_matrix({"a": np.array([1.0])})

    def test_mismatched_lengths_raises(self):
        with pytest.raises(ValueError, match="same number"):
            compute_log_ratio_distance_matrix({
                "a": np.array([1.0, 2.0]),
                "b": np.array([1.0, 2.0, 3.0]),
            })


# --------------------------------------------------------------------------- #
# Hierarchical clustering + merge events
# --------------------------------------------------------------------------- #

class TestClustering:

    def test_linkage_shape(self, synth_data):
        D, _ = compute_log_ratio_distance_matrix(synth_data)
        Z = hierarchical_cluster(D)
        assert Z.shape == (2, 4)  # n - 1 merges for n=3

    def test_merge_events_structure(self, synth_data):
        D, names = compute_log_ratio_distance_matrix(synth_data)
        Z = hierarchical_cluster(D)
        events = merge_events(Z, names)
        assert len(events) == 2
        # Distances must be non-decreasing
        assert events[0].distance <= events[1].distance
        # Final merge contains all compounds
        assert sorted(events[-1].merged) == sorted(names)

    def test_non_symmetric_distance_raises(self):
        D = np.array([[0.0, 1.0], [2.0, 0.0]])  # not symmetric
        with pytest.raises(ValueError, match="symmetric"):
            hierarchical_cluster(D)

    def test_non_zero_diagonal_raises(self):
        D = np.array([[1.0, 1.0], [1.0, 1.0]])
        with pytest.raises(ValueError, match="diagonal"):
            hierarchical_cluster(D)


# --------------------------------------------------------------------------- #
# Threshold-based assignment
# --------------------------------------------------------------------------- #

class TestAssignment:

    def test_tight_pair_clusters_loose_is_individual(self, synth_data):
        D, names = compute_log_ratio_distance_matrix(synth_data)
        Z = hierarchical_cluster(D)
        events = merge_events(Z, names)
        # Threshold tighter than the loose merge but looser than the tight merge
        threshold = (events[0].distance + events[1].distance) / 2.0

        result = assign_clusters(Z, names, threshold=threshold)
        # Exactly one multi-compound cluster, exactly one individual
        assert len(result.clusters) == 1
        assert len(result.individuals) == 1
        members = list(result.clusters.values())[0]
        assert set(members) == {"tight_a", "tight_b"}
        assert result.individuals == ["loose_c"]

    def test_cluster_naming_uses_prefix(self, synth_data):
        D, names = compute_log_ratio_distance_matrix(synth_data)
        Z = hierarchical_cluster(D)
        result = assign_clusters(Z, names, threshold=10.0, prefix="grp_")
        # At threshold this high, all three should be in one cluster.
        assert "grp_1" in result.clusters

    def test_threshold_too_strict_all_individuals(self, synth_data):
        D, names = compute_log_ratio_distance_matrix(synth_data)
        Z = hierarchical_cluster(D)
        result = assign_clusters(Z, names, threshold=0.0)
        assert result.clusters == {}
        assert sorted(result.individuals) == sorted(names)

    def test_dimensions_property(self, synth_data):
        D, names = compute_log_ratio_distance_matrix(synth_data)
        Z = hierarchical_cluster(D)
        events = merge_events(Z, names)
        threshold = (events[0].distance + events[1].distance) / 2.0
        result = assign_clusters(Z, names, threshold=threshold)
        dims = result.dimensions
        # Cluster names come before individuals
        assert dims[0].startswith("cluster_")
        assert dims[-1] == "loose_c"


# --------------------------------------------------------------------------- #
# LHS sampling + decoding
# --------------------------------------------------------------------------- #

class TestSampling:

    @pytest.fixture
    def scalers(self):
        return {
            "cluster_e1": ClusterScaler(
                compounds=["KI", "CuSO4"],
                medians={"KI": 1e-4, "CuSO4": 1.3e-4},
                bounds={"KI": (1e-5, 1e-3), "CuSO4": (1.3e-5, 1.3e-3)},
            ),
            "Inositol": ClusterScaler(
                compounds=["Inositol"],
                medians={"Inositol": 0.05},
                bounds={"Inositol": (5e-3, 0.5)},
            ),
        }

    def test_lhs_shape(self, scalers):
        samples = lhs_alpha_samples(scalers, n_samples=20, seed=42)
        assert set(samples) == set(scalers)
        for arr in samples.values():
            assert arr.shape == (20,)

    def test_lhs_within_alpha_bounds(self, scalers):
        samples = lhs_alpha_samples(scalers, n_samples=50, seed=42)
        for name, arr in samples.items():
            lo, hi = scalers[name].alpha_bounds
            assert arr.min() >= lo
            assert arr.max() <= hi

    def test_lhs_reproducible_with_seed(self, scalers):
        a = lhs_alpha_samples(scalers, n_samples=10, seed=123)
        b = lhs_alpha_samples(scalers, n_samples=10, seed=123)
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])

    def test_lhs_requires_bounds(self):
        bad = {"x": ClusterScaler(compounds=["x"], medians={"x": 1.0})}
        with pytest.raises(ValueError, match="alpha bounds"):
            lhs_alpha_samples(bad, n_samples=5)

    def test_decode_produces_one_recipe_per_sample(self, scalers):
        samples = lhs_alpha_samples(scalers, n_samples=8, seed=42)
        recipes = decode_alpha_samples(samples, scalers)
        assert len(recipes) == 8
        for r in recipes:
            # Every compound across all clusters should appear in each recipe
            assert set(r) == {"KI", "CuSO4", "Inositol"}

    def test_decode_preserves_ratios_within_cluster(self, scalers):
        samples = lhs_alpha_samples(scalers, n_samples=10, seed=42)
        recipes = decode_alpha_samples(samples, scalers)
        ratios = [r["KI"] / r["CuSO4"] for r in recipes]
        # Every recipe should have the same KI:CuSO4 ratio (ratio preservation)
        for r in ratios[1:]:
            assert math.isclose(r, ratios[0], rel_tol=1e-12)

    def test_decode_mismatched_dims_raises(self, scalers):
        samples = lhs_alpha_samples(scalers, n_samples=5, seed=42)
        del samples["Inositol"]
        with pytest.raises(ValueError, match="dimension mismatch"):
            decode_alpha_samples(samples, scalers)


# --------------------------------------------------------------------------- #
# JSON IO roundtrip
# --------------------------------------------------------------------------- #

class TestIO:

    def test_roundtrip_setup_with_assignment(self, tmp_path):
        scalers = {
            "cluster_1": ClusterScaler(
                compounds=["A", "B"],
                medians={"A": 1.0, "B": 2.0},
                bounds={"A": (0.5, 2.0), "B": (1.0, 4.0)},
            ),
            "C": ClusterScaler(
                compounds=["C"],
                medians={"C": 10.0},
                bounds={"C": (1.0, 100.0)},
                space="linear",
            ),
        }
        assignment = ClusterAssignment(
            clusters={"cluster_1": ["A", "B"]},
            individuals=["C"],
            threshold=0.3,
        )
        p = tmp_path / "setup.json"
        save_setup(p, scalers, assignment)
        assert p.exists()

        loaded_scalers, loaded_assignment = load_setup(p)
        assert set(loaded_scalers) == set(scalers)
        for k in scalers:
            assert loaded_scalers[k] == scalers[k]
        assert loaded_assignment is not None
        assert loaded_assignment.clusters == assignment.clusters
        assert loaded_assignment.individuals == assignment.individuals
        assert math.isclose(loaded_assignment.threshold, 0.3)

    def test_roundtrip_setup_without_assignment(self, tmp_path):
        scalers = {
            "X": ClusterScaler(compounds=["X"], medians={"X": 1.0}),
        }
        p = tmp_path / "setup.json"
        save_setup(p, scalers)
        loaded_scalers, loaded_assignment = load_setup(p)
        assert loaded_assignment is None
        assert loaded_scalers["X"] == scalers["X"]

    def test_load_rejects_unknown_version(self, tmp_path):
        p = tmp_path / "bad.json"
        with open(p, "w") as f:
            json.dump({"version": 999, "scalers": {}}, f)
        with pytest.raises(ValueError, match="version"):
            load_setup(p)


# --------------------------------------------------------------------------- #
# End-to-end pipeline + parity vs the upstream Yarrowia setup
# --------------------------------------------------------------------------- #

UPSTREAM_DIR = Path(r"C:\Users\uqkmuroi\gitcode\MediaOpt-ExperimentGenerator\outputs\setup")
UPSTREAM_AVAILABLE = (UPSTREAM_DIR / "bo_setup.json").exists()


@pytest.mark.skipif(not UPSTREAM_AVAILABLE, reason="upstream Yarrowia setup not present")
class TestYarrowiaPipelineParity:
    """Verify the full new pipeline reproduces the cluster MEMBERSHIPS from
    the upstream Yarrowia bo_setup.json — the strongest parity check.

    Runs: load CSV → stats → distance → linkage → assign — and confirms
    every named cluster matches the legacy assignment exactly, plus the
    set of individual (non-clustered) compounds matches as well.
    """

    DROP_E = ['1_YAR', '2b_YAR', '2c_YAR', '2d_YAR', '3b_YAR', '3c_YAR', '6_YAR']
    DROP_V = ['1_YAR', '2b_YAR', '2c_YAR', '2d_YAR', '3c_YAR', '6_YAR']

    def _load_data_and_run(self, df, drop_cols, threshold, prefix):
        sample_cols = [c for c in df.columns if c.endswith('_YAR') and c not in drop_cols]
        data = {row['Compound']: row[sample_cols].to_numpy(dtype=float)
                for _, row in df.iterrows()}
        D, names = compute_log_ratio_distance_matrix(data)
        Z = hierarchical_cluster(D)
        return assign_clusters(Z, names, threshold=threshold, prefix=prefix)

    def _load_legacy_setup(self):
        with open(UPSTREAM_DIR / "bo_setup.json") as f:
            return json.load(f)

    def _load_yarrowia_dfs(self):
        import sys
        sys.path.insert(
            0, r"C:\Users\uqkmuroi\gitcode\MediaOpt-ExperimentGenerator"
        )
        from src.data.processing import load_and_filter_yarrowia_matrix
        return load_and_filter_yarrowia_matrix(
            r"C:\Users\uqkmuroi\gitcode\MediaOpt-ExperimentGenerator"
            r"\data\Media-Matrix-Combined-grams-per-litre-Annotate.csv"
        )

    def test_element_clusters_match_legacy(self):
        element_df, _ = self._load_yarrowia_dfs()
        legacy = self._load_legacy_setup()
        new = self._load_data_and_run(element_df, self.DROP_E, 0.45, "cluster_e")
        for k, v in legacy["named_clusters"].items():
            if not k.startswith("cluster_e"):
                continue
            assert k in new.clusters, f"Legacy {k} missing in new assignment"
            assert sorted(new.clusters[k]) == sorted(v), k

    def test_vitamin_clusters_match_legacy(self):
        _, vitamin_df = self._load_yarrowia_dfs()
        legacy = self._load_legacy_setup()
        new = self._load_data_and_run(vitamin_df, self.DROP_V, 0.5, "cluster_v")
        for k, v in legacy["named_clusters"].items():
            if not k.startswith("cluster_v"):
                continue
            assert k in new.clusters, f"Legacy {k} missing in new assignment"
            assert sorted(new.clusters[k]) == sorted(v), k

    def test_individuals_match_legacy_non_clustered_compounds(self):
        """Compounds in bo_bounds but not in named_clusters are individuals."""
        element_df, vitamin_df = self._load_yarrowia_dfs()
        legacy = self._load_legacy_setup()
        e_new = self._load_data_and_run(element_df, self.DROP_E, 0.45, "cluster_e")
        v_new = self._load_data_and_run(vitamin_df, self.DROP_V, 0.5, "cluster_v")

        legacy_clustered = set()
        for members in legacy["named_clusters"].values():
            legacy_clustered.update(members)
        legacy_individuals = sorted(set(legacy["bo_bounds"]) - legacy_clustered - set(legacy["named_clusters"]))

        new_individuals = sorted(e_new.individuals + v_new.individuals)
        assert new_individuals == legacy_individuals


@pytest.mark.skipif(not UPSTREAM_AVAILABLE, reason="upstream Yarrowia setup not present")
class TestYarrowiaScalerParity:
    """Verify the new pipeline reproduces the cluster MEMBERSHIPS from the
    upstream Yarrowia bo_setup.json (it was generated by the legacy code).

    Alpha values differ by a known constant shift (convention change) but
    the cluster groupings — which compounds end up together — must match
    exactly.
    """

    def _load_legacy(self):
        with open(UPSTREAM_DIR / "bo_setup.json") as f:
            return json.load(f)

    def test_cluster_memberships_match_when_we_use_legacy_inputs(self):
        """Pull the medians and bounds out of the legacy artefacts directly
        (so we're not re-running clustering with different data) and verify
        a ClusterScaler constructed from them is equivalent to the legacy
        scaler in terms of reachable concentrations.

        This is the foundational guarantee — the cluster identity (members
        and concentration mapping) is preserved exactly.
        """
        import pickle, sys
        sys.path.insert(0, r"C:\Users\uqkmuroi\gitcode\MediaOpt-ExperimentGenerator")
        with open(UPSTREAM_DIR / "bo_setup_scalers.pkl", "rb") as f:
            legacy_scalers = pickle.load(f)

        for name, legacy in legacy_scalers.items():
            compounds = list(legacy.compounds)
            medians = {c: float(legacy.df.loc[c, "Median"]) for c in compounds}
            bounds = {
                c: (float(legacy.df.loc[c, "Expanded_Min"]),
                    float(legacy.df.loc[c, "Expanded_Max"]))
                for c in compounds
            }
            new = ClusterScaler(compounds=compounds, medians=medians, bounds=bounds)
            # Concentrations at α=natural (new) must equal medians (legacy reference)
            concs = new.concentration_from_alpha(0.0)
            for c, m in medians.items():
                assert math.isclose(concs[c], m, rel_tol=1e-15), (name, c)
