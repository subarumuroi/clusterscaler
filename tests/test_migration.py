"""Tests for legacy → new alpha migration."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from clusterscaler import (
    ClusterScaler,
    migrate_alpha_from_legacy,
    migrate_alphas_from_legacy,
    migrate_alpha_to_legacy,
)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

@pytest.fixture
def cluster():
    """A 3-compound trace-element cluster like cluster_e2 from Yarrowia."""
    return ClusterScaler(
        compounds=["Fe", "Mo", "Co"],
        medians={"Fe": 6.684e-3, "Mo": 8.91e-4, "Co": 6.68e-4},
    )


@pytest.fixture
def individual():
    """A 1-compound 'cluster' representing an individual compound dimension."""
    return ClusterScaler(
        compounds=["Inositol"],
        medians={"Inositol": 0.05},
    )


def _legacy_concentration(legacy_alpha: float, medians: dict) -> dict:
    """Verbatim legacy formula: c_i = 10^(α + log10(m_i) - mean(log10(m)))."""
    mean_log = sum(math.log10(v) for v in medians.values()) / len(medians)
    return {c: 10.0 ** (legacy_alpha + math.log10(m) - mean_log)
            for c, m in medians.items()}


# --------------------------------------------------------------------------- #
# Single-value migration
# --------------------------------------------------------------------------- #

class TestMigrateAlphaFromLegacy:

    def test_known_shift_value(self, cluster):
        """Shift = -log10(geomean(m)).  For cluster.reference_geomean ≈ 1.6e-3,
        log10(1.6e-3) ≈ -2.79, so shift ≈ +2.79."""
        new = migrate_alpha_from_legacy(0.0, cluster)
        expected_shift = -math.log10(cluster.reference_geomean)
        assert math.isclose(new, expected_shift, abs_tol=1e-15)

    def test_migrated_alpha_decodes_to_legacy_concentrations(self, cluster):
        """The whole point: legacy α → migrated α → new ClusterScaler decode
        must produce the same concentrations as the legacy formula on the
        original α."""
        medians = cluster.medians
        for legacy_alpha in (-5.0, -2.79, 0.0, 1.5):
            new_alpha = migrate_alpha_from_legacy(legacy_alpha, cluster)
            legacy_conc = _legacy_concentration(legacy_alpha, medians)
            new_conc = cluster.concentration_from_alpha(new_alpha)
            for c in medians:
                assert math.isclose(new_conc[c], legacy_conc[c], rel_tol=1e-14)

    def test_individual_compound_shift_equals_minus_log_median(self, individual):
        """For a 1-compound cluster, the shift is -log10(median).  This
        means the legacy 'alpha = log10(concentration)' convention for
        individual compounds also maps correctly."""
        # Legacy α = log10(0.05) = -1.301... gives concentration 0.05.
        # After migration, new α should be 0 (medians-centred natural alpha).
        legacy_alpha = math.log10(0.05)
        new_alpha = migrate_alpha_from_legacy(legacy_alpha, individual)
        assert math.isclose(new_alpha, 0.0, abs_tol=1e-15)

    def test_rejects_non_log10_space(self):
        sc = ClusterScaler(
            compounds=["a"], medians={"a": 1.0}, space="linear",
        )
        with pytest.raises(ValueError, match="log10"):
            migrate_alpha_from_legacy(0.0, sc)

    def test_round_trip_with_to_legacy(self, cluster):
        for legacy in (-3.5, -1.0, 0.0, 0.4):
            new = migrate_alpha_from_legacy(legacy, cluster)
            recovered = migrate_alpha_to_legacy(new, cluster)
            assert math.isclose(recovered, legacy, abs_tol=1e-14)


# --------------------------------------------------------------------------- #
# Batch migration
# --------------------------------------------------------------------------- #

class TestMigrateAlphasFromLegacy:

    def test_batch_shape_and_values(self, cluster, individual):
        scalers = {"trace": cluster, "Inositol": individual}
        legacy = {
            "trace":    np.array([-3.5, -2.79, -2.0]),
            "Inositol": np.array([-2.0, -1.301, -0.5]),
        }
        new = migrate_alphas_from_legacy(legacy, scalers)
        assert set(new) == set(legacy)
        for k in legacy:
            assert new[k].shape == legacy[k].shape

    def test_batch_preserves_decoded_concentrations(self, cluster):
        """Round-trip: legacy → migrated → decode == legacy formula."""
        scalers = {"trace": cluster}
        legacy_alphas = np.array([-4.0, -2.5, 0.0, 1.0])
        legacy = {"trace": legacy_alphas}
        new = migrate_alphas_from_legacy(legacy, scalers)

        medians = cluster.medians
        for i, la in enumerate(legacy_alphas):
            legacy_conc = _legacy_concentration(float(la), medians)
            new_conc = cluster.concentration_from_alpha(float(new["trace"][i]))
            for c in medians:
                assert math.isclose(new_conc[c], legacy_conc[c], rel_tol=1e-14)

    def test_missing_scaler_raises(self, cluster):
        legacy = {"trace": np.array([0.0]), "other": np.array([1.0])}
        with pytest.raises(KeyError, match="other"):
            migrate_alphas_from_legacy(legacy, {"trace": cluster})

    def test_batch_rejects_linear_scaler(self, individual):
        lin = ClusterScaler(compounds=["x"], medians={"x": 1.0}, space="linear")
        scalers = {"x": lin}
        with pytest.raises(ValueError, match="log10"):
            migrate_alphas_from_legacy({"x": np.array([1.0])}, scalers)


# --------------------------------------------------------------------------- #
# Parity vs. the real pickled scalers in the upstream Yarrowia repo
# --------------------------------------------------------------------------- #

UPSTREAM_DIR = Path(
    r"C:\Users\uqkmuroi\gitcode\MediaOpt-ExperimentGenerator\outputs\setup"
)
UPSTREAM_AVAILABLE = (UPSTREAM_DIR / "bo_setup_scalers.pkl").exists()


@pytest.mark.skipif(not UPSTREAM_AVAILABLE, reason="upstream pickled scalers not present")
class TestMigrationVsLegacyPickledScalers:
    """Strongest possible check: take legacy alpha values, decode them with
    the original pickled ClusterScalers, then migrate the alphas and decode
    with the new ClusterScalers built from the same data — concentrations
    must be bit-identical (floating-point noise floor).
    """

    def test_full_parity_across_all_legacy_clusters(self):
        import pickle, sys
        sys.path.insert(
            0, r"C:\Users\uqkmuroi\gitcode\MediaOpt-ExperimentGenerator"
        )
        with open(UPSTREAM_DIR / "bo_setup_scalers.pkl", "rb") as f:
            legacy_scalers = pickle.load(f)

        for name, legacy in legacy_scalers.items():
            compounds = list(legacy.compounds)
            medians = {c: float(legacy.df.loc[c, "Median"]) for c in compounds}
            new = ClusterScaler(compounds=compounds, medians=medians)

            for legacy_alpha in (-5.0, -3.0, -2.0, 0.0, 1.5):
                # Decode with legacy
                legacy_conc = legacy.concentration_from_alpha(legacy_alpha)
                # Migrate then decode with new
                new_alpha = migrate_alpha_from_legacy(legacy_alpha, new)
                new_conc = new.concentration_from_alpha(new_alpha)
                for c in compounds:
                    assert math.isclose(
                        new_conc[c], legacy_conc[c], rel_tol=1e-14
                    ), f"{name} α={legacy_alpha} compound={c}"
