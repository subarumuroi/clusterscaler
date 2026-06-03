"""Tests for ClusterScaler — math, validation, serialisation, parity."""

from __future__ import annotations

import math

import pytest

from clusterscaler import ClusterScaler, recommend_space


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

@pytest.fixture
def two_compound():
    """Wide-range 2-compound cluster."""
    return ClusterScaler(
        compounds=["KI", "CuSO4"],
        medians={"KI": 1e-4, "CuSO4": 1.3e-4},
    )


@pytest.fixture
def three_compound_bounded():
    """3-compound cluster with explicit per-compound bounds."""
    return ClusterScaler(
        compounds=["Fe", "Mo", "Co"],
        medians={"Fe": 6.7e-3, "Mo": 8.9e-4, "Co": 6.7e-4},
        bounds={
            "Fe": (1e-3, 1e-2),
            "Mo": (1e-4, 1e-3),
            "Co": (5e-5, 5e-4),
        },
    )


@pytest.fixture
def narrow_range_linear():
    """Narrow-range cluster parameterised in linear space."""
    return ClusterScaler(
        compounds=["A", "B"],
        medians={"A": 1.0, "B": 2.0},
        bounds={"A": (0.5, 2.0), "B": (1.0, 4.0)},
        space="linear",
    )


# --------------------------------------------------------------------------- #
# Construction & validation
# --------------------------------------------------------------------------- #

class TestConstruction:

    def test_basic_construction_log10(self, two_compound):
        assert two_compound.compounds == ["KI", "CuSO4"]
        assert two_compound.space == "log10"
        assert two_compound.bounds is None
        assert two_compound.natural_alpha == 0.0

    def test_basic_construction_linear(self, narrow_range_linear):
        assert narrow_range_linear.space == "linear"
        assert narrow_range_linear.natural_alpha == 1.0

    def test_empty_compounds_raises(self):
        with pytest.raises(ValueError, match="non-empty"):
            ClusterScaler(compounds=[], medians={})

    def test_duplicate_compounds_raises(self):
        with pytest.raises(ValueError, match="unique"):
            ClusterScaler(
                compounds=["a", "b", "a"],
                medians={"a": 1.0, "b": 2.0},
            )

    def test_missing_median_raises(self):
        with pytest.raises(ValueError, match="medians missing"):
            ClusterScaler(compounds=["a", "b"], medians={"a": 1.0})

    def test_non_positive_median_raises(self):
        with pytest.raises(ValueError, match="positive"):
            ClusterScaler(compounds=["a", "b"], medians={"a": 1.0, "b": 0.0})
        with pytest.raises(ValueError, match="positive"):
            ClusterScaler(compounds=["a", "b"], medians={"a": 1.0, "b": -1.0})

    def test_unknown_space_raises(self):
        with pytest.raises(ValueError, match="space must be"):
            ClusterScaler(
                compounds=["a"], medians={"a": 1.0}, space="logarithmic"
            )

    def test_ln_no_longer_supported(self):
        """ln was redundant with log10 and was removed."""
        with pytest.raises(ValueError, match="space must be"):
            ClusterScaler(compounds=["a"], medians={"a": 1.0}, space="ln")

    def test_bounds_with_extra_compound_raises(self):
        with pytest.raises(ValueError, match="not in this cluster"):
            ClusterScaler(
                compounds=["a"],
                medians={"a": 1.0},
                bounds={"a": (0.5, 2.0), "b": (1.0, 3.0)},
            )

    def test_bounds_with_inverted_pair_raises(self):
        with pytest.raises(ValueError, match="lo < hi"):
            ClusterScaler(
                compounds=["a"], medians={"a": 1.0}, bounds={"a": (2.0, 1.0)},
            )

    def test_bounds_with_non_positive_raises(self):
        with pytest.raises(ValueError, match="positive"):
            ClusterScaler(
                compounds=["a"], medians={"a": 1.0}, bounds={"a": (0.0, 1.0)},
            )


# --------------------------------------------------------------------------- #
# Medians-centred convention — defining property
# --------------------------------------------------------------------------- #

class TestMediansCenteredConvention:
    """At the natural alpha, every compound sits exactly at its median."""

    def test_log10_alpha_zero_recovers_medians(self, two_compound):
        concs = two_compound.concentration_from_alpha(0.0)
        assert math.isclose(concs["KI"],    1e-4,   rel_tol=1e-15)
        assert math.isclose(concs["CuSO4"], 1.3e-4, rel_tol=1e-15)

    def test_log10_alpha_zero_recovers_medians_three_compound(self, three_compound_bounded):
        concs = three_compound_bounded.concentration_from_alpha(0.0)
        for c, m in three_compound_bounded.medians.items():
            assert math.isclose(concs[c], m, rel_tol=1e-15)

    def test_linear_alpha_one_recovers_medians(self, narrow_range_linear):
        concs = narrow_range_linear.concentration_from_alpha(1.0)
        assert math.isclose(concs["A"], 1.0, rel_tol=1e-15)
        assert math.isclose(concs["B"], 2.0, rel_tol=1e-15)

    def test_natural_alpha_property_matches_convention(self):
        log_sc = ClusterScaler(compounds=["a"], medians={"a": 1.0}, space="log10")
        lin_sc = ClusterScaler(compounds=["a"], medians={"a": 1.0}, space="linear")
        assert log_sc.natural_alpha == 0.0
        assert lin_sc.natural_alpha == 1.0


# --------------------------------------------------------------------------- #
# Core math — ratio preservation
# --------------------------------------------------------------------------- #

class TestRatioPreservation:
    """The defining promise: c_A/c_B is constant across alpha."""

    def test_log10_ratios_preserved(self, three_compound_bounded):
        ref = three_compound_bounded.medians
        ref_ratio = ref["Fe"] / ref["Mo"]
        for alpha in (-2.0, -0.5, 0.0, 0.5, 2.0):
            c = three_compound_bounded.concentration_from_alpha(alpha)
            assert math.isclose(c["Fe"] / c["Mo"], ref_ratio, rel_tol=1e-15)

    def test_linear_ratios_preserved(self, narrow_range_linear):
        ref_ratio = 1.0 / 2.0
        for alpha in (0.5, 1.0, 1.5, 2.0):
            c = narrow_range_linear.concentration_from_alpha(alpha)
            assert math.isclose(c["A"] / c["B"], ref_ratio, rel_tol=1e-15)

    def test_log10_alpha_step_multiplies_by_ten(self, two_compound):
        base = two_compound.concentration_from_alpha(0.0)
        scaled = two_compound.concentration_from_alpha(1.0)
        for c in two_compound.compounds:
            assert math.isclose(scaled[c], base[c] * 10.0, rel_tol=1e-15)

    def test_linear_alpha_doubling_doubles_concentrations(self, narrow_range_linear):
        base = narrow_range_linear.concentration_from_alpha(1.0)
        doubled = narrow_range_linear.concentration_from_alpha(2.0)
        for c in narrow_range_linear.compounds:
            assert math.isclose(doubled[c], base[c] * 2.0, rel_tol=1e-15)


# --------------------------------------------------------------------------- #
# Roundtrip — encode then decode
# --------------------------------------------------------------------------- #

class TestRoundtrip:
    """alpha_for_target(c, concentration_from_alpha(α)[c]) == α."""

    def test_roundtrip_log10(self, three_compound_bounded):
        for alpha in (-2.0, -0.3, 0.0, 0.7, 2.1):
            concs = three_compound_bounded.concentration_from_alpha(alpha)
            for c in three_compound_bounded.compounds:
                recovered = three_compound_bounded.alpha_for_target(c, concs[c])
                assert math.isclose(recovered, alpha, abs_tol=1e-13)

    def test_roundtrip_linear(self, narrow_range_linear):
        for alpha in (0.3, 0.8, 1.0, 1.6, 2.5):
            concs = narrow_range_linear.concentration_from_alpha(alpha)
            for c in narrow_range_linear.compounds:
                recovered = narrow_range_linear.alpha_for_target(c, concs[c])
                assert math.isclose(recovered, alpha, abs_tol=1e-13)

    def test_alpha_for_target_unknown_compound_raises(self, two_compound):
        with pytest.raises(KeyError):
            two_compound.alpha_for_target("nope", 1e-4)

    def test_alpha_for_target_non_positive_raises(self, two_compound):
        with pytest.raises(ValueError, match="positive"):
            two_compound.alpha_for_target("KI", 0.0)


# --------------------------------------------------------------------------- #
# Alpha bounds
# --------------------------------------------------------------------------- #

class TestAlphaBounds:

    def test_no_bounds_returns_none(self, two_compound):
        assert two_compound.alpha_bounds is None

    def test_log10_bounds_match_formula(self, three_compound_bounded):
        bounds = three_compound_bounded.bounds
        medians = three_compound_bounded.medians
        expected_min = min(math.log10(lo / medians[c]) for c, (lo, hi) in bounds.items())
        expected_max = max(math.log10(hi / medians[c]) for c, (lo, hi) in bounds.items())
        amin, amax = three_compound_bounded.alpha_bounds
        assert math.isclose(amin, expected_min, abs_tol=1e-15)
        assert math.isclose(amax, expected_max, abs_tol=1e-15)

    def test_linear_bounds_match_formula(self, narrow_range_linear):
        bounds = narrow_range_linear.bounds
        medians = narrow_range_linear.medians
        expected_min = min(lo / medians[c] for c, (lo, hi) in bounds.items())
        expected_max = max(hi / medians[c] for c, (lo, hi) in bounds.items())
        amin, amax = narrow_range_linear.alpha_bounds
        assert math.isclose(amin, expected_min, abs_tol=1e-15)
        assert math.isclose(amax, expected_max, abs_tol=1e-15)

    def test_natural_alpha_within_bounds(self, three_compound_bounded, narrow_range_linear):
        for sc in (three_compound_bounded, narrow_range_linear):
            amin, amax = sc.alpha_bounds
            assert amin <= sc.natural_alpha <= amax


# --------------------------------------------------------------------------- #
# Multipliers — cluster identity, space-independent
# --------------------------------------------------------------------------- #

class TestMultipliers:

    def test_multipliers_independent_of_space(self):
        log_sc = ClusterScaler(
            compounds=["a", "b"], medians={"a": 2.0, "b": 8.0}, space="log10",
        )
        lin_sc = ClusterScaler(
            compounds=["a", "b"], medians={"a": 2.0, "b": 8.0}, space="linear",
        )
        for c in log_sc.compounds:
            assert math.isclose(log_sc.multipliers[c], lin_sc.multipliers[c], rel_tol=1e-15)

    def test_multipliers_product_equals_one(self, three_compound_bounded):
        product = 1.0
        for v in three_compound_bounded.multipliers.values():
            product *= v
        assert math.isclose(product, 1.0, rel_tol=1e-14)


# --------------------------------------------------------------------------- #
# Legacy-view helpers (reference_geomean, geomean_concentration,
# alpha_as_log10_geomean)
# --------------------------------------------------------------------------- #

class TestLegacyViewHelpers:
    """Confirm the helpers reproduce the legacy alpha = log10(geomean) view."""

    def test_reference_geomean_matches_definition(self, three_compound_bounded):
        meds = list(three_compound_bounded.medians.values())
        expected = math.exp(sum(math.log(v) for v in meds) / len(meds))
        assert math.isclose(
            three_compound_bounded.reference_geomean, expected, rel_tol=1e-15
        )

    def test_geomean_concentration_at_natural_alpha_equals_reference(self, three_compound_bounded):
        """At α = 0 (natural alpha for log10), geomean concentration is the reference."""
        ref = three_compound_bounded.reference_geomean
        got = three_compound_bounded.geomean_concentration(0.0)
        assert math.isclose(got, ref, rel_tol=1e-15)

    def test_geomean_concentration_scales_with_alpha(self, three_compound_bounded):
        """log10 space: 10× per unit alpha."""
        base = three_compound_bounded.geomean_concentration(0.0)
        plus_one = three_compound_bounded.geomean_concentration(1.0)
        assert math.isclose(plus_one, base * 10.0, rel_tol=1e-15)

    def test_geomean_concentration_linear_scales_multiplicatively(self, narrow_range_linear):
        base = narrow_range_linear.geomean_concentration(1.0)
        doubled = narrow_range_linear.geomean_concentration(2.0)
        assert math.isclose(doubled, base * 2.0, rel_tol=1e-15)

    def test_alpha_as_log10_geomean_recovers_legacy_alpha(self, three_compound_bounded):
        """For log10 space, alpha_as_log10_geomean(α) should equal the
        legacy convention's alpha value at the same physical configuration.

        Legacy α corresponds to new α by: α_new = α_legacy − mean_log_m.
        So:  alpha_as_log10_geomean(α_new) == α_new + mean_log_m == α_legacy.
        """
        meds = three_compound_bounded.medians
        mean_log = sum(math.log10(v) for v in meds.values()) / len(meds)
        for alpha_legacy in (-2.0, -0.5, 0.0, 1.5):
            alpha_new = alpha_legacy - mean_log
            recovered_legacy = three_compound_bounded.alpha_as_log10_geomean(alpha_new)
            assert math.isclose(recovered_legacy, alpha_legacy, abs_tol=1e-13)

    def test_helpers_consistent_with_concentration_from_alpha(self, three_compound_bounded):
        """geomean of concentration_from_alpha(α) must equal geomean_concentration(α)."""
        for alpha in (-1.5, 0.0, 0.8):
            concs = three_compound_bounded.concentration_from_alpha(alpha)
            empirical_geomean = math.exp(
                sum(math.log(v) for v in concs.values()) / len(concs)
            )
            reported = three_compound_bounded.geomean_concentration(alpha)
            assert math.isclose(empirical_geomean, reported, rel_tol=1e-14)


# --------------------------------------------------------------------------- #
# recommend_space heuristic
# --------------------------------------------------------------------------- #

class TestRecommendSpace:

    def test_wide_range_picks_log10(self):
        space, span = recommend_space(
            medians={"a": 1e-4, "b": 1e-4},
            bounds={"a": (1e-5, 1e-3), "b": (1e-5, 1e-3)},  # 100x span -> 2 OOM
        )
        assert space == "log10"
        assert math.isclose(span, 2.0, abs_tol=1e-12)

    def test_narrow_range_picks_linear(self):
        space, span = recommend_space(
            medians={"a": 1.0, "b": 2.0},
            bounds={"a": (0.5, 2.0), "b": (1.0, 4.0)},  # 4x span -> 0.6 OOM
        )
        assert space == "linear"
        assert math.isclose(span, math.log10(4.0), abs_tol=1e-12)

    def test_at_threshold_picks_log10(self):
        # Exactly 10x span sits at the threshold and rounds up to log10.
        space, span = recommend_space(
            medians={"a": 1.0},
            bounds={"a": (0.5, 5.0)},
        )
        assert space == "log10"
        assert math.isclose(span, 1.0, abs_tol=1e-12)

    def test_threshold_is_overridable(self):
        # With a stricter threshold, the same cluster is reclassified.
        space, _ = recommend_space(
            medians={"a": 1.0},
            bounds={"a": (0.5, 5.0)},
            threshold_oom=2.0,
        )
        assert space == "linear"

    def test_missing_bounds_raises(self):
        with pytest.raises(ValueError, match="bounds missing"):
            recommend_space(
                medians={"a": 1.0, "b": 2.0},
                bounds={"a": (0.5, 2.0)},
            )


# --------------------------------------------------------------------------- #
# Serialisation
# --------------------------------------------------------------------------- #

class TestSerialisation:

    def test_to_dict_roundtrip(self, three_compound_bounded):
        d = three_compound_bounded.to_dict()
        restored = ClusterScaler.from_dict(d)
        assert restored == three_compound_bounded
        # Spot-check numerical equivalence
        for alpha in (-1.0, 0.0, 1.0):
            o = three_compound_bounded.concentration_from_alpha(alpha)
            r = restored.concentration_from_alpha(alpha)
            for k in o:
                assert math.isclose(o[k], r[k], rel_tol=1e-15)

    def test_to_dict_roundtrip_linear(self, narrow_range_linear):
        d = narrow_range_linear.to_dict()
        restored = ClusterScaler.from_dict(d)
        assert restored == narrow_range_linear
        assert restored.space == "linear"

    def test_to_dict_includes_version_and_convention(self, two_compound):
        d = two_compound.to_dict()
        assert d["version"] == 1
        assert d["convention"] == "medians-centered"

    def test_to_dict_without_bounds_omits_key(self, two_compound):
        d = two_compound.to_dict()
        assert "bounds" not in d
        restored = ClusterScaler.from_dict(d)
        assert restored.bounds is None

    def test_from_dict_rejects_unknown_version(self):
        d = {
            "version": 999,
            "convention": "medians-centered",
            "compounds": ["a"], "medians": {"a": 1.0}, "space": "log10",
        }
        with pytest.raises(ValueError, match="version"):
            ClusterScaler.from_dict(d)

    def test_from_dict_rejects_legacy_convention(self):
        """Old geomean-centred artifacts cannot be silently misloaded."""
        d = {
            "version": 1,
            "convention": "geomean-centered",
            "compounds": ["a"], "medians": {"a": 1.0}, "space": "log10",
        }
        with pytest.raises(ValueError, match="convention"):
            ClusterScaler.from_dict(d)

    def test_from_dict_defaults_space_to_log10(self):
        d = {
            "version": 1, "convention": "medians-centered",
            "compounds": ["a", "b"], "medians": {"a": 1.0, "b": 2.0},
        }
        sc = ClusterScaler.from_dict(d)
        assert sc.space == "log10"

    def test_equality_distinguishes_different_clusters(self):
        a = ClusterScaler(compounds=["x"], medians={"x": 1.0})
        b = ClusterScaler(compounds=["y"], medians={"y": 1.0})
        assert a != b

    def test_equality_distinguishes_spaces(self):
        a = ClusterScaler(compounds=["x"], medians={"x": 1.0}, space="log10")
        b = ClusterScaler(compounds=["x"], medians={"x": 1.0}, space="linear")
        assert a != b


# --------------------------------------------------------------------------- #
# Parity with the original legacy implementation
# --------------------------------------------------------------------------- #

class TestParityWithLegacy:
    """Concentrations must match the legacy (geomean-centred) implementation
    after accounting for the known alpha shift.

    Legacy convention:  c_i(α) = 10^(α + log10(m_i) - mean_log_m)
    New convention:     c_i(β) = m_i × 10^β
    These are equivalent under  β = α − log10(geomean(m))  (i.e. β = α − mean_log_m).
    The package's PROMISE (reachable concentrations and ratios) is identical;
    only the alpha labelling differs by this constant shift per cluster.
    """

    YARROWIA_E2_MEDIANS = {
        "Iron sulphate heptahydrate": 6.684e-3,
        "Sodium molybdate dihydrate": 8.91e-4,
        "Cobalt (II) chloride hexahydrate": 6.68e-4,
    }

    def _mean_log(self, medians):
        return sum(math.log10(v) for v in medians.values()) / len(medians)

    def _legacy_conc(self, medians, alpha_legacy):
        """Legacy formula reproduced verbatim."""
        mean_log = self._mean_log(medians)
        return {
            c: 10.0 ** (alpha_legacy + math.log10(m) - mean_log)
            for c, m in medians.items()
        }

    def test_concentrations_match_legacy_under_alpha_shift(self):
        sc = ClusterScaler(
            compounds=list(self.YARROWIA_E2_MEDIANS),
            medians=self.YARROWIA_E2_MEDIANS,
        )
        mean_log = self._mean_log(self.YARROWIA_E2_MEDIANS)

        for alpha_legacy in (-4.0, -2.8, 0.0, 1.5):
            alpha_new = alpha_legacy - mean_log
            legacy = self._legacy_conc(self.YARROWIA_E2_MEDIANS, alpha_legacy)
            new = sc.concentration_from_alpha(alpha_new)
            for c in legacy:
                assert math.isclose(new[c], legacy[c], rel_tol=1e-14), c

    def test_natural_alpha_recovers_medians_exactly(self):
        """Convention sanity: α=0 in the new package gives back the medians."""
        sc = ClusterScaler(
            compounds=list(self.YARROWIA_E2_MEDIANS),
            medians=self.YARROWIA_E2_MEDIANS,
        )
        concs = sc.concentration_from_alpha(0.0)
        for c, m in self.YARROWIA_E2_MEDIANS.items():
            assert math.isclose(concs[c], m, rel_tol=1e-15)
