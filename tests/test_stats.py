"""Tests for stats module (compound statistics + bound expansion)."""

import math

import numpy as np
import pytest

from clusterscaler import (
    CompoundStats,
    compute_compound_stats,
    expand_bounds,
    expand_all_bounds,
)


class TestComputeCompoundStats:

    def test_basic_stats(self):
        data = {"a": np.array([1.0, 2.0, 3.0, 4.0, 5.0])}
        stats = compute_compound_stats(data, treat_zero_as_missing=False)
        s = stats["a"]
        assert s.min == 1.0
        assert s.max == 5.0
        assert s.median == 3.0
        assert s.mean == 3.0
        assert s.n == 5

    def test_treat_zero_as_missing_default(self):
        data = {"a": np.array([0.0, 1.0, 2.0, 0.0, 3.0])}
        stats = compute_compound_stats(data)  # default True
        assert stats["a"].n == 3
        assert stats["a"].min == 1.0

    def test_treat_zero_as_value_when_disabled(self):
        data = {"a": np.array([0.0, 1.0, 2.0])}
        stats = compute_compound_stats(data, treat_zero_as_missing=False)
        assert stats["a"].n == 3
        assert stats["a"].min == 0.0

    def test_nan_handling(self):
        data = {"a": np.array([1.0, np.nan, 3.0])}
        stats = compute_compound_stats(data, treat_zero_as_missing=False)
        assert stats["a"].n == 2
        assert stats["a"].mean == 2.0

    def test_all_missing_raises(self):
        data = {"a": np.array([0.0, 0.0, 0.0])}
        with pytest.raises(ValueError, match="no valid observations"):
            compute_compound_stats(data, treat_zero_as_missing=True)

    def test_preserves_input_order(self):
        data = {"z": np.array([1.0]), "a": np.array([2.0]), "m": np.array([3.0])}
        stats = compute_compound_stats(data, treat_zero_as_missing=False)
        assert list(stats.keys()) == ["z", "a", "m"]


class TestExpandBounds:

    def test_default_factor_expands_symmetrically_in_log(self):
        lo, hi = expand_bounds((1.0, 10.0), factor=0.1)
        # lo / 1.1, hi * 1.1
        assert math.isclose(lo, 1.0 / 1.1, rel_tol=1e-15)
        assert math.isclose(hi, 10.0 * 1.1, rel_tol=1e-15)
        # Symmetric in log space: both sides expand by the same log10(1.1)
        log_expansion_below = math.log10(1.0) - math.log10(lo)
        log_expansion_above = math.log10(hi) - math.log10(10.0)
        assert math.isclose(log_expansion_below, math.log10(1.1), abs_tol=1e-15)
        assert math.isclose(log_expansion_above, math.log10(1.1), abs_tol=1e-15)

    def test_zero_factor_returns_original(self):
        assert expand_bounds((1.0, 10.0), factor=0.0) == (1.0, 10.0)

    def test_non_positive_bounds_raises(self):
        with pytest.raises(ValueError, match="positive"):
            expand_bounds((0.0, 1.0))
        with pytest.raises(ValueError, match="positive"):
            expand_bounds((-1.0, 1.0))

    def test_inverted_bounds_raises(self):
        with pytest.raises(ValueError, match="lo < hi"):
            expand_bounds((2.0, 1.0))

    def test_negative_factor_raises(self):
        with pytest.raises(ValueError, match="non-negative"):
            expand_bounds((1.0, 2.0), factor=-0.1)


class TestExpandAllBounds:

    def test_dict_roundtrip(self):
        bounds = {"a": (1.0, 2.0), "b": (10.0, 100.0)}
        expanded = expand_all_bounds(bounds, factor=0.1)
        assert set(expanded) == set(bounds)
        for k in bounds:
            assert expanded[k] == expand_bounds(bounds[k], 0.1)
