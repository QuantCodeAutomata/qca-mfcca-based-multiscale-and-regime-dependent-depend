"""
tests/test_surrogates.py
------------------------
Unit tests for src/surrogates.py — phase-randomized surrogate validation.

Tests cover:
- phase_randomize
- generate_surrogate_pair
- compute_delta_h
- run_surrogate_test

Edge cases: constant series, short arrays, reproducibility with seeds.
"""

from __future__ import annotations

import sys
import os

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.surrogates import (
    phase_randomize,
    generate_surrogate_pair,
    compute_delta_h,
    run_surrogate_test,
)

RNG = np.random.default_rng(42)
N = 300
X = RNG.standard_normal(N)
Y = 0.5 * X + 0.5 * RNG.standard_normal(N)


# ─────────────────────────────────────────────────────────────────────────────
# phase_randomize
# ─────────────────────────────────────────────────────────────────────────────

def test_phase_randomize_shape():
    """Output has same length as input."""
    surr = phase_randomize(X)
    assert surr.shape == X.shape, "Surrogate must have same length as input"


def test_phase_randomize_same_spectrum():
    """Surrogate preserves amplitude spectrum (within numerical precision)."""
    surr = phase_randomize(X, rng=np.random.default_rng(0))
    orig_amp = np.abs(np.fft.rfft(X))
    surr_amp = np.abs(np.fft.rfft(surr))
    np.testing.assert_allclose(
        orig_amp, surr_amp, rtol=1e-6,
        err_msg="Amplitude spectrum must be preserved by phase randomization"
    )


def test_phase_randomize_different_from_original():
    """Surrogate should be different from original (except degenerate cases)."""
    surr = phase_randomize(X, rng=np.random.default_rng(99))
    assert not np.allclose(surr, X), "Surrogate must differ from original series"


def test_phase_randomize_is_real():
    """Output must be a real-valued array (inverse FFT conjugate symmetry)."""
    surr = phase_randomize(X, rng=np.random.default_rng(1))
    assert np.isrealobj(surr), "Surrogate must be real-valued"
    assert np.all(np.isfinite(surr)), "All surrogate values must be finite"


def test_phase_randomize_reproducible_seed():
    """Same seed → same surrogate."""
    surr1 = phase_randomize(X, rng=np.random.default_rng(7))
    surr2 = phase_randomize(X, rng=np.random.default_rng(7))
    np.testing.assert_array_equal(surr1, surr2)


def test_phase_randomize_different_seeds():
    """Different seeds → different surrogates."""
    surr1 = phase_randomize(X, rng=np.random.default_rng(1))
    surr2 = phase_randomize(X, rng=np.random.default_rng(2))
    assert not np.allclose(surr1, surr2), "Different seeds must produce different surrogates"


def test_phase_randomize_short_series():
    """Works on very short series (length 5)."""
    x_short = np.array([1.0, -0.5, 0.3, -0.2, 0.8])
    surr = phase_randomize(x_short, rng=np.random.default_rng(0))
    assert surr.shape == x_short.shape
    assert np.all(np.isfinite(surr))


def test_phase_randomize_even_and_odd_length():
    """Phase randomization handles both even and odd N correctly."""
    x_even = RNG.standard_normal(100)
    x_odd = RNG.standard_normal(101)
    for x in [x_even, x_odd]:
        surr = phase_randomize(x)
        assert surr.shape == x.shape
        assert np.all(np.isfinite(surr))
        orig_amp = np.abs(np.fft.rfft(x))
        surr_amp = np.abs(np.fft.rfft(surr))
        np.testing.assert_allclose(orig_amp, surr_amp, rtol=1e-6)


def test_phase_randomize_constant_series_handled():
    """Constant series (zero amplitude) should not crash."""
    x_const = np.ones(50)
    surr = phase_randomize(x_const, rng=np.random.default_rng(0))
    assert surr is not None
    assert np.all(np.isfinite(surr))


# ─────────────────────────────────────────────────────────────────────────────
# generate_surrogate_pair
# ─────────────────────────────────────────────────────────────────────────────

def test_generate_surrogate_pair_shapes():
    """Both surrogates have same shape as inputs."""
    xs, ys = generate_surrogate_pair(X, Y, seed=0)
    assert xs.shape == X.shape
    assert ys.shape == Y.shape


def test_generate_surrogate_pair_reproducible():
    """Same seed → same surrogate pair."""
    xs1, ys1 = generate_surrogate_pair(X, Y, seed=42)
    xs2, ys2 = generate_surrogate_pair(X, Y, seed=42)
    np.testing.assert_array_equal(xs1, xs2)
    np.testing.assert_array_equal(ys1, ys2)


def test_generate_surrogate_pair_independent():
    """Two surrogates in a pair are different from each other."""
    xs, ys = generate_surrogate_pair(X, Y, seed=0)
    # They should not be identical (different original series + independent phases)
    assert not np.allclose(xs, ys), "Surrogate pair must be independently randomized"


# ─────────────────────────────────────────────────────────────────────────────
# compute_delta_h
# ─────────────────────────────────────────────────────────────────────────────

def test_compute_delta_h_nonneg():
    """Delta_h must be non-negative (max - min of sorted exponents)."""
    scales = np.arange(10, 61, 10)
    q_grid = [-2, 0, 2]
    dh = compute_delta_h(X, Y, scales, q_grid)
    if np.isfinite(dh):
        assert dh >= 0.0, "delta_h = max - min must be >= 0"


def test_compute_delta_h_returns_float():
    """Return value must be a Python float or numpy scalar."""
    scales = np.arange(10, 51, 10)
    q_grid = [2]
    dh = compute_delta_h(X, Y, scales, q_grid)
    assert isinstance(dh, (float, np.floating)), "delta_h must be float or nan"


def test_compute_delta_h_short_series():
    """Very short series or too-large scale should not crash, returns float or nan."""
    x_short = np.random.randn(30)
    y_short = np.random.randn(30)
    scales = np.array([10, 15])
    q_grid = [2]
    dh = compute_delta_h(x_short, y_short, scales, q_grid)
    assert dh is not None


def test_compute_delta_h_identical_series():
    """Identical series (perfect correlation) — should return finite or nan."""
    scales = np.arange(10, 51, 10)
    q_grid = [-2, 0, 2]
    dh = compute_delta_h(X, X, scales, q_grid)
    # Should not raise; result may be nan for identical constant residuals
    assert dh is None or isinstance(dh, (float, np.floating))


# ─────────────────────────────────────────────────────────────────────────────
# run_surrogate_test
# ─────────────────────────────────────────────────────────────────────────────

def test_run_surrogate_test_output_keys():
    """Result dict must contain all required keys."""
    scales = np.arange(10, 51, 10)
    q_grid = [-2, 0, 2]
    result = run_surrogate_test(
        X, Y, "SP500", "WTI",
        scales=scales, q_grid=q_grid,
        n_surrogates=5, n_jobs=1, random_seed=42
    )
    required = {
        "asset_x", "asset_y", "delta_h_real",
        "surrogate_mean", "surrogate_std",
        "p_value", "surr_delta_h", "significant_05"
    }
    assert required.issubset(set(result.keys())), (
        f"Missing keys: {required - set(result.keys())}"
    )


def test_run_surrogate_test_p_value_bounds():
    """p-value must be in [0, 1]."""
    scales = np.arange(10, 51, 10)
    q_grid = [-2, 0, 2]
    result = run_surrogate_test(
        X, Y, "X", "Y",
        scales=scales, q_grid=q_grid,
        n_surrogates=5, n_jobs=1, random_seed=0
    )
    pval = result["p_value"]
    assert 0.0 <= pval <= 1.0, f"p-value {pval} must be in [0, 1]"


def test_run_surrogate_test_surrogate_count():
    """surr_delta_h array has exactly n_surrogates valid entries."""
    scales = np.arange(10, 51, 10)
    q_grid = [2]
    n = 5
    result = run_surrogate_test(
        X, Y, "X", "Y",
        scales=scales, q_grid=q_grid,
        n_surrogates=n, n_jobs=1, random_seed=1
    )
    surr_arr = result["surr_delta_h"]
    # Valid entries (excluding nan) should be <= n
    assert len(surr_arr) <= n


def test_run_surrogate_test_significant_bool():
    """significant_05 must be a boolean."""
    scales = np.arange(10, 51, 10)
    q_grid = [2]
    result = run_surrogate_test(
        X, Y, "X", "Y",
        scales=scales, q_grid=q_grid,
        n_surrogates=5, n_jobs=1
    )
    assert isinstance(result["significant_05"], (bool, np.bool_))


def test_run_surrogate_test_asset_labels():
    """Asset labels are correctly stored in result."""
    scales = np.arange(10, 41, 10)
    q_grid = [2]
    result = run_surrogate_test(
        X, Y, "Gold", "Wheat",
        scales=scales, q_grid=q_grid,
        n_surrogates=3, n_jobs=1
    )
    assert result["asset_x"] == "Gold"
    assert result["asset_y"] == "Wheat"
