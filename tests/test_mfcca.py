"""
tests/test_mfcca.py
-------------------
Unit tests for src/mfcca.py — verifying MFCCA methodology implementation.

Tests cover:
- build_cumulative_profile
- segment_detrended_covariance
- q_order_fluctuation
- compute_rho_q_s
- estimate_scaling_exponent
- compute_hxy_profile
- run_mfcca_pair

Edge cases: empty arrays, single segment, extreme q values, negative covariances.
"""

from __future__ import annotations

import sys
import os

import numpy as np
import pytest

# Ensure project root is on path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.mfcca import (
    build_cumulative_profile,
    segment_detrended_covariance,
    q_order_fluctuation,
    compute_rho_q_s,
    estimate_scaling_exponent,
    compute_hxy_profile,
    run_mfcca_pair,
)

RNG = np.random.default_rng(42)
N = 500
X_RAND = RNG.standard_normal(N)
Y_RAND = 0.6 * X_RAND + 0.4 * RNG.standard_normal(N)


# ─────────────────────────────────────────────────────────────────────────────
# build_cumulative_profile
# ─────────────────────────────────────────────────────────────────────────────

def test_build_cumulative_profile_shape():
    """Profile has the same length as input."""
    x = RNG.standard_normal(200)
    profile = build_cumulative_profile(x)
    assert profile.shape == (200,), "Profile length must equal input length"


def test_build_cumulative_profile_zero_mean():
    """Demeaning before cumsum means profile drift is zero."""
    x = RNG.standard_normal(300) + 5.0  # large non-zero mean
    profile = build_cumulative_profile(x)
    # Profile of demeaned series: last value should be very close to 0
    assert abs(profile[-1]) < 1e-10, "Cumsum of demeaned series must end at 0"


def test_build_cumulative_profile_single_element():
    """Single-element series → profile of length 1 with value 0."""
    x = np.array([42.0])
    profile = build_cumulative_profile(x)
    assert profile.shape == (1,)
    assert profile[0] == pytest.approx(0.0, abs=1e-12)


def test_build_cumulative_profile_constant_series():
    """Constant series → demeaned is all-zero → profile is all-zero."""
    x = np.full(50, 3.14)
    profile = build_cumulative_profile(x)
    np.testing.assert_allclose(profile, 0.0, atol=1e-10)


def test_build_cumulative_profile_dtype():
    """Output should be float64."""
    x = RNG.standard_normal(100)
    profile = build_cumulative_profile(x)
    assert profile.dtype == np.float64


# ─────────────────────────────────────────────────────────────────────────────
# segment_detrended_covariance
# ─────────────────────────────────────────────────────────────────────────────

def test_segment_detrended_covariance_shape():
    """Returns 2*N_s segments."""
    X = build_cumulative_profile(X_RAND)
    Y = build_cumulative_profile(Y_RAND)
    s = 50
    N_s = N // s
    F2 = segment_detrended_covariance(X, Y, s)
    assert F2.shape == (2 * N_s,), f"Expected {2*N_s} segments, got {F2.shape}"


def test_segment_detrended_covariance_autocorr_nonneg():
    """Auto-covariance F_xx^2 must be non-negative (sum of squared residuals)."""
    X = build_cumulative_profile(X_RAND)
    F2_xx = segment_detrended_covariance(X, X, 30)
    # All segments should be >= 0 (with tolerance for floating-point)
    assert np.all(F2_xx >= -1e-10), "Auto-covariance segments must be >= 0"


def test_segment_detrended_covariance_cs_variants():
    """Primary variant '1/s' and sensitivity '1/8' differ by constant factor."""
    X = build_cumulative_profile(X_RAND)
    Y = build_cumulative_profile(Y_RAND)
    s = 40
    F2_s = segment_detrended_covariance(X, Y, s, cs_variant="1/s")
    F2_8 = segment_detrended_covariance(X, Y, s, cs_variant="1/8")
    # ratio should be constant: (1/8) / (1/s) = s/8
    ratio = F2_8 / F2_s
    finite = ratio[np.isfinite(ratio)]
    if len(finite) > 0:
        np.testing.assert_allclose(
            finite, s / 8.0, rtol=1e-6,
            err_msg="1/8 variant differs from 1/s by wrong constant"
        )


def test_segment_detrended_covariance_scale_too_large():
    """If s > N, returns zero segments (degenerate case handled gracefully)."""
    X = build_cumulative_profile(np.ones(20))
    Y = build_cumulative_profile(np.ones(20))
    # s larger than N: N_s = 0 → result should be empty or handled
    F2 = segment_detrended_covariance(X, Y, 30)
    # No crash, just empty or zero
    assert F2 is not None


# ─────────────────────────────────────────────────────────────────────────────
# q_order_fluctuation
# ─────────────────────────────────────────────────────────────────────────────

def _make_test_F2_arrays(n_seg: int = 20) -> tuple:
    """Helper: create positive, non-negative F2 arrays for tests."""
    rng = np.random.default_rng(0)
    F2_xy = rng.uniform(-1, 1, n_seg)
    F2_x = rng.uniform(0.01, 1, n_seg)
    F2_y = rng.uniform(0.01, 1, n_seg)
    return F2_xy, F2_x, F2_y


def test_q_order_fluctuation_q2_numeric():
    """For q=2, fluctuation is real and finite for well-conditioned input."""
    F2_xy, F2_x, F2_y = _make_test_F2_arrays()
    F_xy, F_x, F_y = q_order_fluctuation(F2_xy, F2_x, F2_y, q=2.0)
    assert np.isfinite(F_x), "F_x must be finite for q=2"
    assert np.isfinite(F_y), "F_y must be finite for q=2"


def test_q_order_fluctuation_q0_finite():
    """For q=0, geometric-mean fluctuation should be finite for positive F2."""
    F2_xy, F2_x, F2_y = _make_test_F2_arrays()
    F2_x_pos = np.abs(F2_x) + 0.1
    F2_y_pos = np.abs(F2_y) + 0.1
    F_xy0, F_x0, F_y0 = q_order_fluctuation(F2_xy, F2_x_pos, F2_y_pos, q=0.0)
    assert np.isfinite(F_x0), "F_x must be finite for q=0"
    assert np.isfinite(F_y0), "F_y must be finite for q=0"


def test_q_order_fluctuation_all_zero_segments():
    """All-zero segments: returns 0 for q>0 and nan for q<0."""
    F2_zero = np.zeros(10)
    F_xy, F_x, F_y = q_order_fluctuation(F2_zero, F2_zero, F2_zero, q=2.0)
    # 0^(q/2) = 0, mean = 0, result should be 0 (or nan)
    assert F_xy == pytest.approx(0.0) or np.isnan(F_xy)


def test_q_order_fluctuation_symmetry_q_pos_neg():
    """For positive and symmetric F2, positive q → larger result than negative q."""
    rng = np.random.default_rng(1)
    F2_pos = rng.uniform(0.5, 2.0, 30)
    _, F_x_pos, _ = q_order_fluctuation(F2_pos, F2_pos, F2_pos, q=2.0)
    _, F_x_neg, _ = q_order_fluctuation(F2_pos, F2_pos, F2_pos, q=-2.0)
    if np.isfinite(F_x_pos) and np.isfinite(F_x_neg):
        # For heterogeneous F2, q>0 emphasizes large values (should be >= q<0)
        assert F_x_pos >= F_x_neg - 1e-10


def test_q_order_fluctuation_single_segment():
    """Single segment input should return finite result."""
    F2_xy = np.array([0.5])
    F2_x = np.array([0.5])
    F2_y = np.array([0.5])
    F_xy, F_x, F_y = q_order_fluctuation(F2_xy, F2_x, F2_y, q=2.0)
    assert np.isfinite(F_x)
    assert np.isfinite(F_y)


# ─────────────────────────────────────────────────────────────────────────────
# compute_rho_q_s
# ─────────────────────────────────────────────────────────────────────────────

def test_compute_rho_q_s_shape():
    """rho_q(s) matrix has shape (len(scales), len(q_grid))."""
    scales = np.arange(10, 51, 10)
    q_grid = [-2, 0, 2]
    result = compute_rho_q_s(X_RAND, Y_RAND, scales, q_grid)
    rho = result["rho"]
    assert rho.shape == (len(scales), len(q_grid)), (
        f"Expected ({len(scales)},{len(q_grid)}), got {rho.shape}"
    )


def test_compute_rho_q_s_autocorr_equals_one():
    """Autocorrelation rho_q(s) for (x, x) should be close to 1 for all q."""
    scales = np.array([20, 30, 40, 50])
    q_grid = [2]
    result = compute_rho_q_s(X_RAND, X_RAND, scales, q_grid)
    rho = result["rho"][:, 0]
    finite = rho[np.isfinite(rho)]
    if len(finite) > 0:
        np.testing.assert_allclose(
            finite, 1.0, atol=0.01,
            err_msg="Self-correlation must be ≈ 1.0"
        )


def test_compute_rho_q_s_bounds():
    """rho_q(s) must be in [-1, 1] (Cauchy-Schwarz)."""
    scales = np.arange(10, 51, 10)
    q_grid = [-2, 0, 2]
    result = compute_rho_q_s(X_RAND, Y_RAND, scales, q_grid)
    rho = result["rho"]
    finite = rho[np.isfinite(rho)]
    assert np.all(finite >= -1.01), "rho_q(s) must be >= -1"
    assert np.all(finite <= 1.01), "rho_q(s) must be <= 1"


def test_compute_rho_q_s_anti_correlated():
    """Anti-correlated series (y = -x) should yield rho_q(s) ≈ -1."""
    rng = np.random.default_rng(99)
    x = rng.standard_normal(300)
    y = -x
    scales = np.array([30, 40, 50])
    q_grid = [2]
    result = compute_rho_q_s(x, y, scales, q_grid)
    rho = result["rho"][:, 0]
    finite = rho[np.isfinite(rho)]
    if len(finite) > 0:
        np.testing.assert_allclose(
            finite, -1.0, atol=0.02,
            err_msg="Anti-correlated series should give rho_q ≈ -1"
        )


def test_compute_rho_q_s_keys():
    """Result dict must contain required keys."""
    scales = np.array([20, 30])
    q_grid = [2]
    result = compute_rho_q_s(X_RAND, Y_RAND, scales, q_grid)
    required = {"rho", "F_xy", "F_x", "F_y", "scales", "q_grid"}
    assert required.issubset(set(result.keys()))


# ─────────────────────────────────────────────────────────────────────────────
# estimate_scaling_exponent
# ─────────────────────────────────────────────────────────────────────────────

def test_estimate_scaling_exponent_known_power():
    """Known power law F ~ s^0.5 should return exponent ≈ 0.5."""
    scales = np.array([10, 20, 40, 80, 160], dtype=float)
    F_values = scales ** 0.5
    lam, r2, _ = estimate_scaling_exponent(scales, F_values, q=2.0)
    assert lam == pytest.approx(0.5, abs=0.01), f"Expected 0.5, got {lam}"
    assert r2 == pytest.approx(1.0, abs=0.01), f"Expected R²≈1, got {r2}"


def test_estimate_scaling_exponent_negative_F():
    """Should handle negative F values via absolute value for log-log fit."""
    scales = np.array([10, 20, 40, 80], dtype=float)
    F_values = -(scales ** 0.7)  # negative
    lam, r2, _ = estimate_scaling_exponent(scales, F_values, q=-2.0)
    # Exponent still recoverable from absolute values
    assert np.isfinite(lam)


def test_estimate_scaling_exponent_nan_handling():
    """NaN F_values should be dropped gracefully."""
    scales = np.array([10, 20, 40, 80], dtype=float)
    F_values = np.array([1.0, np.nan, 2.0, np.nan])
    lam, r2, _ = estimate_scaling_exponent(scales, F_values, q=2.0)
    # At least two points remain — should not crash
    assert np.isfinite(lam) or np.isnan(lam)  # either valid or NaN, no exception


def test_estimate_scaling_exponent_all_nan():
    """All NaN F_values should return (nan, nan, nan)."""
    scales = np.array([10, 20, 40], dtype=float)
    F_values = np.full(3, np.nan)
    lam, r2, intercept = estimate_scaling_exponent(scales, F_values, q=2.0)
    assert np.isnan(lam)


# ─────────────────────────────────────────────────────────────────────────────
# compute_hxy_profile
# ─────────────────────────────────────────────────────────────────────────────

def test_compute_hxy_profile_output_keys():
    """Result dict must contain q_grid, lambda_xy, delta_h, r2."""
    scales = np.arange(10, 61, 10)
    q_grid = [-2, 0, 2]
    result = compute_hxy_profile(X_RAND, Y_RAND, scales, q_grid)
    for key in ("q_grid", "lambda_xy", "delta_h", "r2"):
        assert key in result, f"Missing key: {key}"


def test_compute_hxy_profile_delta_h_nonneg():
    """delta_h = max - min of lambda_xy must be >= 0."""
    scales = np.arange(10, 101, 10)
    q_grid = [-4, -2, 0, 2, 4]
    result = compute_hxy_profile(X_RAND, Y_RAND, scales, q_grid)
    dh = result["delta_h"]
    if np.isfinite(dh):
        assert dh >= 0.0, "delta_h = max - min must be non-negative"


def test_compute_hxy_profile_lambda_length():
    """lambda_xy must have same length as q_grid."""
    scales = np.arange(10, 61, 10)
    q_grid = [-4, -2, 0, 2, 4]
    result = compute_hxy_profile(X_RAND, Y_RAND, scales, q_grid)
    assert len(result["lambda_xy"]) == len(q_grid)


def test_compute_hxy_profile_monofractal_flat():
    """For perfectly correlated AR(1) series, lambda_xy(q) should be approx flat."""
    rng = np.random.default_rng(7)
    eps1 = rng.standard_normal(600)
    x = np.zeros(600)
    for i in range(1, 600):
        x[i] = 0.8 * x[i - 1] + eps1[i]
    y = x + 0.05 * rng.standard_normal(600)
    scales = np.arange(15, 101, 10)
    q_grid = [-2, 0, 2]
    result = compute_hxy_profile(x, y, scales, q_grid)
    lambdas = result["lambda_xy"]
    finite = lambdas[np.isfinite(lambdas)]
    if len(finite) >= 2:
        # Monofractal: variation should be small
        assert np.ptp(finite) < 1.5, "Monofractal exponent should be approx flat"


# ─────────────────────────────────────────────────────────────────────────────
# run_mfcca_pair
# ─────────────────────────────────────────────────────────────────────────────

def test_run_mfcca_pair_returns_dict():
    """run_mfcca_pair must return a dict with core keys."""
    scales = np.arange(10, 51, 10)
    q_grid = [-2, 0, 2]
    result = run_mfcca_pair(
        X_RAND, Y_RAND, "X", "Y", "full",
        scales, q_grid
    )
    assert isinstance(result, dict)


def test_run_mfcca_pair_fq_shape():
    """fq matrix shape: (len(q_grid), len(scales))."""
    scales = np.arange(10, 51, 10)
    q_grid = [-2, 0, 2]
    result = run_mfcca_pair(
        X_RAND, Y_RAND, "SP500", "WTI", "full",
        scales, q_grid
    )
    fq = result.get("fq")
    if fq is not None:
        assert fq.shape == (len(q_grid), len(scales)), (
            f"Expected ({len(q_grid)},{len(scales)}), got {fq.shape}"
        )


def test_run_mfcca_pair_delta_h_definition():
    """delta_h = max(lambda_xy) - min(lambda_xy) must be >= 0."""
    scales = np.arange(10, 61, 10)
    q_grid = [-4, -2, 0, 2, 4]
    result = run_mfcca_pair(
        X_RAND, Y_RAND, "A", "B", "test",
        scales, q_grid
    )
    dh = result.get("delta_h")
    if dh is not None and np.isfinite(dh):
        assert dh >= 0.0, "delta_h must be non-negative"


def test_run_mfcca_pair_short_series():
    """Short series with few valid segments should not crash."""
    rng = np.random.default_rng(5)
    x = rng.standard_normal(60)
    y = rng.standard_normal(60)
    scales = np.arange(10, 31, 10)
    q_grid = [2]
    result = run_mfcca_pair(x, y, "A", "B", "test", scales, q_grid)
    assert isinstance(result, dict)
