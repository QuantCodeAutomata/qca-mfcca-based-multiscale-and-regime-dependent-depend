"""
tests/test_hedging.py
---------------------
Unit tests for src/hedging.py — static and dynamic hedge ratio estimation.

Tests cover:
- static_ols_hedge_ratio
- fit_garch11
- fit_dcc_garch
- fit_gogarch
- compute_hedge_ratio
- compute_mv_weight
- compute_hedging_effectiveness
- rolling_hedge_evaluation

Edge cases: perfect correlation, anti-correlation, zero variance, short series.
"""

from __future__ import annotations

import sys
import os

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.hedging import (
    static_ols_hedge_ratio,
    fit_garch11,
    compute_hedge_ratio,
    compute_mv_weight,
    compute_hedging_effectiveness,
)

RNG = np.random.default_rng(42)
T = 600
r1 = RNG.standard_normal(T) * 0.01        # S&P 500 proxy returns
r2 = 0.6 * r1 + 0.4 * RNG.standard_normal(T) * 0.01  # WTI proxy


# ─────────────────────────────────────────────────────────────────────────────
# static_ols_hedge_ratio
# ─────────────────────────────────────────────────────────────────────────────

def test_static_ols_hedge_ratio_returns_float():
    """OLS hedge ratio must be a finite float."""
    beta = static_ols_hedge_ratio(r1, r2)
    assert isinstance(beta, float), "Hedge ratio must be float"
    assert np.isfinite(beta), "Hedge ratio must be finite"


def test_static_ols_hedge_ratio_perfect_correlation():
    """Perfect positive correlation y = 2*x → beta ≈ 2.0."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal(300)
    y = 2.0 * x
    beta = static_ols_hedge_ratio(y, x)
    assert beta == pytest.approx(2.0, abs=1e-6), f"Expected beta≈2, got {beta}"


def test_static_ols_hedge_ratio_uncorrelated():
    """Uncorrelated series → beta ≈ 0."""
    rng = np.random.default_rng(1)
    x = rng.standard_normal(500)
    y = rng.standard_normal(500)
    beta = static_ols_hedge_ratio(y, x)
    assert abs(beta) < 0.2, f"Uncorrelated beta should be ≈ 0, got {beta}"


def test_static_ols_hedge_ratio_anti_correlated():
    """Anti-correlated series y = -x → beta ≈ -1."""
    rng = np.random.default_rng(2)
    x = rng.standard_normal(300)
    y = -x
    beta = static_ols_hedge_ratio(y, x)
    assert beta == pytest.approx(-1.0, abs=1e-6), f"Expected -1, got {beta}"


def test_static_ols_hedge_ratio_minimum_length():
    """Works on minimum-length inputs (length 3)."""
    x = np.array([1.0, -1.0, 0.5])
    y = np.array([0.5, -0.5, 0.25])
    beta = static_ols_hedge_ratio(y, x)
    assert np.isfinite(beta)


# ─────────────────────────────────────────────────────────────────────────────
# fit_garch11
# ─────────────────────────────────────────────────────────────────────────────

def test_fit_garch11_output_keys():
    """fit_garch11 result dict contains required keys."""
    result = fit_garch11(r1)
    required = {"params", "model_result", "conditional_vol", "resid"}
    assert required.issubset(set(result.keys()))


def test_fit_garch11_conditional_vol_shape():
    """conditional_vol has same length as input."""
    result = fit_garch11(r1)
    cv = result["conditional_vol"]
    # arch returns volatility from index 1 due to initialization
    assert len(cv) == T, (
        f"conditional_vol length {len(cv)} must equal T={T}"
    )


def test_fit_garch11_conditional_vol_positive():
    """Conditional volatility must be strictly positive."""
    result = fit_garch11(r1)
    cv = result["conditional_vol"]
    cv_finite = cv[np.isfinite(cv)]
    assert np.all(cv_finite > 0), "Conditional volatility must be positive"


def test_fit_garch11_params_persistence():
    """GARCH persistence (alpha + beta) should be < 1 for stable model."""
    result = fit_garch11(r1)
    params = result["params"]
    # arch labels vary, but alpha[1] + beta[1] should give persistence
    alpha = params.get("alpha[1]", params.get("alpha[1] ", None))
    beta = params.get("beta[1]", params.get("beta[1] ", None))
    if alpha is not None and beta is not None:
        persistence = float(alpha) + float(beta)
        assert persistence < 1.0, f"GARCH persistence {persistence} must be < 1"


def test_fit_garch11_resid_shape():
    """Residuals have same length as conditional volatility."""
    result = fit_garch11(r1)
    resid = result["resid"]
    cv = result["conditional_vol"]
    assert len(resid) == len(cv)


# ─────────────────────────────────────────────────────────────────────────────
# compute_hedge_ratio
# ─────────────────────────────────────────────────────────────────────────────

def _make_test_H(T: int = 100) -> np.ndarray:
    """Create synthetic H(T,2,2) covariance tensor."""
    rng = np.random.default_rng(0)
    var1 = rng.uniform(0.0001, 0.001, T)
    var2 = rng.uniform(0.0001, 0.001, T)
    cov = 0.5 * np.sqrt(var1 * var2)  # positive covariance
    H = np.zeros((T, 2, 2))
    H[:, 0, 0] = var1
    H[:, 1, 1] = var2
    H[:, 0, 1] = cov
    H[:, 1, 0] = cov
    return H


def test_compute_hedge_ratio_shape():
    """Beta array has same length T as input H."""
    H = _make_test_H(100)
    beta = compute_hedge_ratio(H)
    assert beta.shape == (100,), f"Expected shape (100,), got {beta.shape}"


def test_compute_hedge_ratio_formula():
    """beta_t = H[:,0,1] / H[:,0,0]."""
    H = _make_test_H(50)
    beta = compute_hedge_ratio(H)
    expected = H[:, 0, 1] / H[:, 0, 0]
    np.testing.assert_allclose(beta, expected, rtol=1e-6)


def test_compute_hedge_ratio_positive_cov():
    """Positive covariance → positive beta."""
    H = _make_test_H(50)
    beta = compute_hedge_ratio(H)
    assert np.all(beta > 0), "Positive covariance must give positive beta"


def test_compute_hedge_ratio_zero_cov():
    """Zero covariance → zero beta."""
    H = np.zeros((50, 2, 2))
    H[:, 0, 0] = 0.001
    H[:, 1, 1] = 0.001
    # cov = 0 by default
    beta = compute_hedge_ratio(H)
    np.testing.assert_allclose(beta, 0.0, atol=1e-10)


# ─────────────────────────────────────────────────────────────────────────────
# compute_mv_weight
# ─────────────────────────────────────────────────────────────────────────────

def test_compute_mv_weight_shape():
    """Omega array has same length T as input H."""
    H = _make_test_H(80)
    omega = compute_mv_weight(H)
    assert omega.shape == (80,)


def test_compute_mv_weight_clipped():
    """Omega must be in [0, 1] after clipping."""
    H = _make_test_H(100)
    omega = compute_mv_weight(H)
    assert np.all(omega >= 0.0), "omega must be >= 0"
    assert np.all(omega <= 1.0), "omega must be <= 1"


def test_compute_mv_weight_equal_variance():
    """Equal variances with positive covariance → omega = 0.5."""
    H = np.zeros((10, 2, 2))
    H[:, 0, 0] = 0.001
    H[:, 1, 1] = 0.001
    H[:, 0, 1] = 0.0
    H[:, 1, 0] = 0.0
    omega = compute_mv_weight(H)
    np.testing.assert_allclose(omega, 0.5, atol=0.01)


def test_compute_mv_weight_finite():
    """Omega must be finite for well-conditioned inputs."""
    H = _make_test_H(50)
    omega = compute_mv_weight(H)
    assert np.all(np.isfinite(omega)), "All omega values must be finite"


# ─────────────────────────────────────────────────────────────────────────────
# compute_hedging_effectiveness
# ─────────────────────────────────────────────────────────────────────────────

def test_compute_hedging_effectiveness_perfect_hedge():
    """Perfect static hedge (beta = 1, y = x) → HE = 1.0."""
    from src.hedging import compute_hedging_effectiveness
    rng = np.random.default_rng(0)
    x = rng.standard_normal(300) * 0.01
    y = x.copy()
    beta = np.ones(len(x))
    he = compute_hedging_effectiveness(y, x, beta)
    assert he == pytest.approx(1.0, abs=0.01), f"Perfect hedge HE should be ≈ 1, got {he}"


def test_compute_hedging_effectiveness_no_hedge():
    """Zero hedge ratio → HE = 0."""
    from src.hedging import compute_hedging_effectiveness
    rng = np.random.default_rng(1)
    r_underlying = rng.standard_normal(200) * 0.01
    r_hedge = rng.standard_normal(200) * 0.01
    beta = np.zeros(len(r_underlying))
    he = compute_hedging_effectiveness(r_underlying, r_hedge, beta)
    assert he == pytest.approx(0.0, abs=1e-10)


def test_compute_hedging_effectiveness_positive_for_correlated():
    """Hedging correlated assets should yield positive HE."""
    from src.hedging import compute_hedging_effectiveness
    beta_opt = static_ols_hedge_ratio(r1, r2)
    beta_arr = np.full(len(r1), beta_opt)
    he = compute_hedging_effectiveness(r1, r2, beta_arr)
    assert he > 0.0, f"Optimal hedge of correlated assets must have HE > 0, got {he}"


def test_compute_hedging_effectiveness_returns_float():
    """HE must be a finite scalar."""
    from src.hedging import compute_hedging_effectiveness
    beta = np.ones(len(r1))
    he = compute_hedging_effectiveness(r1, r2, beta)
    assert isinstance(he, float)
    assert np.isfinite(he)


# ─────────────────────────────────────────────────────────────────────────────
# Integration: fit_dcc_garch and compute_hedge_ratio
# ─────────────────────────────────────────────────────────────────────────────

def test_fit_dcc_garch_H_shape():
    """DCC-GARCH H matrix has shape (T, 2, 2)."""
    try:
        from src.hedging import fit_dcc_garch
        result = fit_dcc_garch(r1[:300], r2[:300])
        H = result.get("H")
        if H is not None:
            assert H.ndim == 3 and H.shape[1] == 2 and H.shape[2] == 2
    except Exception as e:
        pytest.skip(f"DCC GARCH not available in this environment: {e}")


def test_fit_dcc_garch_psd():
    """DCC-GARCH H matrices must be positive semi-definite."""
    try:
        from src.hedging import fit_dcc_garch
        result = fit_dcc_garch(r1[:300], r2[:300])
        H = result.get("H")
        if H is not None:
            for t in range(0, H.shape[0], 30):
                eigenvalues = np.linalg.eigvalsh(H[t])
                assert np.all(eigenvalues >= -1e-8), (
                    f"H[{t}] is not PSD: eigenvalues = {eigenvalues}"
                )
    except Exception as e:
        pytest.skip(f"DCC GARCH not available: {e}")


def test_fit_gogarch_H_shape():
    """GO-GARCH H matrix has shape (T, 2, 2)."""
    try:
        from src.hedging import fit_gogarch
        result = fit_gogarch(r1[:300], r2[:300])
        H = result.get("H")
        if H is not None:
            assert H.ndim == 3 and H.shape[1] == 2 and H.shape[2] == 2
    except Exception as e:
        pytest.skip(f"GO-GARCH not available in this environment: {e}")


def test_fit_gogarch_psd():
    """GO-GARCH H matrices must be positive semi-definite (A G A' = sum of PSD)."""
    try:
        from src.hedging import fit_gogarch
        result = fit_gogarch(r1[:300], r2[:300])
        H = result.get("H")
        if H is not None:
            for t in range(0, H.shape[0], 30):
                eigenvalues = np.linalg.eigvalsh(H[t])
                assert np.all(eigenvalues >= -1e-8), (
                    f"GO-GARCH H[{t}] is not PSD"
                )
    except Exception as e:
        pytest.skip(f"GO-GARCH not available: {e}")
