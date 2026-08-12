"""
Dynamic hedging module for the MFCCA project.

Provides static and dynamic hedge ratio estimation (OLS, DCC-GARCH, GO-GARCH),
minimum-variance portfolio weights, hedging effectiveness metrics, and a
rolling out-of-sample evaluation framework.
"""

import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch import arch_model
from scipy.optimize import minimize
from typing import Dict, List, Optional, Tuple

# Scaling factor applied to returns before GARCH fitting for numerical stability.
_GARCH_SCALE = 100.0


# ---------------------------------------------------------------------------
# Static OLS hedge ratio
# ---------------------------------------------------------------------------

def static_ols_hedge_ratio(r_underlying: np.ndarray, r_hedge: np.ndarray) -> float:
    """Estimate the static OLS hedge ratio by regressing r_underlying on r_hedge.

    The hedging model is:
        r_underlying_t = alpha + beta * r_hedge_t + epsilon_t

    The slope coefficient beta_OLS is the minimum-variance hedge ratio under
    the assumption of constant covariance.

    Parameters
    ----------
    r_underlying : np.ndarray
        Return series of the position being hedged (T,).
    r_hedge : np.ndarray
        Return series of the hedging instrument (T,).

    Returns
    -------
    float
        OLS slope coefficient beta_OLS.
    """
    X = sm.add_constant(r_hedge, prepend=True)
    ols_result = sm.OLS(r_underlying, X).fit()
    # Coefficient index 1 is the slope; index 0 is the intercept.
    beta_ols: float = float(ols_result.params[1])
    return beta_ols


# ---------------------------------------------------------------------------
# Univariate GARCH(1,1)
# ---------------------------------------------------------------------------

def fit_garch11(returns: np.ndarray, mean_type: str = "Zero") -> Dict:
    """Fit a GARCH(1,1) model to a univariate return series.

    Uses the two-step procedure recommended by the arch library:
    returns are scaled by 100 before fitting so that parameters are on a
    percentage-point scale, improving numerical stability; outputs are then
    unscaled to match the original units.

    Model specification:
        r_t     = mu_t  (mean_type controls the mean equation)
        sigma_t^2 = omega + alpha * epsilon_{t-1}^2 + beta * sigma_{t-1}^2

    Parameters
    ----------
    returns : np.ndarray
        Univariate return series (T,).
    mean_type : str, optional
        Mean equation type passed to arch_model. Default 'Zero'.

    Returns
    -------
    dict with keys:
        'params'          : pd.Series – fitted GARCH parameters.
        'model_result'    : ARCHModelResult – full arch result object.
        'conditional_vol' : np.ndarray – conditional volatility in original units (T,).
        'resid'           : np.ndarray – residuals in original units (T,).
    """
    scaled = returns * _GARCH_SCALE
    am = arch_model(scaled, mean=mean_type, vol="GARCH", p=1, q=1, dist="Normal")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            res = am.fit(disp="off", show_warning=False)
        except Exception:
            # Convergence failure: re-try with a relaxed optimizer
            try:
                res = am.fit(disp="off", show_warning=False,
                             options={"maxiter": 500, "ftol": 1e-6})
            except Exception as exc:
                raise RuntimeError(
                    f"GARCH(1,1) fitting failed after retry: {exc}"
                ) from exc

    return {
        "params": res.params,
        "model_result": res,
        # Unscale so that outputs are in the same units as the input returns.
        "conditional_vol": res.conditional_volatility / _GARCH_SCALE,
        "resid": res.resid / _GARCH_SCALE,
    }


# ---------------------------------------------------------------------------
# DCC / ADCC-GARCH helpers
# ---------------------------------------------------------------------------

def _build_outer_products(
    e1: np.ndarray, e2: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Pre-compute outer-product arrays for DCC/ADCC dynamics.

    Parameters
    ----------
    e1, e2 : np.ndarray
        Standardised residuals for the two series (T,).

    Returns
    -------
    outer_e : np.ndarray (T, 2, 2)
        e_t * e_t' at each time step.
    outer_n : np.ndarray (T, 2, 2)
        n_t * n_t' where n_t = min(e_t, 0) element-wise (for ADCC).
    """
    T = len(e1)
    outer_e = np.empty((T, 2, 2))
    outer_e[:, 0, 0] = e1 ** 2
    outer_e[:, 0, 1] = e1 * e2
    outer_e[:, 1, 0] = e1 * e2
    outer_e[:, 1, 1] = e2 ** 2

    n1 = np.minimum(e1, 0.0)
    n2 = np.minimum(e2, 0.0)
    outer_n = np.empty((T, 2, 2))
    outer_n[:, 0, 0] = n1 ** 2
    outer_n[:, 0, 1] = n1 * n2
    outer_n[:, 1, 0] = n1 * n2
    outer_n[:, 1, 1] = n2 ** 2

    return outer_e, outer_n


def _dcc_negloglik(
    params: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    Qbar: np.ndarray,
    outer_e: np.ndarray,
    outer_n: Optional[np.ndarray] = None,
    Nbar: Optional[np.ndarray] = None,
) -> float:
    """Compute the negative DCC (or ADCC) log-likelihood.

    DCC dynamics (Engle 2002):
        Q_t = (1-a-b)*Qbar + a*e_{t-1}*e_{t-1}' + b*Q_{t-1}

    ADCC asymmetric extension (Cappiello et al. 2006):
        Q_t += gamma * (n_{t-1}*n_{t-1}' - Nbar)
        where n_t = min(e_t, 0) element-wise.

    The conditional DCC log-likelihood contribution at each t is:
        l_t = -0.5 * [log|R_t| + e_t' R_t^{-1} e_t - e_t' e_t]
            = -0.5 * [log(1-rho_t^2)
                      + (e1_t^2 + e2_t^2 - 2*rho_t*e1_t*e2_t)/(1-rho_t^2)
                      - (e1_t^2 + e2_t^2)]

    Parameters
    ----------
    params : np.ndarray
        [alpha, beta] for DCC or [alpha, beta, gamma] for ADCC.
    e1, e2 : np.ndarray
        Standardised GARCH residuals (T,).
    Qbar : np.ndarray
        Unconditional covariance of standardised residuals (2, 2).
    outer_e : np.ndarray
        Pre-computed e_t * e_t' array (T, 2, 2).
    outer_n : np.ndarray, optional
        Pre-computed n_t * n_t' array for ADCC (T, 2, 2).
    Nbar : np.ndarray, optional
        E[n_t * n_t'] for ADCC (2, 2).

    Returns
    -------
    float
        Negative log-likelihood (to be minimised).
    """
    a = params[0]
    b = params[1]
    gamma = params[2] if len(params) > 2 else 0.0

    # Stationarity constraint enforced via a penalty.
    if a < 0 or b < 0 or gamma < 0 or a + b + 0.5 * gamma >= 1.0:
        return 1e10

    # DCC/ADCC intercept: C = (1-a-b)*Qbar  [- gamma*Nbar for ADCC]
    C = (1.0 - a - b) * Qbar
    if gamma > 0.0 and Nbar is not None:
        C = C - gamma * Nbar

    T = len(e1)
    Q = Qbar.copy()
    neg_loglik = 0.0

    for t in range(1, T):
        # DCC update: Q_t = C + a*e_{t-1}e_{t-1}' + b*Q_{t-1}
        Q = C + a * outer_e[t - 1] + b * Q
        # ADCC asymmetric term
        if gamma > 0.0 and outer_n is not None:
            Q = Q + gamma * outer_n[t - 1]

        q11 = Q[0, 0]
        q22 = Q[1, 1]
        q12 = Q[0, 1]

        if q11 <= 0.0 or q22 <= 0.0:
            return 1e10

        # Conditional correlation: rho_t = Q12 / sqrt(Q11 * Q22)
        rho = q12 / np.sqrt(q11 * q22)
        rho = np.clip(rho, -0.9999, 0.9999)
        det = 1.0 - rho ** 2

        # Bivariate DCC log-likelihood contribution (negative)
        e1t = e1[t]
        e2t = e2[t]
        quad = (e1t ** 2 + e2t ** 2 - 2.0 * rho * e1t * e2t) / det
        neg_loglik += np.log(det) + quad - (e1t ** 2 + e2t ** 2)

    return 0.5 * neg_loglik


def _run_dcc_path(
    a: float,
    b: float,
    gamma: float,
    e1: np.ndarray,
    e2: np.ndarray,
    Qbar: np.ndarray,
    outer_e: np.ndarray,
    outer_n: Optional[np.ndarray] = None,
    Nbar: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute the DCC/ADCC Q and rho paths given estimated parameters.

    Parameters
    ----------
    a, b, gamma : float
        DCC (a, b) and optional ADCC (gamma) parameters.
    e1, e2 : np.ndarray
        Standardised residuals (T,).
    Qbar, outer_e, outer_n, Nbar : as in _dcc_negloglik.

    Returns
    -------
    Q_path : np.ndarray (T, 2, 2) – Q matrix path.
    rho_path : np.ndarray (T,)   – conditional correlation path.
    """
    C = (1.0 - a - b) * Qbar
    if gamma > 0.0 and Nbar is not None:
        C = C - gamma * Nbar

    T = len(e1)
    Q_path = np.empty((T, 2, 2))
    rho_path = np.empty(T)

    Q = Qbar.copy()
    Q_path[0] = Q
    rho_path[0] = np.clip(Q[0, 1] / np.sqrt(Q[0, 0] * Q[1, 1]), -0.9999, 0.9999)

    for t in range(1, T):
        Q = C + a * outer_e[t - 1] + b * Q
        if gamma > 0.0 and outer_n is not None:
            Q = Q + gamma * outer_n[t - 1]
        Q_path[t] = Q
        q11 = max(Q[0, 0], 1e-12)
        q22 = max(Q[1, 1], 1e-12)
        rho_path[t] = np.clip(Q[0, 1] / np.sqrt(q11 * q22), -0.9999, 0.9999)

    return Q_path, rho_path


# ---------------------------------------------------------------------------
# Bivariate DCC / ADCC-GARCH
# ---------------------------------------------------------------------------

# Using custom DCC/ADCC-GARCH — Context7 confirmed arch has no native multivariate DCC.

def fit_dcc_garch(
    r1: np.ndarray, r2: np.ndarray, window: int = 500
) -> Dict:
    """Fit a bivariate DCC-GARCH(1,1) model to two return series.

    Estimation follows the two-step Engle (2002) approach:

    Step 1 – Univariate GARCH: fit GARCH(1,1) to each series independently
              to obtain conditional volatilities sigma1_t, sigma2_t.

    Step 2 – Standardise residuals: e_t = epsilon_t / sigma_t.

    Step 3 – DCC parameter estimation: maximise the DCC log-likelihood over
              (alpha, beta) with the constraint alpha >= 0, beta >= 0,
              alpha + beta < 1.  Optimised with scipy L-BFGS-B.

    Step 4 – Reconstruct conditional covariance:
              Q_t = (1-a-b)*Qbar + a*e_{t-1}e_{t-1}' + b*Q_{t-1}
              R_t = diag(Q_t)^{-1/2} Q_t diag(Q_t)^{-1/2}
              H_t = D_t R_t D_t  where  D_t = diag(sigma1_t, sigma2_t)

    ADCC extension (Cappiello et al. 2006):
        Adds an asymmetric term gamma * n_{t-1}n_{t-1}' to Q_t, where
        n_t = min(e_t, 0) element-wise.  The ADCC uses a third parameter
        gamma >= 0 and the stationarity constraint a + b + 0.5*gamma < 1.

    Parameters
    ----------
    r1 : np.ndarray
        Return series for asset 1 (T,).  Treated as index 0 in H.
    r2 : np.ndarray
        Return series for asset 2 (T,).  Treated as index 1 in H.
    window : int, optional
        Reserved parameter; full in-sample data are always used.

    Returns
    -------
    dict with keys:
        'H'      : np.ndarray (T, 2, 2) – conditional covariance matrices.
        'R'      : np.ndarray (T, 2, 2) – conditional correlation matrices.
        'params' : dict – {'a': float, 'b': float, 'gamma': float}.
        'sigma1' : np.ndarray (T,) – conditional vol for series 1.
        'sigma2' : np.ndarray (T,) – conditional vol for series 2.
    """
    T = len(r1)

    # ------------------------------------------------------------------ #
    # Step 1: fit univariate GARCH(1,1) to each series
    # ------------------------------------------------------------------ #
    garch1 = fit_garch11(r1)
    garch2 = fit_garch11(r2)

    sigma1 = garch1["conditional_vol"]  # original units (T,)
    sigma2 = garch2["conditional_vol"]

    # ------------------------------------------------------------------ #
    # Step 2: standardised residuals (scale-free)
    # ------------------------------------------------------------------ #
    e1 = garch1["resid"] / np.where(sigma1 > 1e-12, sigma1, 1e-12)
    e2 = garch2["resid"] / np.where(sigma2 > 1e-12, sigma2, 1e-12)

    # Unconditional covariance of standardised residuals (Qbar)
    Qbar = np.array(
        [
            [np.mean(e1 ** 2), np.mean(e1 * e2)],
            [np.mean(e1 * e2), np.mean(e2 ** 2)],
        ]
    )

    # Pre-compute outer products for DCC and ADCC dynamics
    outer_e, outer_n = _build_outer_products(e1, e2)
    Nbar = np.array(
        [
            [np.mean(outer_n[:, 0, 0]), np.mean(outer_n[:, 0, 1])],
            [np.mean(outer_n[:, 1, 0]), np.mean(outer_n[:, 1, 1])],
        ]
    )

    # ------------------------------------------------------------------ #
    # Step 3: optimise DCC parameters via L-BFGS-B
    # ------------------------------------------------------------------ #
    dcc_init = np.array([0.05, 0.90])
    dcc_bounds = [(1e-6, None), (1e-6, None)]

    opt_result = minimize(
        _dcc_negloglik,
        dcc_init,
        args=(e1, e2, Qbar, outer_e, None, None),
        method="L-BFGS-B",
        bounds=dcc_bounds,
        options={"maxiter": 200, "ftol": 1e-9},
    )

    if opt_result.success:
        a_hat, b_hat = opt_result.x
    else:
        # Fall back to initial guess on convergence failure
        a_hat, b_hat = 0.05, 0.90

    # ADCC: also optimise for the asymmetric gamma parameter.
    adcc_init = np.array([a_hat, b_hat, 0.05])
    adcc_bounds = [(1e-6, None), (1e-6, None), (1e-6, None)]

    opt_adcc = minimize(
        _dcc_negloglik,
        adcc_init,
        args=(e1, e2, Qbar, outer_e, outer_n, Nbar),
        method="L-BFGS-B",
        bounds=adcc_bounds,
        options={"maxiter": 200, "ftol": 1e-9},
    )

    if opt_adcc.success and opt_adcc.fun < opt_result.fun:
        # Accept ADCC if it delivers a better log-likelihood
        a_hat, b_hat, gamma_hat = opt_adcc.x
    else:
        gamma_hat = 0.0

    # ------------------------------------------------------------------ #
    # Step 4: reconstruct conditional covariances for the full sample
    # ------------------------------------------------------------------ #
    _, rho_path = _run_dcc_path(
        a_hat, b_hat, gamma_hat, e1, e2, Qbar, outer_e, outer_n, Nbar
    )

    # Assemble H_t = D_t R_t D_t
    H = np.empty((T, 2, 2))
    R = np.empty((T, 2, 2))
    for t in range(T):
        rho = rho_path[t]
        s1 = sigma1[t]
        s2 = sigma2[t]
        # Correlation matrix R_t
        R_t = np.array([[1.0, rho], [rho, 1.0]])
        R[t] = R_t
        # Covariance matrix H_t = D_t @ R_t @ D_t
        H[t, 0, 0] = s1 ** 2
        H[t, 0, 1] = rho * s1 * s2
        H[t, 1, 0] = rho * s1 * s2
        H[t, 1, 1] = s2 ** 2

    return {
        "H": H,
        "R": R,
        "params": {"a": float(a_hat), "b": float(b_hat), "gamma": float(gamma_hat)},
        "sigma1": sigma1,
        "sigma2": sigma2,
    }


# ---------------------------------------------------------------------------
# GO-GARCH (PCA-based approximation)
# ---------------------------------------------------------------------------

# Custom GO-GARCH approximation (PCA-based) — Context7 found no Python GO-GARCH library.

def fit_gogarch(r1: np.ndarray, r2: np.ndarray) -> Dict:
    """Fit a bivariate GO-GARCH model using a PCA-based mixing matrix.

    The Generalised Orthogonal GARCH model (van der Weide 2002) decomposes
    a multivariate return vector into latent orthogonal factors via a mixing
    matrix A and then fits univariate GARCH(1,1) to each factor.

    Estimation steps:

    Step 1 – Stack returns: R = [r1, r2] of shape (T, 2).

    Step 2 – PCA decomposition: compute the (2,2) sample covariance matrix,
              extract eigenvectors V and eigenvalues D.
              Mixing matrix A = V @ diag(sqrt(D)), so that A @ A' = Sigma.

    Step 3 – Latent factors: F = R @ (A^{-1})' — shape (T, 2).

    Step 4 – Fit GARCH(1,1) to each factor column.

    Step 5 – Reconstruct conditional covariance:
              G_t = diag(sigma1_t^2, sigma2_t^2)  (factor variances)
              H_t = A @ G_t @ A'

    Parameters
    ----------
    r1 : np.ndarray
        Return series for asset 1 (T,).  Treated as index 0 in H.
    r2 : np.ndarray
        Return series for asset 2 (T,).  Treated as index 1 in H.

    Returns
    -------
    dict with keys:
        'H'      : np.ndarray (T, 2, 2) – conditional covariance matrices.
        'A'      : np.ndarray (2, 2)   – PCA mixing matrix.
        'params' : dict – GARCH parameters for each factor.
    """
    T = len(r1)

    # ------------------------------------------------------------------ #
    # Step 1 & 2: PCA decomposition to find the orthogonal mixing matrix A
    # ------------------------------------------------------------------ #
    R = np.column_stack([r1, r2])           # (T, 2)
    cov_mat = np.cov(R.T)                   # (2, 2) sample covariance

    # Eigen-decomposition: cov_mat = V @ diag(D) @ V'
    eigenvalues, eigenvectors = np.linalg.eigh(cov_mat)
    # Ensure positive eigenvalues (numerical robustness)
    eigenvalues = np.maximum(eigenvalues, 1e-16)

    # Mixing matrix A satisfies A @ A' = cov_mat
    D_sqrt = np.diag(np.sqrt(eigenvalues))
    A = eigenvectors @ D_sqrt              # (2, 2)

    # ------------------------------------------------------------------ #
    # Step 3: extract latent factors  F = R @ (A')^{-1} = R @ inv(A')
    # ------------------------------------------------------------------ #
    A_inv_T = np.linalg.inv(A.T)           # inv(A') = (A^{-1})'
    # Note: R @ A_inv_T  means  for each row r_t: f_t = A^{-1} @ r_t
    F = R @ A_inv_T.T                      # (T, 2)

    # ------------------------------------------------------------------ #
    # Step 4: fit GARCH(1,1) to each factor
    # ------------------------------------------------------------------ #
    garch_f1 = fit_garch11(F[:, 0])
    garch_f2 = fit_garch11(F[:, 1])

    sigma_f1 = garch_f1["conditional_vol"]  # (T,)
    sigma_f2 = garch_f2["conditional_vol"]  # (T,)

    # ------------------------------------------------------------------ #
    # Step 5: reconstruct H_t = A @ G_t @ A'
    # ------------------------------------------------------------------ #
    H = np.empty((T, 2, 2))
    for t in range(T):
        G_t = np.diag([sigma_f1[t] ** 2, sigma_f2[t] ** 2])
        H[t] = A @ G_t @ A.T

    return {
        "H": H,
        "A": A,
        "params": {
            "factor1": garch_f1["params"],
            "factor2": garch_f2["params"],
        },
    }


# ---------------------------------------------------------------------------
# Hedge ratio and minimum-variance weight
# ---------------------------------------------------------------------------

def compute_hedge_ratio(H: np.ndarray) -> np.ndarray:
    """Compute the dynamic minimum-variance hedge ratio from H_t.

    The optimal number of units of the hedge instrument (index 1) to short
    per unit of the underlying (index 0) is:

        beta_t = Cov(r_underlying, r_hedge)_t / Var(r_underlying)_t
               = H_t[0, 1] / H_t[0, 0]

    where index 0 corresponds to S&P 500 (the underlying).

    Parameters
    ----------
    H : np.ndarray
        Time series of conditional covariance matrices, shape (T, 2, 2).
        H[:, 0, 0] = var_underlying, H[:, 0, 1] = conditional covariance.

    Returns
    -------
    np.ndarray
        Hedge ratio beta_t, shape (T,).
    """
    var_underlying = H[:, 0, 0]
    cov_xy = H[:, 0, 1]
    # Avoid division by zero
    beta_t = np.where(np.abs(var_underlying) > 1e-18, cov_xy / var_underlying, 0.0)
    return beta_t


def compute_mv_weight(H: np.ndarray) -> np.ndarray:
    """Compute the minimum-variance portfolio weight for the underlying (index 0).

    For a two-asset portfolio the weight on asset 0 that minimises variance is:

        omega_t = (Var_1 - Cov_{01}) / (Var_0 - 2*Cov_{01} + Var_1)

    where Var_0 = H[:,0,0], Cov_{01} = H[:,0,1], Var_1 = H[:,1,1].

    The weight is clipped to [0, 1] to rule out short-selling.

    Parameters
    ----------
    H : np.ndarray
        Conditional covariance matrices (T, 2, 2).

    Returns
    -------
    np.ndarray
        Minimum-variance weight omega_t for asset 0, clipped to [0, 1], shape (T,).
    """
    var0 = H[:, 0, 0]
    var1 = H[:, 1, 1]
    cov = H[:, 0, 1]

    denom = var0 - 2.0 * cov + var1
    # Avoid division by zero; default to equal weight when denominator is tiny.
    omega_t = np.where(
        np.abs(denom) > 1e-18,
        (var1 - cov) / denom,
        0.5,
    )
    return np.clip(omega_t, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Hedging effectiveness
# ---------------------------------------------------------------------------

def compute_hedging_effectiveness(
    r_underlying: np.ndarray, r_hedge: np.ndarray, beta: np.ndarray
) -> float:
    """Compute the hedging effectiveness (HE) of a dynamic hedge.

    The hedged portfolio return is:
        r_hedged_t = r_underlying_t - beta_t * r_hedge_t

    Hedging effectiveness measures the proportional variance reduction:
        HE = (Var(r_underlying) - Var(r_hedged)) / Var(r_underlying)

    A value of 1 indicates perfect hedging; 0 means no risk reduction.

    Parameters
    ----------
    r_underlying : np.ndarray
        Unhedged return series (T,).
    r_hedge : np.ndarray
        Hedge instrument return series (T,).
    beta : np.ndarray
        Dynamic (or scalar) hedge ratio (T,) or broadcastable to (T,).

    Returns
    -------
    float
        Hedging effectiveness in [−∞, 1].
    """
    r_hedged = r_underlying - beta * r_hedge
    var_unhedged = np.var(r_underlying, ddof=1)
    var_hedged = np.var(r_hedged, ddof=1)
    if var_unhedged < 1e-18:
        return 0.0
    return float((var_unhedged - var_hedged) / var_unhedged)


# ---------------------------------------------------------------------------
# Rolling out-of-sample hedge evaluation
# ---------------------------------------------------------------------------

def rolling_hedge_evaluation(
    r_underlying: pd.Series,
    r_hedge: pd.Series,
    model: str = "OLS",
    rebalance_freq: int = 5,
    init_window: int = 500,
    regime_mask: Optional[pd.Series] = None,
) -> Dict:
    """Evaluate a dynamic hedge strategy in a rolling out-of-sample framework.

    At each rebalance point t (starting at init_window, stepping by
    rebalance_freq), the model is re-estimated on the in-sample data r[0:t],
    the hedge ratio beta and minimum-variance weight omega are computed from
    the one-step-ahead conditional covariance H_{t}, and then held constant
    for the next rebalance_freq trading days.

    Convergence failures fall back to the most recently successful beta/omega.

    Parameters
    ----------
    r_underlying : pd.Series
        Daily return series for the underlying position (T,).
    r_hedge : pd.Series
        Daily return series for the hedging instrument (T,).
    model : str, optional
        Hedging model: 'OLS', 'DCC', or 'GOGARCH'. Default 'OLS'.
    rebalance_freq : int, optional
        Number of days between hedge rebalancing. Default 5.
    init_window : int, optional
        Minimum in-sample estimation window (days). Default 500.
    regime_mask : pd.Series, optional
        Integer regime labels aligned with r_underlying; used to decompose HE
        by market regime. If None, regime decomposition is skipped.

    Returns
    -------
    dict with keys:
        'HE_full'      : float – overall hedging effectiveness (out-of-sample).
        'HE_by_regime' : dict  – {regime_label: HE_float} for each regime.
        'beta_mean'    : float – mean hedge ratio over OOS period.
        'beta_min'     : float – minimum hedge ratio.
        'beta_max'     : float – maximum hedge ratio.
        'omega_mean'   : float – mean MV portfolio weight.
        'betas'        : np.ndarray – full OOS beta series.
        'omegas'       : np.ndarray – full OOS omega series.
    """
    r_u = r_underlying.values.astype(float)
    r_h = r_hedge.values.astype(float)
    T = len(r_u)

    if T <= init_window:
        raise ValueError(
            f"Series length {T} must exceed init_window={init_window}."
        )

    oos_len = T - init_window
    betas = np.zeros(oos_len)
    omegas = np.full(oos_len, 0.5)

    # Fallback values (updated after each successful estimation)
    prev_beta: float = 0.0
    prev_omega: float = 0.5

    # Rebalance points: init_window, init_window+freq, init_window+2*freq, …
    rebalance_points: List[int] = list(range(init_window, T, rebalance_freq))

    for t in rebalance_points:
        r1_in = r_u[:t]
        r2_in = r_h[:t]

        try:
            if model == "OLS":
                beta_t = static_ols_hedge_ratio(r1_in, r2_in)
                # Build a pseudo H from sample covariance to compute omega
                cov_mat = np.cov(np.stack([r1_in, r2_in]))  # (2,2)
                H_s = cov_mat[np.newaxis, :, :]             # (1,2,2)
                omega_t = float(compute_mv_weight(H_s)[0])

            elif model == "DCC":
                result = fit_dcc_garch(r1_in, r2_in)
                H_last = result["H"][-1:, :, :]             # (1,2,2)
                beta_t = float(compute_hedge_ratio(H_last)[0])
                omega_t = float(compute_mv_weight(H_last)[0])

            elif model == "GOGARCH":
                result = fit_gogarch(r1_in, r2_in)
                H_last = result["H"][-1:, :, :]
                beta_t = float(compute_hedge_ratio(H_last)[0])
                omega_t = float(compute_mv_weight(H_last)[0])

            else:
                raise ValueError(f"Unknown model '{model}'. Use 'OLS', 'DCC', or 'GOGARCH'.")

            # Clip extreme hedge ratios (risk-management guard)
            beta_t = np.clip(beta_t, -10.0, 10.0)
            omega_t = np.clip(omega_t, 0.0, 1.0)

            prev_beta = beta_t
            prev_omega = omega_t

        except Exception:
            # Graceful fallback: reuse the last successful ratio
            beta_t = prev_beta
            omega_t = prev_omega

        # Assign to the OOS days covered by this rebalance period
        oos_start = t - init_window
        oos_end = min(oos_start + rebalance_freq, oos_len)
        betas[oos_start:oos_end] = beta_t
        omegas[oos_start:oos_end] = omega_t

    # ------------------------------------------------------------------ #
    # Compute hedging effectiveness over the full OOS period
    # ------------------------------------------------------------------ #
    r_u_oos = r_u[init_window:]
    r_h_oos = r_h[init_window:]
    HE_full = compute_hedging_effectiveness(r_u_oos, r_h_oos, betas)

    # ------------------------------------------------------------------ #
    # Compute HE within each regime
    # ------------------------------------------------------------------ #
    HE_by_regime: Dict = {}
    if regime_mask is not None:
        if isinstance(regime_mask, pd.Series):
            regime_vals = regime_mask.values[init_window:]
        else:
            regime_vals = np.asarray(regime_mask)[init_window:]

        for label in np.unique(regime_vals):
            mask = regime_vals == label
            if mask.sum() < 20:
                # Too few observations for a reliable HE estimate
                continue
            HE_by_regime[int(label)] = compute_hedging_effectiveness(
                r_u_oos[mask], r_h_oos[mask], betas[mask]
            )

    return {
        "HE_full": HE_full,
        "HE_by_regime": HE_by_regime,
        "beta_mean": float(np.mean(betas)),
        "beta_min": float(np.min(betas)),
        "beta_max": float(np.max(betas)),
        "omega_mean": float(np.mean(omegas)),
        "betas": betas,
        "omegas": omegas,
    }
