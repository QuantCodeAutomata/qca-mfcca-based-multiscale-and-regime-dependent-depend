"""
mfcca.py
--------
Custom MFCCA Implementation — Context7 found no library equivalent.
Based on: Multifractal Detrended Cross-Correlation Analysis methodology.

References
----------
Kwapien et al. (2015), Phys. Rev. E 92, 052815.
Podobnik & Stanley (2008), Phys. Rev. Lett. 100, 084102.

Public API
----------
build_cumulative_profile(x)
segment_detrended_covariance(X, Y, s, detrend_order, cs_variant)
q_order_fluctuation(F2_xy, F2_x, F2_y, q)
compute_rho_q_s(x, y, scales, q_grid, detrend_order, cs_variant)
estimate_scaling_exponent(scales, F_values, q)
compute_hxy_profile(x, y, scales, q_grid, detrend_order, cs_variant)
run_mfcca_pair(x, y, asset_x, asset_y, regime, scales, q_grid, detrend_order, cs_variant)
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Internal helpers — preserved for backward compatibility with surrogates.py
# ---------------------------------------------------------------------------

def _build_profile(x: np.ndarray) -> np.ndarray:
    """Return the integrated profile of a demeaned series (internal helper)."""
    return np.cumsum(x - np.mean(x))


def _detrend_segment(segment: np.ndarray, order: int) -> np.ndarray:
    """Remove a least-squares polynomial trend from *segment* (internal helper)."""
    n = len(segment)
    if n <= order:
        return np.full(n, np.nan)
    t = np.arange(n, dtype=float)
    coeffs = np.polyfit(t, segment, order)
    return segment - np.polyval(coeffs, t)


def _cross_fluctuation(
    X_seg: np.ndarray,
    Y_seg: np.ndarray,
    detrend_order: int,
    cs_variant: str,
) -> float:
    """Signed cross-fluctuation for a single segment (internal helper)."""
    s = len(X_seg)
    eps_X = _detrend_segment(X_seg, detrend_order)
    eps_Y = _detrend_segment(Y_seg, detrend_order)
    if np.any(np.isnan(eps_X)) or np.any(np.isnan(eps_Y)):
        return np.nan
    raw = float(np.dot(eps_X, eps_Y))
    if cs_variant == "1/s":
        return raw / s
    elif cs_variant in ("1/s2", "1/s^2"):
        return raw / (s * s)
    elif cs_variant == "1/8":
        return raw / 8.0
    else:
        raise ValueError(
            f"Unknown cs_variant '{cs_variant}'. Supported: '1/s', '1/8', '1/s2'."
        )


def _generalised_fluctuation(f2_arr: np.ndarray, q: float) -> float:
    """Generalised fluctuation function (internal helper, backward compat)."""
    valid = f2_arr[np.isfinite(f2_arr)]
    if len(valid) == 0:
        return np.nan
    if q == 0:
        log_abs = np.log(np.abs(valid))
        finite_log = log_abs[np.isfinite(log_abs)]
        if len(finite_log) == 0:
            return np.nan
        return float(np.exp(np.mean(finite_log) / 2.0))
    signs = np.sign(valid)
    abs_f2 = np.abs(valid)
    nonzero = abs_f2 > 0.0
    if not np.any(nonzero):
        return 0.0
    weighted = np.where(nonzero, signs * abs_f2 ** (q / 2.0), 0.0)
    M = float(np.mean(weighted))
    if M == 0.0:
        return 0.0
    return float(np.sign(M) * np.abs(M) ** (1.0 / q))


def _hxy_from_fq(
    fq: np.ndarray, scales: np.ndarray, q_grid: list
) -> np.ndarray:
    """Estimate h_xy(q) from the fluctuation matrix via log-log OLS (internal helper)."""
    log_s = np.log(scales.astype(float))
    h_xy = np.full(len(q_grid), np.nan)
    for qi in range(len(q_grid)):
        abs_fq = np.abs(fq[qi, :])
        log_F = np.where(
            (abs_fq > 0) & np.isfinite(abs_fq), np.log(abs_fq), np.nan
        )
        valid = np.isfinite(log_F)
        if np.sum(valid) < 2:
            continue
        slope, _ = np.polyfit(log_s[valid], log_F[valid], 1)
        h_xy[qi] = slope
    return h_xy


# ---------------------------------------------------------------------------
# 1. build_cumulative_profile
# ---------------------------------------------------------------------------

def build_cumulative_profile(x: np.ndarray) -> np.ndarray:
    """Build the integrated (cumulative-sum) profile of a return series.

    Demeans *x* and computes the cumulative sum:

    .. math::

        X(i) = sum_{k=1}^{i} (x_k - mean(x)),  i = 1, ..., N

    The profile is the starting point for all MFCCA fluctuation calculations.

    Parameters
    ----------
    x : np.ndarray
        One-dimensional array of log-returns of length *N*.

    Returns
    -------
    np.ndarray
        Cumulative-sum profile of length *N* with zero drift.

    Examples
    --------
    >>> import numpy as np
    >>> X = build_cumulative_profile(np.random.randn(200))
    >>> X.shape
    (200,)
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    return np.cumsum(x - np.mean(x))


# ---------------------------------------------------------------------------
# 2. segment_detrended_covariance
# ---------------------------------------------------------------------------

def _residual_maker(s: int, detrend_order: int) -> np.ndarray:
    """Return the (s x s) annihilator matrix M = I - P for polynomial detrending.

    The projection P = Q Q^T where Q is the Q-factor from QR decomposition of
    the Vandermonde matrix V built on t = [0, 1, ..., s-1].

    Parameters
    ----------
    s             : segment length
    detrend_order : polynomial degree

    Returns
    -------
    M : np.ndarray, shape (s, s) — symmetric idempotent residual-maker matrix.
    """
    t = np.arange(s, dtype=float)
    # Vandermonde matrix for polynomial basis [1, t, t^2, ..., t^d]
    V = np.vander(t, N=detrend_order + 1, increasing=True)  # shape (s, d+1)
    # QR decomposition gives orthonormal basis for column space of V
    Q, _ = np.linalg.qr(V, mode="reduced")                  # shape (s, d+1)
    # Projection matrix P = Q Q^T; annihilator M = I - P
    P = Q @ Q.T                                              # shape (s, s)
    return np.eye(s) - P


def segment_detrended_covariance(
    X: np.ndarray,
    Y: np.ndarray,
    s: int,
    detrend_order: int = 2,
    cs_variant: str = "1/s",
) -> np.ndarray:
    """Compute per-segment signed detrended covariances for all 2*N_s windows.

    For profiles *X* and *Y* of length *N*, creates 2*N_s non-overlapping
    windows of width *s*:

    * **Forward** windows  (v = 0 ... N_s-1):
      starting index = v * s
    * **Backward** windows (v = N_s ... 2*N_s-1):
      starting index = N - N_s*s + (v - N_s)*s

    Within each window both profiles are detrended by the annihilator
    matrix M = I - P (where P projects onto the polynomial-of-degree-d
    subspace), then the signed inner product is formed::

        F2_xy(s, v) = c_s * sum_i  X_tilde_v(i) * Y_tilde_v(i)

    where c_s depends on *cs_variant*.

    Parameters
    ----------
    X : np.ndarray
        Cumulative-sum profile of length *N*.
    Y : np.ndarray
        Cumulative-sum profile of length *N* (same *N* as *X*).
    s : int
        Segment length (box size) in samples.
    detrend_order : int, optional
        Polynomial degree for within-box detrending. Default 2 (quadratic).
    cs_variant : str, optional
        Normalisation constant:

        * ``'1/s'``  — divide by *s* (standard MFCCA convention, default).
        * ``'1/8'``  — divide by 8 (robustness sensitivity check).
        * ``'1/s2'`` — divide by s^2 (alternative convention).

    Returns
    -------
    np.ndarray
        Array of shape ``(2*N_s,)`` containing signed detrended covariances.
        Forward windows occupy indices 0...N_s-1; backward windows occupy
        indices N_s...2*N_s-1. Values can be negative (anti-correlated segments).

    Raises
    ------
    ValueError
        If *s* <= *detrend_order*+1 or *cs_variant* is unknown.
        When *N* < *s* (so N_s = 0) an empty array is returned instead of raising.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    N = len(X)

    if len(Y) != N:
        raise ValueError(f"X and Y must have equal length; got {N} vs {len(Y)}.")
    if s <= detrend_order + 1:
        raise ValueError(
            f"Segment length s={s} must be > detrend_order+1={detrend_order + 1}."
        )

    # Normalisation constant c_s
    if cs_variant == "1/s":
        c_s: float = 1.0 / s
    elif cs_variant == "1/8":
        c_s = 1.0 / 8.0
    elif cs_variant in ("1/s2", "1/s^2"):
        c_s = 1.0 / (s * s)
    else:
        raise ValueError(
            f"Unknown cs_variant '{cs_variant}'. Supported: '1/s', '1/8', '1/s2'."
        )

    N_s = N // s        # forward (and backward) segment count
    if N_s < 1:
        return np.empty(0, dtype=np.float64)

    # Annihilator matrix M = I - P, computed once for this (s, order) pair
    M = _residual_maker(s, detrend_order)   # shape (s, s)

    n_total = 2 * N_s
    tail_start = N - N_s * s               # start of the backward pass offset

    # Gather all segments into matrices of shape (n_total, s)
    X_segs = np.empty((n_total, s), dtype=np.float64)
    Y_segs = np.empty((n_total, s), dtype=np.float64)

    for v in range(N_s):
        i0 = v * s
        X_segs[v] = X[i0: i0 + s]
        Y_segs[v] = Y[i0: i0 + s]

    for v in range(N_s):
        i0 = tail_start + v * s
        X_segs[N_s + v] = X[i0: i0 + s]
        Y_segs[N_s + v] = Y[i0: i0 + s]

    # Vectorised detrending: (n_total, s) @ (s, s) -> (n_total, s)
    X_resid = X_segs @ M
    Y_resid = Y_segs @ M

    # Signed covariance per segment — shape (n_total,)
    F2 = c_s * np.sum(X_resid * Y_resid, axis=1)
    return F2


# ---------------------------------------------------------------------------
# 3. q_order_fluctuation
# ---------------------------------------------------------------------------

def q_order_fluctuation(
    F2_xy: np.ndarray,
    F2_x: np.ndarray,
    F2_y: np.ndarray,
    q: float,
) -> tuple:
    """Compute the q-order generalised fluctuation functions F_xy, F_x, F_y.

    For q != 0 the signed-power formula is applied::

        M_xy = (1 / 2N_s) * sum_v  sign(F2_xy_v) * |F2_xy_v|^(q/2)
        F_xy  = sign(M_xy) * |M_xy|^(1/q)

    For q == 0 the logarithmic (geometric-mean) form is used::

        F_xy = exp{ (1 / 2N_s) * sum_v  ln|F2_xy_v| }

    Segments with F2 == 0 are skipped for q == 0 (log undefined) and for
    q < 0 (power diverges); they contribute 0 to the sum for q > 0.

    Parameters
    ----------
    F2_xy : np.ndarray
        Per-segment signed cross-covariances, shape ``(2*N_s,)``. May be
        negative (anti-correlated segments). May contain NaN.
    F2_x : np.ndarray
        Per-segment auto-covariances for *X*, shape ``(2*N_s,)``.
        Non-negative by construction (sum of squared residuals).
    F2_y : np.ndarray
        Per-segment auto-covariances for *Y*, shape ``(2*N_s,)``.
    q : float
        Moment order. Typical range: -4 to +4.

    Returns
    -------
    tuple
        ``(F_xy, F_x, F_y)`` as floats. *F_xy* may be negative.
        *F_x*, *F_y* are non-negative. Any entry is ``np.nan`` if the
        computation is infeasible (e.g. all segments invalid or zero).
    """

    def _gf(arr: np.ndarray, q: float) -> float:
        """Generalised fluctuation for one segment array."""
        finite_mask = np.isfinite(arr)
        valid = arr[finite_mask]
        if len(valid) == 0:
            return np.nan

        if q == 0:
            with np.errstate(divide="ignore"):
                log_abs = np.where(valid != 0.0, np.log(np.abs(valid)), -np.inf)
            finite_logs = log_abs[np.isfinite(log_abs)]
            if len(finite_logs) == 0:
                return np.nan
            # The /2 factor converts log(F2) -> log(F): exp(mean(log|F2|)/2) = geomean(|F|)
            return float(np.exp(np.mean(finite_logs) / 2.0))

        abs_v = np.abs(valid)
        half_q = q / 2.0

        if q < 0:
            # Skip zeros to avoid division by zero in the power
            nonzero = abs_v > 0.0
            if not nonzero.any():
                return np.nan
            signs = np.sign(valid[nonzero])
            with np.errstate(over="ignore", invalid="ignore"):
                powered = signs * abs_v[nonzero] ** half_q
            powered = powered[np.isfinite(powered)]
            if len(powered) == 0:
                return np.nan
            M = float(np.mean(powered))
        else:
            # q > 0: zero segments contribute 0 (0^(q/2) = 0 for q > 0)
            signs = np.sign(valid)
            with np.errstate(over="ignore", invalid="ignore"):
                powered = np.where(abs_v > 0.0, signs * abs_v ** half_q, 0.0)
            M = float(np.mean(powered))

        if M == 0.0:
            return 0.0
        if not np.isfinite(M):
            return np.nan
        return float(np.sign(M) * np.abs(M) ** (1.0 / q))

    F_xy = _gf(F2_xy, q)
    F_x  = _gf(F2_x,  q)
    F_y  = _gf(F2_y,  q)
    return F_xy, F_x, F_y


# ---------------------------------------------------------------------------
# 4. compute_rho_q_s
# ---------------------------------------------------------------------------

def compute_rho_q_s(
    x: np.ndarray,
    y: np.ndarray,
    scales: np.ndarray,
    q_grid: list,
    detrend_order: int = 2,
    cs_variant: str = "1/s",
) -> dict:
    """Compute the q-order detrended cross-correlation coefficient rho_q(s).

    For each box size *s* and moment *q* the detrended cross-correlation
    coefficient is::

        rho_q(s) = F_xy(s, q) / sqrt( F_x(s, q) * F_y(s, q) )

    where F_xy, F_x, F_y are the q-order fluctuation functions obtained from
    :func:`q_order_fluctuation`.  If |F_x * F_y| < 1e-12 the result is set
    to ``np.nan`` to avoid numerical blow-up.

    Parameters
    ----------
    x : np.ndarray
        Log-return series of length *N*.
    y : np.ndarray
        Log-return series of length *N*.
    scales : np.ndarray
        Integer box sizes to evaluate.
    q_grid : list
        Moment orders.
    detrend_order : int, optional
        Polynomial degree for within-box detrending (default 2).
    cs_variant : str, optional
        Normalisation variant — ``'1/s'`` (default), ``'1/8'``, ``'1/s2'``.

    Returns
    -------
    dict
        Keys:

        * ``'rho'``    — ndarray ``(len(scales), len(q_grid))``
        * ``'F_xy'``   — ndarray ``(len(scales), len(q_grid))``
        * ``'F_x'``    — ndarray ``(len(scales), len(q_grid))``
        * ``'F_y'``    — ndarray ``(len(scales), len(q_grid))``
        * ``'scales'`` — the *scales* array
        * ``'q_grid'`` — the *q_grid* list
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    scales = np.asarray(scales, dtype=int)
    n_s = len(scales)
    n_q = len(q_grid)

    # Build integrated profiles once
    X = build_cumulative_profile(x)
    Y = build_cumulative_profile(y)
    N = len(X)

    rho_mat  = np.full((n_s, n_q), np.nan)
    F_xy_mat = np.full((n_s, n_q), np.nan)
    F_x_mat  = np.full((n_s, n_q), np.nan)
    F_y_mat  = np.full((n_s, n_q), np.nan)

    for si, s in enumerate(scales):
        s = int(s)
        # Require segment longer than the polynomial order and N >= s
        if s <= detrend_order + 1 or N < s:
            continue

        try:
            # Cross- and auto-covariance arrays, shape (2*N_s,)
            F2_xy = segment_detrended_covariance(X, Y, s, detrend_order, cs_variant)
            F2_x  = segment_detrended_covariance(X, X, s, detrend_order, cs_variant)
            F2_y  = segment_detrended_covariance(Y, Y, s, detrend_order, cs_variant)
        except (ValueError, np.linalg.LinAlgError):
            continue

        if len(F2_xy) == 0:
            continue

        for qi, q in enumerate(q_grid):
            F_xy, F_x, F_y = q_order_fluctuation(F2_xy, F2_x, F2_y, q)

            F_xy_mat[si, qi] = F_xy
            F_x_mat[si, qi]  = F_x
            F_y_mat[si, qi]  = F_y

            # Detrended cross-correlation coefficient: safeguard near-zero denominator
            denom_sq = (
                (F_x if np.isfinite(F_x) else np.nan)
                * (F_y if np.isfinite(F_y) else np.nan)
            )
            if np.isfinite(denom_sq) and denom_sq >= 1e-12:
                # Clip to [-1, 1]: Cauchy-Schwarz holds in population but
                # finite-sample numerics (especially at small s or negative q)
                # can produce values marginally outside this range.
                rho_mat[si, qi] = np.clip(F_xy / np.sqrt(denom_sq), -1.0, 1.0)

    return {
        "rho":    rho_mat,
        "F_xy":   F_xy_mat,
        "F_x":    F_x_mat,
        "F_y":    F_y_mat,
        "scales": scales,
        "q_grid": q_grid,
    }


# ---------------------------------------------------------------------------
# 5. estimate_scaling_exponent
# ---------------------------------------------------------------------------

def estimate_scaling_exponent(
    scales: np.ndarray,
    F_values: np.ndarray,
    q: float,  # noqa: ARG001 — q reserved for documentation / future use
) -> tuple:
    """Estimate the scaling exponent lambda_q by OLS in log-log space.

    Fits the power-law model::

        log|F_xy(s, q)| = lambda_q * log(s) + intercept

    using ordinary least squares over scales where *F_values* is finite and
    non-zero.

    Parameters
    ----------
    scales : np.ndarray
        Box sizes (positive integers).
    F_values : np.ndarray
        Fluctuation function values at each scale (same length as *scales*).
        NaN and zero entries are excluded from the fit.
    q : float
        Moment order (included for documentation; not used computationally).

    Returns
    -------
    tuple
        ``(lambda_q, r_squared, intercept)`` — scaling exponent, R^2
        coefficient of determination, and OLS intercept. All three are
        ``np.nan`` if fewer than 2 valid data points remain after filtering.
    """
    scales   = np.asarray(scales, dtype=float)
    F_values = np.asarray(F_values, dtype=float)

    abs_F = np.abs(F_values)
    valid = np.isfinite(abs_F) & (abs_F > 0.0) & (scales > 0.0)

    if np.sum(valid) < 2:
        return np.nan, np.nan, np.nan

    log_s = np.log(scales[valid])
    log_F = np.log(abs_F[valid])

    # OLS via numpy polyfit (degree-1 polynomial in log-log space)
    coeffs = np.polyfit(log_s, log_F, 1)
    lambda_q: float  = float(coeffs[0])
    intercept: float = float(coeffs[1])

    # Coefficient of determination R^2
    log_F_hat = lambda_q * log_s + intercept
    ss_res = float(np.sum((log_F - log_F_hat) ** 2))
    ss_tot = float(np.sum((log_F - np.mean(log_F)) ** 2))
    r_squared: float = (1.0 - ss_res / ss_tot) if ss_tot > 0.0 else np.nan

    return lambda_q, r_squared, intercept


# ---------------------------------------------------------------------------
# 6. compute_hxy_profile
# ---------------------------------------------------------------------------

def compute_hxy_profile(
    x: np.ndarray,
    y: np.ndarray,
    scales: np.ndarray,
    q_grid: list,
    detrend_order: int = 2,
    cs_variant: str = "1/s",
) -> dict:
    """Compute the multifractal cross-correlation exponent profile lambda_xy(q).

    Calls :func:`compute_rho_q_s` to obtain the fluctuation matrix
    F_xy(s, q) and then estimates the scaling exponent lambda_xy(q) for
    each moment *q* via OLS regression in log-log space.  The multifractal
    width delta_h = max(lambda_xy) - min(lambda_xy) quantifies the degree of
    multifractality in the cross-correlation structure.

    Parameters
    ----------
    x : np.ndarray
        Log-return series of length *N*.
    y : np.ndarray
        Log-return series of length *N*.
    scales : np.ndarray
        Integer box sizes for the analysis.
    q_grid : list
        Moment orders (e.g. [-4, -3, ..., 4]).
    detrend_order : int, optional
        Polynomial degree for within-box detrending (default 2).
    cs_variant : str, optional
        Normalisation variant (default ``'1/s'``).

    Returns
    -------
    dict
        Keys:

        * ``'q_grid'``    — the moment-order list
        * ``'lambda_xy'`` — ndarray ``(len(q_grid),)`` scaling exponent per q;
          NaN where regression failed
        * ``'delta_h'``   — float, multifractal width max(lambda) - min(lambda)
        * ``'r2'``        — ndarray ``(len(q_grid),)`` R^2 per regression
    """
    rho_res  = compute_rho_q_s(x, y, scales, q_grid, detrend_order, cs_variant)
    F_xy_mat = rho_res["F_xy"]      # shape (len(scales), len(q_grid))

    n_q = len(q_grid)
    lambda_xy = np.full(n_q, np.nan)
    r2_arr    = np.full(n_q, np.nan)

    for qi, q in enumerate(q_grid):
        lam, r2, _ = estimate_scaling_exponent(scales, F_xy_mat[:, qi], q)
        lambda_xy[qi] = lam
        r2_arr[qi]    = r2

    valid_lam = lambda_xy[np.isfinite(lambda_xy)]
    delta_h = (
        float(np.max(valid_lam) - np.min(valid_lam))
        if len(valid_lam) >= 2
        else np.nan
    )

    return {
        "q_grid":    q_grid,
        "lambda_xy": lambda_xy,
        "delta_h":   delta_h,
        "r2":        r2_arr,
    }


# ---------------------------------------------------------------------------
# 7. run_mfcca_pair
# ---------------------------------------------------------------------------

def run_mfcca_pair(
    x: np.ndarray,
    y: np.ndarray,
    asset_x: str,
    asset_y: str,
    regime: str,
    scales: np.ndarray,
    q_grid: list,
    detrend_order: int = 2,
    cs_variant: str = "1/s",
) -> dict:
    """Run the complete MFCCA pipeline for one (x, y) asset pair.

    Steps:

    1. Build cumulative profiles X = profile(x), Y = profile(y).
    2. Call :func:`compute_rho_q_s` to obtain rho_q(s), F_xy, F_x, F_y.
    3. Estimate the scaling exponent lambda_xy(q) via log-log OLS for each q.
    4. Compute the multifractal width delta_h = max(lambda_xy) - min(lambda_xy).

    Parameters
    ----------
    x : np.ndarray
        Demeaned log-return series for the first asset, length *N*.
    y : np.ndarray
        Demeaned log-return series for the second asset, length *N*.
    asset_x : str
        Label for the first asset (e.g. ``'SP500'``).
    asset_y : str
        Label for the second asset (e.g. ``'Gold'``).
    regime : str
        Market-regime label (e.g. ``'Full'``, ``'Crisis'``).
    scales : np.ndarray
        Integer box sizes at which to evaluate the fluctuation functions.
    q_grid : list
        Moment orders for the generalised fluctuation.
    detrend_order : int, optional
        Polynomial degree for within-box detrending (default 2).
    cs_variant : str, optional
        Normalisation variant — ``'1/s'`` (default), ``'1/8'``, ``'1/s2'``.

    Returns
    -------
    dict
        Comprehensive results dictionary containing:

        * ``'asset_x'``, ``'asset_y'``, ``'regime'`` — metadata strings
        * ``'rho'``      — ndarray ``(len(scales), len(q_grid))``
        * ``'F_xy'``     — ndarray ``(len(scales), len(q_grid))``
        * ``'F_x'``      — ndarray ``(len(scales), len(q_grid))``
        * ``'F_y'``      — ndarray ``(len(scales), len(q_grid))``
        * ``'scales'``   — the scale array
        * ``'q_grid'``   — the q_grid list
        * ``'lambda_xy'``— ndarray ``(len(q_grid),)`` scaling exponents
        * ``'delta_h'``  — float, multifractal width
        * ``'r2'``       — ndarray ``(len(q_grid),)`` R^2 per regression
        * ``'fq'``       — ndarray ``(len(q_grid), len(scales))``, F_xy
          transposed for backward compatibility with surrogates.py
    """
    x      = np.asarray(x, dtype=np.float64).ravel()
    y      = np.asarray(y, dtype=np.float64).ravel()
    scales = np.asarray(scales, dtype=int)

    if len(x) != len(y):
        raise ValueError(f"Length mismatch: len(x)={len(x)}, len(y)={len(y)}.")

    # Steps 1-2: fluctuation matrices and rho_q(s)
    rho_res  = compute_rho_q_s(x, y, scales, q_grid, detrend_order, cs_variant)
    F_xy_mat = rho_res["F_xy"]      # shape (len(scales), len(q_grid))

    # Step 3: scaling exponents
    n_q = len(q_grid)
    lambda_xy = np.full(n_q, np.nan)
    r2_arr    = np.full(n_q, np.nan)

    for qi, q in enumerate(q_grid):
        lam, r2, _ = estimate_scaling_exponent(scales, F_xy_mat[:, qi], q)
        lambda_xy[qi] = lam
        r2_arr[qi]    = r2

    # Step 4: multifractal width
    valid_lam = lambda_xy[np.isfinite(lambda_xy)]
    delta_h = (
        float(np.max(valid_lam) - np.min(valid_lam))
        if len(valid_lam) >= 2
        else np.nan
    )

    return {
        # Metadata
        "asset_x": asset_x,
        "asset_y": asset_y,
        "regime":  regime,
        # Fluctuation matrices and cross-correlation coefficients
        "rho":    rho_res["rho"],
        "F_xy":   F_xy_mat,
        "F_x":    rho_res["F_x"],
        "F_y":    rho_res["F_y"],
        "scales": scales,
        "q_grid": q_grid,
        # Multifractal exponent profile
        "lambda_xy": lambda_xy,
        "delta_h":   delta_h,
        "r2":        r2_arr,
        # Backward compatibility: fq shape (len(q_grid), len(scales))
        "fq": F_xy_mat.T,
    }
