"""
surrogates.py
-------------
Phase-Randomized Surrogate Validation for MFCCA.

Custom Phase-Randomization Surrogate — Context7 found no library equivalent.
Based on: Theiler et al. (1992) phase-randomization methodology.
  Theiler, J. et al. (1992). Testing for nonlinearity in time series:
  the method of surrogate data. Physica D: Nonlinear Phenomena, 58(1-4), 77-94.

Public API
----------
phase_randomize(x, rng)                         -> np.ndarray
generate_surrogate_pair(x, y, seed)             -> tuple[np.ndarray, np.ndarray]
compute_delta_h(x, y, scales, q_grid, ...)      -> float
run_surrogate_test(x, y, asset_x, asset_y, ...) -> dict
"""

import os
import sys

import numpy as np
from joblib import Parallel, delayed

# ---------------------------------------------------------------------------
# Ensure the project root is on sys.path so that `src.mfcca` is importable
# in both the main process and joblib worker processes.
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)


# ---------------------------------------------------------------------------
# Phase randomization
# ---------------------------------------------------------------------------

def phase_randomize(
    x: np.ndarray,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """Create a phase-randomized surrogate of *x* preserving its power spectrum.

    Algorithm (Theiler et al., 1992)
    ---------------------------------
    1. Compute the one-sided DFT:  X_f = rfft(x).
    2. Draw random phases φ ~ Uniform[0, 2π) for each positive frequency
       (indices 1 … N//2 - 1).
    3. DC component (index 0):     keep amplitude, phase = 0.
    4. Nyquist (index N//2, even N): keep amplitude, phase ∈ {0, π} chosen
       at random to maintain reality of the surrogate.
    5. Multiply:  X_f_rand[k] = |X_f[k]| · exp(i·φ_k).
    6. Inverse FFT (mean is preserved via the untouched DC component).

    Parameters
    ----------
    x   : 1-D real-valued array (log-returns or similar)
    rng : numpy random Generator; if None, a fresh default_rng() is created.

    Returns
    -------
    surrogate : float64 array of the same length as x, zero-meaned.
    """
    if rng is None:
        rng = np.random.default_rng()

    x = np.asarray(x, dtype=np.float64)
    N = len(x)

    # Edge case: empty or constant array
    if N == 0:
        return np.array([], dtype=np.float64)
    if np.all(x == x[0]):
        # Zero-variance series → surrogate is identically zero
        return np.zeros(N, dtype=np.float64)

    # Forward transform
    X_f = np.fft.rfft(x)           # length N//2 + 1
    X_f_rand = X_f.copy()

    if N % 2 == 0:
        # Even N: randomise indices 1 … N//2 - 1 (exclude DC and Nyquist)
        n_rand = N // 2 - 1
        phi = rng.uniform(0.0, 2.0 * np.pi, n_rand)
        X_f_rand[1 : N // 2] *= np.exp(1j * phi)

        # Nyquist must stay real — randomly flip sign to allow phase ∈ {0, π}
        nyquist_phase = rng.choice([0.0, np.pi])
        X_f_rand[N // 2] = np.abs(X_f[N // 2]) * np.exp(1j * nyquist_phase)
    else:
        # Odd N: no Nyquist component — randomise all positive frequencies
        n_rand = (N - 1) // 2
        phi = rng.uniform(0.0, 2.0 * np.pi, n_rand)
        X_f_rand[1:] *= np.exp(1j * phi)

    # Inverse transform; n=N enforces the original length.
    # Do NOT demean: the DC component (index 0) was kept at its original
    # amplitude, so subtracting the mean would break amplitude-spectrum
    # preservation and fail the Theiler et al. (1992) test requirement.
    surrogate = np.fft.irfft(X_f_rand, n=N)
    return surrogate.astype(np.float64)


# ---------------------------------------------------------------------------
# Surrogate pair generation
# ---------------------------------------------------------------------------

def generate_surrogate_pair(
    x: np.ndarray,
    y: np.ndarray,
    seed: int = None,
) -> tuple:
    """Independently phase-randomize *x* and *y* to form a surrogate pair.

    The two series are randomized from the same seeded Generator so results
    are reproducible while the phases assigned to x and y are distinct.

    Parameters
    ----------
    x, y : 1-D log-return arrays
    seed : integer seed for reproducibility; None → non-deterministic.

    Returns
    -------
    (x_surr, y_surr) : tuple of float64 arrays each the same length as input.
    """
    rng = np.random.default_rng(seed)
    x_surr = phase_randomize(x, rng)   # advances rng state
    y_surr = phase_randomize(y, rng)   # uses different draws → independent phases
    return x_surr, y_surr


# ---------------------------------------------------------------------------
# delta_h computation
# ---------------------------------------------------------------------------

def compute_delta_h(
    x: np.ndarray,
    y: np.ndarray,
    scales: np.ndarray,
    q_grid: list,
    detrend_order: int = 2,
    cs_variant: str = "1/s",
) -> float:
    """Compute Δh = max_q h_xy(q) − min_q h_xy(q) for a time-series pair.

    The multifractal width Δh quantifies the degree of multifractality in the
    cross-correlation structure.  A larger Δh indicates stronger multifractal
    cross-correlations.

    Parameters
    ----------
    x, y          : 1-D log-return arrays of identical length
    scales        : integer box sizes for the MFCCA (e.g. geomspace(10, 500))
    q_grid        : moment grid (e.g. [-4, -3, …, 4])
    detrend_order : polynomial order for within-box detrending (default 2)
    cs_variant    : cross-section normalisation — '1/s' (default) or '1/s2'

    Returns
    -------
    delta_h : float — multifractal width; np.nan if all h_xy values are NaN.
    """
    # Local import as specified — avoids circular import at module level
    from src.mfcca import run_mfcca_pair

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    # Guard against degenerate inputs
    if len(x) == 0 or len(y) == 0:
        return np.nan
    if len(x) != len(y):
        return np.nan

    # asset_x='', asset_y='', regime='' are placeholder labels (not used here)
    result = run_mfcca_pair(x, y, "", "", "", scales, q_grid, detrend_order, cs_variant)
    fq = result["fq"]                           # shape: (len(q_grid), len(scales))
    log_s = np.log(scales.astype(float))

    # Compute h_xy(q) for each moment via log-log OLS regression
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

    valid_h = h_xy[np.isfinite(h_xy)]
    if len(valid_h) == 0:
        return np.nan

    return float(np.max(valid_h) - np.min(valid_h))


# ---------------------------------------------------------------------------
# Worker function (module-level for joblib pickling)
# ---------------------------------------------------------------------------

def _surrogate_worker(
    x: np.ndarray,
    y: np.ndarray,
    scales: np.ndarray,
    q_grid: list,
    detrend_order: int,
    cs_variant: str,
    seed: int,
) -> float:
    """Generate one surrogate pair and return its Δh.

    Defined at module level (not nested) so joblib can pickle it correctly
    when using the 'loky' multiprocessing backend.

    Parameters
    ----------
    x, y          : original log-return arrays
    scales        : MFCCA box sizes
    q_grid        : moment grid
    detrend_order : detrending polynomial order
    cs_variant    : cross-section normalisation variant
    seed          : integer seed for this surrogate's RNG

    Returns
    -------
    delta_h : float — multifractal width of the surrogate pair.
    """
    x_surr, y_surr = generate_surrogate_pair(x, y, seed=int(seed))
    return compute_delta_h(x_surr, y_surr, scales, q_grid, detrend_order, cs_variant)


# ---------------------------------------------------------------------------
# Full surrogate significance test
# ---------------------------------------------------------------------------

def run_surrogate_test(
    x: np.ndarray,
    y: np.ndarray,
    asset_x: str,
    asset_y: str,
    scales: np.ndarray,
    q_grid: list,
    n_surrogates: int = 100,
    n_jobs: int = 4,
    detrend_order: int = 2,
    cs_variant: str = "1/s",
    random_seed: int = 42,
) -> dict:
    """Run a one-tailed phase-randomization surrogate significance test.

    Tests H0: the observed multifractal cross-correlation width Δh is
    consistent with independent linear stochastic processes (no genuine
    cross-multifractality).

    Procedure
    ---------
    1. Compute the empirical Δh for the real (x, y) pair.
    2. Generate *n_surrogates* phase-randomized pairs in parallel; each pair
       is randomized independently with a unique seed derived from *random_seed*.
    3. Compute the surrogate Δh distribution.
    4. p-value = fraction of surrogates with Δh ≥ Δh_real  (upper one-tail).

    Parameters
    ----------
    x, y          : 1-D log-return arrays
    asset_x       : label for the first asset (for reporting)
    asset_y       : label for the second asset (for reporting)
    scales        : integer box sizes for MFCCA
    q_grid        : moment grid
    n_surrogates  : number of surrogate realisations (default 100)
    n_jobs        : number of parallel workers (default 4)
    detrend_order : polynomial detrending order (default 2)
    cs_variant    : cross-section normalisation (default '1/s')
    random_seed   : master seed for reproducible surrogate seeds (default 42)

    Returns
    -------
    dict with keys:
      'asset_x'        : str
      'asset_y'        : str
      'delta_h_real'   : float — empirical Δh
      'surrogate_mean' : float — mean of surrogate Δh distribution
      'surrogate_std'  : float — std of surrogate Δh distribution
      'p_value'        : float — one-tailed upper p-value
      'surr_delta_h'   : np.ndarray — all n_surrogates Δh values
      'significant_05' : bool — True if p_value ≤ 0.05
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    scales = np.asarray(scales, dtype=int)

    # ---- Empirical delta_h ------------------------------------------------
    delta_h_real = compute_delta_h(x, y, scales, q_grid, detrend_order, cs_variant)

    # ---- Surrogate seeds from master RNG ----------------------------------
    master_rng = np.random.default_rng(random_seed)
    surr_seeds = master_rng.integers(0, 2**31, size=n_surrogates)

    # ---- Parallel surrogate computation -----------------------------------
    raw_results = Parallel(n_jobs=n_jobs)(
        delayed(_surrogate_worker)(
            x, y, scales, q_grid, detrend_order, cs_variant, int(s)
        )
        for s in surr_seeds
    )
    surr_delta_h = np.array(raw_results, dtype=np.float64)

    # ---- Summary statistics -----------------------------------------------
    valid_mask = np.isfinite(surr_delta_h)
    valid = surr_delta_h[valid_mask]

    surrogate_mean = float(np.mean(valid)) if len(valid) > 0 else np.nan
    surrogate_std = float(np.std(valid, ddof=0)) if len(valid) > 0 else np.nan

    # p-value: fraction of valid surrogates that meet or exceed the real Δh
    if np.isnan(delta_h_real) or len(valid) == 0:
        p_value = np.nan
        significant = False
    else:
        p_value = float(np.mean(valid >= delta_h_real))
        significant = bool(p_value <= 0.05)

    return {
        "asset_x": asset_x,
        "asset_y": asset_y,
        "delta_h_real": delta_h_real,
        "surrogate_mean": surrogate_mean,
        "surrogate_std": surrogate_std,
        "p_value": p_value,
        "surr_delta_h": surr_delta_h,
        "significant_05": significant,
    }
