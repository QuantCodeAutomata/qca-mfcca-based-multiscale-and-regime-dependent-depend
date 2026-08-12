# MFCCA Project – Agent Memory

## Project Purpose
Multifractal Cross-Correlation Analysis (MFCCA) of five commodity/equity proxies
across three market regimes (pre-COVID, COVID, Russia-Ukraine war).

## Directory Layout
```
/workspace/project/
├── data/          ← data pipeline (config, download, preprocess)
├── src/           ← MFCCA/MFDFA analysis code (to be created)
├── exp/           ← experiment scripts (to be created)
├── tests/         ← unit tests (to be created)
└── results/       ← output artefacts (figures, tables)
```

## Data Pipeline Files
| File | Purpose |
|---|---|
| `data/config.py` | Central constants (tickers, dates, MFCCA params) |
| `data/download.py` | Download OHLCV: Massive API → yfinance fallback |
| `data/preprocess.py` | Align, log-return, regime-tag, demean, stats |

### Running the Pipeline
```bash
# From the repo root (adds data/ to sys.path automatically via __file__-relative imports)
cd /workspace/project/data
python download.py     # creates data/raw_prices.csv
python preprocess.py   # creates data/returns.csv, regime_labels.csv, descriptive_stats.csv
```

Or run the full pipeline in one shot:
```python
import sys; sys.path.insert(0, 'data')
from preprocess import main
returns, regime_labels, stats = main()
```

## Asset Universe (config.ASSET_TICKERS)
| Label | Ticker | Underlying |
|---|---|---|
| SP500 | SPY | S&P 500 |
| WTI | USO | WTI crude oil |
| Gold | GLD | Gold |
| Wheat | WEAT | Wheat |
| NatGas | UNG | Natural Gas |

## Download Window vs Study Window
- **Download**: 2018-01-15 → 2023-02-28 (wider, for forward-fill safety)
- **Study**:    2018-02-02 → 2023-02-20 (config.START_DATE / END_DATE)

## Regime Definitions
| Regime | Start | End | ~Days |
|---|---|---|---|
| pre_covid | 2018-02-02 | 2020-03-10 | 548 |
| covid | 2020-03-11 | 2022-02-23 | 511 |
| ru_war | 2022-02-24 | 2023-02-20 | 258 |

## Data Format
- **raw_prices.csv**: long format – columns: ticker, date, open, high, low, close, volume
- **returns.csv**: wide format – index=date, columns=asset labels + regime
- **regime_labels.csv**: single-column Series (index=date, values=regime string)
- **descriptive_stats.csv**: index=asset, columns=mean/std/skewness/kurtosis/jb_stat/jb_pvalue/adf_stat/adf_pvalue/lb_q20_stat/lb_q20_pvalue/lb_sq20_stat/lb_sq20_pvalue

## Analysis Modules (src/)
| File | Purpose |
|---|---|
| `src/__init__.py` | Package marker |
| `src/mfcca.py` | MF-CCA engine: `run_mfcca_pair`, `compute_hxy_profile` |
| `src/surrogates.py` | Phase-randomization surrogate test: `phase_randomize`, `generate_surrogate_pair`, `compute_delta_h`, `run_surrogate_test` |
| `src/hedging.py` | Dynamic hedging: OLS/DCC-GARCH/GO-GARCH hedge ratios + rolling evaluation |

### Hedging Module (src/hedging.py)
Public API:
- `static_ols_hedge_ratio(r_underlying, r_hedge)` → float (OLS slope via statsmodels)
- `fit_garch11(returns, mean_type='Zero')` → dict with params/model_result/conditional_vol/resid
- `fit_dcc_garch(r1, r2, window=500)` → dict with H(T,2,2)/R(T,2,2)/params/sigma1/sigma2
- `fit_gogarch(r1, r2)` → dict with H(T,2,2)/A(2,2)/params
- `compute_hedge_ratio(H)` → ndarray(T,): β_t = H[:,0,1] / H[:,0,0]
- `compute_mv_weight(H)` → ndarray(T,): ω_t clipped to [0,1]
- `compute_hedging_effectiveness(r_underlying, r_hedge, beta)` → float HE
- `rolling_hedge_evaluation(r_underlying, r_hedge, model, rebalance_freq, init_window, regime_mask)` → dict

**DCC Implementation Notes (custom — arch has no native multivariate DCC):**
- Two-step estimation: (1) univariate GARCH per series, (2) DCC Q_t dynamics via L-BFGS-B
- Q_t = (1-a-b)*Qbar + a·e_{t-1}e_{t-1}' + b·Q_{t-1}
- ADCC extension: adds gamma·n_{t-1}n_{t-1}' where n_t = min(e_t, 0); accepted if log-lik improves
- GARCH inputs scaled ×100 for numerical stability; outputs unscaled back to return units
- Stationarity enforced via penalty (return 1e10) when a+b+0.5γ ≥ 1

**GO-GARCH Implementation Notes (custom — no Python GO-GARCH library):**
- PCA-based: A = V·D^{1/2} so A·A' = Sigma; F = R·inv(A)'; GARCH on each factor
- H_t = A·G_t·A' where G_t = diag(σ_f1_t², σ_f2_t²)

**HE Convention:**
- Index 0 in H = SP500 (underlying); index 1 = commodity (hedge instrument)
- β_t = H[:,0,1]/H[:,0,0] = ρ·σ2/σ1 (not the same as OLS slope which uses Cov/Var(hedge))
- Negative HE is expected for pairs with unstable or sign-changing correlations (e.g. WTI in real data)

**Regime Label Mapping in exp3:**
- 'pre_covid' → 0, 'covid' → 1, 'ru_war' → 2 (handled in load_data)

### MFCCA Algorithm (src/mfcca.py)

**Full public API:**

| Function | Signature | Returns |
|---|---|---|
| `build_cumulative_profile` | `(x)` | `ndarray` shape `(N,)` |
| `segment_detrended_covariance` | `(X, Y, s, detrend_order=2, cs_variant='1/s')` | `ndarray` shape `(2·N_s,)` — signed covariances |
| `q_order_fluctuation` | `(F2_xy, F2_x, F2_y, q)` | `tuple (F_xy, F_x, F_y)` floats |
| `compute_rho_q_s` | `(x, y, scales, q_grid, detrend_order=2, cs_variant='1/s')` | `dict` with `rho`, `F_xy`, `F_x`, `F_y`, `scales`, `q_grid` — shapes `(len(scales), len(q_grid))` |
| `estimate_scaling_exponent` | `(scales, F_values, q)` | `tuple (lambda_q, r_squared, intercept)` |
| `compute_hxy_profile` | `(x, y, scales, q_grid, detrend_order=2, cs_variant='1/s')` | `dict` with `q_grid`, `lambda_xy`, `delta_h`, `r2` |
| `run_mfcca_pair` | `(x, y, asset_x, asset_y, regime, scales, q_grid, detrend_order=2, cs_variant='1/s')` | comprehensive `dict` |

**Key implementation choices:**
- Vectorised annihilator matrix `M = I − QQ^T` (QR of Vandermonde); applied via batch matmul `X_segs @ M`
- Forward + backward pass: `2·N_s` segments per scale (Kantelhardt et al. convention)
- `run_mfcca_pair` returns both `F_xy` matrix `(len(scales), len(q_grid))` and `fq = F_xy.T` `(len(q_grid), len(scales))` for backward compatibility with `surrogates.py`
- `compute_rho_q_s` safeguard: if `|F_x · F_y| < 1e-12` → `rho = nan`

**surrogates.py call site** (updated when `run_mfcca_pair` gained `asset_x/asset_y/regime` params):
```python
result = run_mfcca_pair(x, y, "", "", "", scales, q_grid, detrend_order, cs_variant)
```

### Surrogate Module (src/surrogates.py)
- `phase_randomize(x, rng)`: FFT → randomise phases [0,2π) → IFFT → demean
  - DC component (index 0): keep amplitude, phase=0
  - Nyquist (index N//2, even N): keep amplitude, phase ∈ {0, π} at random
  - Odd N: all positive frequencies randomised
- `generate_surrogate_pair(x, y, seed)`: independently randomise x and y from one seeded rng
- `compute_delta_h(...)`: Δh = max_q h_xy(q) − min_q h_xy(q); imports `run_mfcca_pair` locally
- `run_surrogate_test(...)`: returns dict with delta_h_real, surrogate_mean, surrogate_std, p_value, surr_delta_h, significant_05
- Worker function `_surrogate_worker` is module-level (required for joblib pickling)
- sys.path setup at module load time ensures src.mfcca importable in joblib workers

## Experiment Scripts (exp/)
| File | Purpose |
|---|---|
| `exp/exp1_mfcca_analysis.py` | Experiment 1: full MFCCA, all 10 pairs + 4 equity-commodity pairs × 3 regimes |
| `exp/exp2_surrogate_validation.py` | Experiment 2: surrogate significance test for all 10 ASSET_PAIRS |
| `exp/exp3_dynamic_hedging.py` | Experiment 3: rolling OLS/DCC-GARCH/GO-GARCH hedge evaluation |

### Running Experiment 1
```bash
cd /workspace/project
python exp/exp1_mfcca_analysis.py
```
Outputs (to `results/`):
- `fig1_prices.png`               — cumulative log-return index per asset, regime shading
- `fig2_returns.png`              — log-return time series per asset, regime shading
- `fig3_rho_heatmap_<pair>.png`   — seaborn heatmap of ρ_q(s): q (y) × scale (x), 4 files
- `fig4_hxy_profiles.png`         — λ_xy(q) profiles: 4 subplots, full + 3 regime lines each
- `fig5_loglog_q2.png`            — log|F_xy(s,q=2)| vs log(s) scatter + OLS line per pair
- `mfcca_full_results.csv`        — 198 rows: (pair, regime, q) × lambda_xy/r2/delta_h/rho stats
- `descriptive_stats.csv`         — per-asset mean/std/skewness/kurtosis

**Regime handling in exp1:**
- `regime_labels.csv` values are **strings**: `'pre_covid'`, `'covid'`, `'ru_war'`, `nan`
- Use `REGIME_NAME_MAP: dict[str, str]` and `REGIME_COLORS: dict[str, str]` — NOT integer-keyed
- NaN entries (18 rows before first regime date) are skipped in regime shading and analysis
- Regime scales: `np.arange(10, min(500, N_regime//4)+1, 5)` — capped at quarter-length
- Full-sample scales: `np.arange(10, min(500, N)+1, 5)` — 99 values for N=1335

### Running Experiment 2
```bash
cd /workspace/project
python exp/exp2_surrogate_validation.py
```
Outputs:
- `results/surrogate_test_results.csv` — table: Pair, Delta_h_real, Surr_mean, Surr_std, p_value, Significant_05
- `results/fig6_surrogate_test.png`    — bar chart: blue=Δh_real, orange=surrogate mean ±2σ, * = p≤0.05

### Running Experiment 3
```bash
cd /workspace/project
python exp/exp3_dynamic_hedging.py
```
Outputs:
- `results/he_fullsample.csv`       — HE table: (pair, model) × rebalancing frequency
- `results/he_by_regime.csv`        — Regime-specific HE: (pair, model, regime) × frequency
- `results/hedge_ratio_stats.csv`   — beta_mean, beta_min, beta_max, omega_mean per combination
- `results/fig7_hedge_ratios.png`   — Time series of β_t for each model (freq=5d)
- `results/fig8_he_comparison.png`  — Grouped bar chart of HE by model/pair (freq=20d)
- `results/fig9_cumulative_returns.png` — Cumulative hedged vs. unhedged (freq=20d)

Runtime: ~30 minutes for full experiment (OLS fast; DCC ~2s/rebalance; GOGARCH ~0.1s/rebalance)

### Import Pattern for src Modules
```python
import sys, os
sys.path.insert(0, '/workspace/project')   # project root must be on sys.path
from src.mfcca import run_mfcca_pair, compute_hxy_profile
from src.surrogates import phase_randomize, run_surrogate_test
from data.config import ASSET_PAIRS, Q_GRID, SCALE_MIN, SCALE_MAX
```

## Key Dependencies
- pandas, numpy, scipy, statsmodels (all present)
- joblib 1.5.3 (present; used for parallel surrogate computation)
- yfinance 1.5.2 (present; used as Massive fallback)
- massive (optional; requires MASSIVE_TOKEN env var)

## Important Implementation Notes
- `download.py` and `preprocess.py` use `__file__`-relative paths for default
  file locations, so they work correctly regardless of CWD.
- `preprocess.main()` auto-calls `download.download_prices()` if raw_prices.csv
  is missing.
- `demean_returns()` skips non-numeric columns (e.g. "regime") automatically.
- `compute_descriptive_stats()` uses: `scipy.stats.jarque_bera`,
  `statsmodels.tsa.stattools.adfuller(autolag='AIC')`,
  `statsmodels.stats.diagnostic.acorr_ljungbox(lags=[20], return_df=True)`.
- LB test is run on both raw returns (serial correlation) and squared returns (ARCH).
- All modules must be imported with `data/` directory on `sys.path` (not the repo root).
