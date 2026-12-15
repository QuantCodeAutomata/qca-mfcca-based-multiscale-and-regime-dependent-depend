# MFCCA-Based Multiscale and Regime-Dependent Dependence Analysis

Replication of multifractal dependence analysis between the S&P 500 and commodity
markets (WTI crude oil, gold, wheat, and natural gas) using Multifractal Detrended
Cross-Correlation Analysis (MFCCA) over the period 2018-02-02 to 2023-02-20.

---

## Research Overview

### Experiments

| ID | Title |
|----|-------|
| Exp 1 | MFCCA Multiscale and Regime-Dependent Dependence Analysis |
| Exp 2 | Phase-Randomized Surrogate Validation of MFCCA Multifractality |
| Exp 3 | Dynamic Hedging: Static OLS, DCC-GARCH, and GO-GARCH |

### Key Findings

- Cross-market dependence is **nonlinear and scale-dependent**: ρ_q(s) varies
  substantially across fluctuation orders q and time scales s.
- **Crisis amplification confirmed**: COVID-19 and the Russia-Ukraine war regimes
  exhibit stronger co-movement for WTI and gold pairs.
- **Surrogate testing**: Only SP500–Gold achieves statistical significance (p = 0.05)
  for genuine multifractality beyond phase-randomized baselines.
- **WTI provides the best hedge** for S&P 500 exposure (HE ≈ 0.09–0.13 in COVID);
  gold hedging is near-zero or negative; wheat provides minimal benefit.

---

## Repository Structure

```
.
├── data/
│   ├── config.py           # Asset tickers, dates, regime labels, MFCCA parameters
│   ├── download.py         # Massive API / yfinance data fetch → data/raw_prices.csv
│   ├── preprocess.py       # Alignment, forward-fill, log-returns, regime tagging
│   ├── raw_prices.csv      # Downloaded raw daily closing prices
│   ├── returns.csv         # Aligned demeaned log-returns
│   ├── regime_labels.csv   # Date → regime mapping
│   └── descriptive_stats.csv
│
├── src/
│   ├── mfcca.py            # Custom MFCCA implementation (profile, segmentation,
│   │                       #   q-fluctuation, ρ_q(s), scaling exponents)
│   ├── surrogates.py       # Phase-randomized surrogate generation and MC test
│   └── hedging.py          # OLS hedge ratio, GARCH(1,1) margins, DCC-GARCH,
│                           #   GO-GARCH, HE computation
│
├── exp/
│   ├── exp1_mfcca_analysis.py      # Exp 1: full MFCCA pipeline + figures
│   ├── exp2_surrogate_validation.py # Exp 2: 100-surrogate MC test, significance table
│   └── exp3_dynamic_hedging.py     # Exp 3: OLS/DCC/GOGARCH hedge ratios + HE tables
│
├── tests/
│   ├── test_mfcca.py       # 30 unit tests for all MFCCA functions
│   ├── test_surrogates.py  # 19 unit tests for phase_randomize, Δh, MC test
│   └── test_hedging.py     # 26 unit tests for OLS, GARCH, DCC, GOGARCH, HE
│
├── results/
│   ├── RESULTS.md          # Full experiment findings and metrics
│   ├── descriptive_stats.csv
│   ├── mfcca_full_results.csv
│   ├── surrogate_test_results.csv
│   ├── he_fullsample.csv
│   ├── he_by_regime.csv
│   ├── hedge_ratio_stats.csv
│   └── fig*.png            # 9 publication-quality figures
│
├── AGENTS.md               # Persistent agent memory for this repository
├── README.md
└── .gitignore
```

---

## Installation

```bash
# Python 3.10+ recommended
pip install numpy pandas scipy statsmodels arch matplotlib seaborn quantstats \
            skfolio pyportfolioopt massive yfinance joblib tqdm
```

Set your Massive API key (optional — falls back to yfinance):

```bash
export MASSIVE_TOKEN="your_api_key_here"
```

---

## Usage

### 1. Download and preprocess data

```bash
python data/download.py      # fetches raw prices → data/raw_prices.csv
python data/preprocess.py    # aligns, forward-fills, computes returns
```

### 2. Run experiments

```bash
python exp/exp1_mfcca_analysis.py       # MFCCA figures + tables (~2-5 min)
python exp/exp2_surrogate_validation.py  # Surrogate test (~5-15 min)
python exp/exp3_dynamic_hedging.py       # Hedging effectiveness tables + figures
```

All outputs are written to `results/`.

### 3. Run tests

```bash
pytest tests/ -v
```

78 tests across three modules; full suite completes in under 5 seconds.

---

## Methodology

### MFCCA (Multifractal Detrended Cross-Correlation Analysis)

Custom implementation — no existing Python package covers MFCCA as described.

1. **Profile construction**: X(i) = Σ_{k=1}^{i} (x_k − x̄)
2. **Segmentation**: N_s = ⌊N/s⌋ forward + N_s backward windows per scale s
3. **Local detrending**: order-2 polynomial fit inside each window (numpy.polyfit)
4. **Detrended segment covariance**: F²_xy(s,v) = (1/s) Σ [X_v(i) − X̃_v(i)][Y_v(i) − Ỹ_v(i)]
5. **q-order fluctuation**: F_xy(s,q) preserving sign structure; logarithmic form for q=0
6. **Cross-correlation coefficient**: ρ_q(s) = F_xy(s,q) / √[F_x(s,q) · F_y(s,q)], clipped to [−1, 1]
7. **Scaling exponents**: OLS regression of log|F_xy(s,q)| on log(s)

### Surrogate Validation (Exp 2)

Phase randomization following Theiler et al. (1992):
- FFT → randomize positive-frequency phases (Uniform[0, 2π]) → enforce conjugate symmetry → IFFT
- DC component amplitude preserved (no post-IFFT demeaning)
- Multifractality width: Δh = max_q h_xy(q) − min_q h_xy(q)
- One-tailed p-value: fraction of 100 surrogate Δh values ≥ empirical Δh

### Dynamic Hedging (Exp 3)

- **OLS**: fixed β = cov(r_SP, r_comm) / var(r_SP) estimated on in-sample data
- **DCC-GARCH(1,1)**: GARCH margins via `arch`; ADCC correlation dynamics; rolling forecast
- **GO-GARCH(1,1)**: orthogonal factor decomposition; rolling covariance forecast
- **Hedge ratio**: β_t = σ_xy,t / σ_yy,t
- **Min-variance weight**: ω_t = (h_jj − h_ij) / (h_ii − 2h_ij + h_jj), clipped to [0, 1]
- **HE = (Var_unhedged − Var_hedged) / Var_unhedged**

---

## Configuration

All parameters are centralized in `data/config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `Q_GRID` | [−4…4] | q-moment grid for MFCCA |
| `SCALE_MIN` / `SCALE_MAX` | 10 / 500 | Box-size range (trading days) |
| `DETREND_ORDER` | 2 | Polynomial order for local detrending |
| `CS_VARIANT` | `"1/s"` | Segment-covariance normalization (vs `"1/8"`) |
| `NUM_SURROGATES` | 100 | Phase-randomized replicates per pair |

---

## References

- Kwapień, J., et al. (2015). Detrended fluctuation analysis made flexible to
  detect range of cross-correlated fluctuations. *Physical Review E*, 92, 052815.
- Podobnik, B. & Stanley, H.E. (2008). Detrended cross-correlation analysis:
  A new method for analyzing two nonstationary time series. *PRL*, 100, 084102.
- Theiler, J., et al. (1992). Testing for nonlinearity in time series: the method
  of surrogate data. *Physica D*, 58(1-4), 77–94.
- Engle, R. (2002). Dynamic conditional correlation. *JBES*, 20(3), 339–350.
- van der Weide, R. (2002). GO-GARCH: A multivariate generalized orthogonal GARCH
  model. *Journal of Applied Econometrics*, 17(5), 549–564.

---

Generated by [QuantCode Automata](https://qca.limex.pro).
