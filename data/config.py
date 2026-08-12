"""
config.py
---------
Central configuration constants for the MFCCA (Multifractal Cross-Correlation
Analysis) project.  Every other module imports from here so that changing a
single value propagates consistently across the pipeline.
"""

# ---------------------------------------------------------------------------
# Asset universe
# ---------------------------------------------------------------------------
# Mapping from human-readable labels to Yahoo Finance / Massive API tickers.
ASSET_TICKERS: dict[str, str] = {
    "SP500": "SPY",   # S&P 500 proxy
    "WTI":   "USO",   # WTI crude-oil proxy
    "Gold":  "GLD",   # Gold proxy
    "Wheat": "WEAT",  # Wheat proxy
    "NatGas": "UNG",  # Natural Gas proxy
}

# ---------------------------------------------------------------------------
# Study window
# ---------------------------------------------------------------------------
START_DATE: str = "2018-02-02"
END_DATE:   str = "2023-02-20"

# ---------------------------------------------------------------------------
# Regime definitions
# ---------------------------------------------------------------------------
# Each regime is a half-open interval [start, end] (both endpoints inclusive
# in the final filtered DataFrame).
REGIMES: dict[str, tuple[str, str]] = {
    "pre_covid": ("2018-02-02", "2020-03-10"),
    "covid":     ("2020-03-11", "2022-02-23"),
    "ru_war":    ("2022-02-24", "2023-02-20"),
}

# ---------------------------------------------------------------------------
# Asset pairs for cross-correlation analysis
# ---------------------------------------------------------------------------
ASSET_PAIRS: list[tuple[str, str]] = [
    ("SP500", "WTI"),
    ("SP500", "Gold"),
    ("SP500", "Wheat"),
    ("SP500", "NatGas"),
    ("WTI",   "Gold"),
    ("WTI",   "Wheat"),
    ("WTI",   "NatGas"),
    ("Gold",  "Wheat"),
    ("Gold",  "NatGas"),
    ("Wheat", "NatGas"),
]

# ---------------------------------------------------------------------------
# MFCCA / MFDFA parameters
# ---------------------------------------------------------------------------
# Moment (q) grid for multifractal analysis.
Q_GRID: list[int] = [-4, -3, -2, -1, 0, 1, 2, 3, 4]

# Scale (box-size) range in trading days.
SCALE_MIN: int = 10
SCALE_MAX: int = 500

# Polynomial order for local detrending inside each box.
DETREND_ORDER: int = 2

# Cross-correlation scaling variant used in the primary analysis.
# '1/s'  → divide by box size  (standard MFCCA convention)
# '1/8'  → sensitivity robustness check
CS_VARIANT: str = "1/s"

# ---------------------------------------------------------------------------
# Surrogate testing
# ---------------------------------------------------------------------------
NUM_SURROGATES: int = 100
