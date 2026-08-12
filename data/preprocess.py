"""
preprocess.py
-------------
Transform raw OHLCV prices into clean, aligned log-return series with
regime labels ready for MFCCA analysis.

Pipeline
--------
1. :func:`load_and_align`       – wide-format prices on a full bday calendar
2. :func:`compute_log_returns`  – ln(P_t) - ln(P_{t-1})
3. :func:`tag_regimes`          – annotate rows with pre_covid / covid / ru_war
4. :func:`demean_returns`       – subtract column means
5. :func:`save_processed`       – write returns.csv and regime_labels.csv
6. :func:`compute_descriptive_stats` – mean, std, skew, kurt, JB, ADF, LB tests
7. :func:`main`                 – orchestrate full pipeline end-to-end

Usage
-----
::

    python data/preprocess.py
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import adfuller

from config import ASSET_TICKERS, END_DATE, REGIMES, START_DATE

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level paths (resolved relative to this file so the module works
# regardless of the working directory from which Python is invoked).
# ---------------------------------------------------------------------------
_DATA_DIR: Path = Path(__file__).parent
_RAW_PATH: Path = _DATA_DIR / "raw_prices.csv"


# ---------------------------------------------------------------------------
# 1. Load and align
# ---------------------------------------------------------------------------

def load_and_align(raw_path: str | Path = _RAW_PATH) -> pd.DataFrame:
    """Load raw OHLCV data and return a wide daily price DataFrame.

    Steps
    -----
    1. Read ``raw_prices.csv`` produced by :mod:`download`.
    2. Keep only the ``close`` price column.
    3. Pivot to wide format: rows = dates, columns = asset labels from
       :data:`config.ASSET_TICKERS`.
    4. Reindex to a full business-day calendar spanning the data range.
    5. Forward-fill isolated missing values (e.g. data-vendor gaps).

    Parameters
    ----------
    raw_path:
        Path to the raw CSV file.  Defaults to ``data/raw_prices.csv``.

    Returns
    -------
    pd.DataFrame
        Wide-format closing prices with a :class:`pandas.DatetimeIndex`
        (business days only) and one column per asset label (e.g.
        ``"SP500"``, ``"WTI"``, …).

    Raises
    ------
    FileNotFoundError
        If *raw_path* does not exist.
    ValueError
        If the CSV is missing required columns or contains no usable rows.
    """
    raw_path = Path(raw_path)
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw prices file not found: {raw_path}")

    df = pd.read_csv(raw_path, parse_dates=["date"])

    required_cols = {"ticker", "date", "close"}
    if not required_cols.issubset(df.columns):
        raise ValueError(
            f"raw_prices.csv must contain columns {required_cols}; "
            f"found {set(df.columns)}"
        )

    # Reverse-map ticker → label (e.g. "SPY" → "SP500")
    ticker_to_label: dict[str, str] = {v: k for k, v in ASSET_TICKERS.items()}
    df = df[df["ticker"].isin(ticker_to_label)].copy()
    df["asset"] = df["ticker"].map(ticker_to_label)

    if df.empty:
        raise ValueError("No rows matched the configured tickers after filtering.")

    # Pivot: index = date, columns = asset label, values = close price
    prices = df.pivot_table(index="date", columns="asset", values="close", aggfunc="last")
    prices.index = pd.DatetimeIndex(prices.index)
    prices.sort_index(inplace=True)

    # Reindex to a complete business-day calendar and forward-fill gaps
    bday_index = pd.bdate_range(start=prices.index.min(), end=prices.index.max())
    prices = prices.reindex(bday_index)
    prices = prices.ffill()

    prices.index.name = "date"
    prices.columns.name = None

    logger.info(
        "Loaded %d business days × %d assets from %s",
        len(prices),
        prices.shape[1],
        raw_path,
    )
    return prices


# ---------------------------------------------------------------------------
# 2. Log returns
# ---------------------------------------------------------------------------

def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute daily log returns from a wide-format price DataFrame.

    The return on day *t* is defined as:

    .. math::

        r_t = \\ln P_t - \\ln P_{t-1}

    Parameters
    ----------
    prices:
        Wide-format closing prices (output of :func:`load_and_align`).

    Returns
    -------
    pd.DataFrame
        Log-return DataFrame with the same columns as *prices* and one fewer
        row (the first NaN row created by differencing is dropped).
    """
    log_prices = np.log(prices)
    returns = log_prices.diff().dropna(how="all")
    logger.info("Computed log returns: %d observations × %d assets", *returns.shape)
    return returns


# ---------------------------------------------------------------------------
# 3. Regime tagging
# ---------------------------------------------------------------------------

def tag_regimes(returns: pd.DataFrame) -> pd.DataFrame:
    """Annotate log returns with a ``regime`` column and filter to study window.

    Regime definitions (from :data:`config.REGIMES`):

    * ``pre_covid`` : 2018-02-02 – 2020-03-10
    * ``covid``     : 2020-03-11 – 2022-02-23
    * ``ru_war``    : 2022-02-24 – 2023-02-20

    Rows outside any regime window are dropped.

    Parameters
    ----------
    returns:
        Log-return DataFrame (output of :func:`compute_log_returns`).

    Returns
    -------
    pd.DataFrame
        Returns filtered to the study window with an additional ``"regime"``
        column of dtype ``str``.

    Raises
    ------
    ValueError
        If the regime definitions do not cover the full study window or if
        the resulting DataFrame is empty.
    """
    regime_series = pd.Series(index=returns.index, dtype=str)

    for regime_name, (r_start, r_end) in REGIMES.items():
        mask = (returns.index >= r_start) & (returns.index <= r_end)
        regime_series.loc[mask] = regime_name

    # Keep only rows that belong to a defined regime
    valid_mask = regime_series != ""
    tagged = returns.loc[valid_mask].copy()
    tagged["regime"] = regime_series.loc[valid_mask].values

    if tagged.empty:
        raise ValueError(
            "No return observations fall within the configured regime windows. "
            "Check REGIMES in config.py."
        )

    logger.info(
        "Tagged regimes: %d rows spanning %s – %s",
        len(tagged),
        tagged.index[0].date(),
        tagged.index[-1].date(),
    )
    for regime_name in REGIMES:
        n = (tagged["regime"] == regime_name).sum()
        logger.info("  %-12s: %d trading days", regime_name, n)

    return tagged


# ---------------------------------------------------------------------------
# 4. Demeaning
# ---------------------------------------------------------------------------

def demean_returns(returns: pd.DataFrame) -> pd.DataFrame:
    """Subtract the column-wise mean from each return series.

    Demeaning is required before MFDFA/MFCCA to remove any non-zero mean
    that would otherwise bias the fluctuation function.

    Parameters
    ----------
    returns:
        Log-return DataFrame (may include a ``"regime"`` column, which is
        handled transparently – only numeric columns are demeaned).

    Returns
    -------
    pd.DataFrame
        DataFrame of the same shape as *returns* with zero-mean numeric
        columns; any non-numeric columns (e.g. ``"regime"``) are preserved
        unchanged.
    """
    numeric_cols = returns.select_dtypes(include=[np.number]).columns.tolist()
    demeaned = returns.copy()
    demeaned[numeric_cols] = demeaned[numeric_cols] - demeaned[numeric_cols].mean()
    logger.info("Demeaned %d numeric columns.", len(numeric_cols))
    return demeaned


# ---------------------------------------------------------------------------
# 5. Save processed
# ---------------------------------------------------------------------------

def save_processed(
    returns: pd.DataFrame,
    regime_labels: pd.Series,
    out_dir: str | Path = _DATA_DIR,
) -> None:
    """Persist processed returns and regime labels as CSV files.

    Writes two files:

    * ``<out_dir>/returns.csv``       – log-return matrix (date × assets)
    * ``<out_dir>/regime_labels.csv`` – single-column Series with regime names

    Parameters
    ----------
    returns:
        Log-return DataFrame (numeric columns only; without ``"regime"``
        column if present it will be included as-is).
    regime_labels:
        :class:`pandas.Series` mapping each date to its regime string.
    out_dir:
        Directory in which to write the two CSV files.  Defaults to
        ``data/``.

    Returns
    -------
    None
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    returns_path = out_dir / "returns.csv"
    labels_path  = out_dir / "regime_labels.csv"

    returns.to_csv(returns_path)
    regime_labels.to_csv(labels_path, header=True)

    logger.info("Saved returns     → %s (%d rows)", returns_path, len(returns))
    logger.info("Saved regime labels → %s", labels_path)


# ---------------------------------------------------------------------------
# 6. Descriptive statistics
# ---------------------------------------------------------------------------

def compute_descriptive_stats(returns: pd.DataFrame) -> pd.DataFrame:
    """Compute a comprehensive set of descriptive statistics for each asset.

    Statistics computed per asset column:

    * **mean**       – sample mean
    * **std**        – sample standard deviation (ddof=1)
    * **skewness**   – Fisher skewness (scipy)
    * **kurtosis**   – excess kurtosis (Fisher convention; scipy)
    * **jb_stat**    – Jarque-Bera test statistic
    * **jb_pvalue**  – Jarque-Bera p-value
    * **adf_stat**   – ADF test statistic (maxlags=None, autolag='AIC')
    * **adf_pvalue** – ADF p-value
    * **lb_q20_stat**     – Ljung-Box Q(20) statistic on returns
    * **lb_q20_pvalue**   – Ljung-Box Q(20) p-value on returns
    * **lb_sq20_stat**    – Ljung-Box Q(20) statistic on squared returns
    * **lb_sq20_pvalue**  – Ljung-Box Q(20) p-value on squared returns

    Parameters
    ----------
    returns:
        Log-return DataFrame.  Non-numeric columns (e.g. ``"regime"``) are
        silently ignored.

    Returns
    -------
    pd.DataFrame
        DataFrame indexed by asset name with one column per statistic.
    """
    numeric_cols = returns.select_dtypes(include=[np.number]).columns.tolist()
    records: list[dict] = []

    for col in numeric_cols:
        series = returns[col].dropna().values

        # Basic moments
        mean_val = float(np.mean(series))
        std_val  = float(np.std(series, ddof=1))
        skew_val = float(stats.skew(series, bias=False))
        kurt_val = float(stats.kurtosis(series, bias=False, fisher=True))

        # Jarque-Bera normality test
        jb_stat, jb_pval = stats.jarque_bera(series)

        # Augmented Dickey-Fuller (unit-root) test
        adf_result = adfuller(series, autolag="AIC")
        adf_stat, adf_pval = float(adf_result[0]), float(adf_result[1])

        # Ljung-Box test on returns (serial correlation)
        lb_ret = acorr_ljungbox(series, lags=[20], return_df=True)
        lb_q20_stat  = float(lb_ret["lb_stat"].iloc[-1])
        lb_q20_pval  = float(lb_ret["lb_pvalue"].iloc[-1])

        # Ljung-Box test on squared returns (ARCH / volatility clustering)
        lb_sq = acorr_ljungbox(series ** 2, lags=[20], return_df=True)
        lb_sq20_stat = float(lb_sq["lb_stat"].iloc[-1])
        lb_sq20_pval = float(lb_sq["lb_pvalue"].iloc[-1])

        records.append(
            {
                "asset":          col,
                "mean":           mean_val,
                "std":            std_val,
                "skewness":       skew_val,
                "kurtosis":       kurt_val,
                "jb_stat":        float(jb_stat),
                "jb_pvalue":      float(jb_pval),
                "adf_stat":       adf_stat,
                "adf_pvalue":     adf_pval,
                "lb_q20_stat":    lb_q20_stat,
                "lb_q20_pvalue":  lb_q20_pval,
                "lb_sq20_stat":   lb_sq20_stat,
                "lb_sq20_pvalue": lb_sq20_pval,
            }
        )

    stats_df = pd.DataFrame(records).set_index("asset")
    logger.info("Descriptive stats computed for %d assets.", len(stats_df))
    return stats_df


# ---------------------------------------------------------------------------
# 7. Main orchestrator
# ---------------------------------------------------------------------------

def main(
    raw_path: Optional[str | Path] = None,
    out_dir:  Optional[str | Path] = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Run the full preprocessing pipeline.

    Parameters
    ----------
    raw_path:
        Path to ``raw_prices.csv``.  Defaults to ``data/raw_prices.csv``.
        If the file does not exist, :func:`download.download_prices` is
        called first to create it.
    out_dir:
        Directory where ``returns.csv`` and ``regime_labels.csv`` are
        written.  Defaults to ``data/``.

    Returns
    -------
    returns : pd.DataFrame
        Demeaned log-return matrix restricted to the study window, with a
        ``"regime"`` column.
    regime_labels : pd.Series
        Regime name for each row in *returns*.
    stats : pd.DataFrame
        Descriptive statistics table.
    """
    if raw_path is None:
        raw_path = _RAW_PATH
    raw_path = Path(raw_path)

    if out_dir is None:
        out_dir = _DATA_DIR
    out_dir = Path(out_dir)

    # ------------------------------------------------------------------ #
    # Ensure raw data exists
    # ------------------------------------------------------------------ #
    if not raw_path.exists():
        logger.info("%s not found – downloading now …", raw_path)
        from download import download_prices  # local import avoids circular dep
        download_prices(out_path=raw_path)

    # ------------------------------------------------------------------ #
    # Pipeline
    # ------------------------------------------------------------------ #
    prices  = load_and_align(raw_path)
    returns = compute_log_returns(prices)
    returns = tag_regimes(returns)

    regime_labels = returns["regime"].copy()
    numeric_returns = returns.drop(columns=["regime"])

    demeaned = demean_returns(numeric_returns)

    # ------------------------------------------------------------------ #
    # Descriptive statistics (on raw, non-demeaned returns for accuracy)
    # ------------------------------------------------------------------ #
    desc_stats = compute_descriptive_stats(numeric_returns)
    logger.info("\n%s", desc_stats.to_string())

    stats_path = out_dir / "descriptive_stats.csv"
    desc_stats.to_csv(stats_path)
    logger.info("Descriptive stats saved → %s", stats_path)

    # ------------------------------------------------------------------ #
    # Persist
    # ------------------------------------------------------------------ #
    save_processed(demeaned, regime_labels, out_dir=out_dir)

    # Re-attach regime for the returned object
    demeaned["regime"] = regime_labels.values

    return demeaned, regime_labels, desc_stats


if __name__ == "__main__":
    main()
