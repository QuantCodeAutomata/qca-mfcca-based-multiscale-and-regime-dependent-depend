"""
download.py
-----------
Download daily OHLCV data for the five commodity/equity proxies used in the
MFCCA project and persist the raw prices to ``data/raw_prices.csv``.

Primary source : Massive RESTClient (requires ``MASSIVE_TOKEN`` env variable).
Fallback source: Yahoo Finance via ``yfinance`` (no credentials needed).

Usage
-----
Run directly::

    python data/download.py

or import and call :func:`main`::

    from data.download import main
    main()
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import pandas as pd

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
from config import ASSET_TICKERS

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# Slightly wider date window than the study period so that forward-filling
# during pre-processing never runs short at either boundary.
_DOWNLOAD_START: str = "2018-01-15"
_DOWNLOAD_END:   str = "2023-02-28"

_RAW_PATH: Path = Path(__file__).parent / "raw_prices.csv"

_OHLCV_COLS: list[str] = ["open", "high", "low", "close", "volume"]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Massive source
# ---------------------------------------------------------------------------

def _fetch_massive(
    ticker: str,
    start: str,
    end: str,
    api_key: str,
) -> pd.DataFrame:
    """Fetch daily OHLCV bars for *ticker* from the Massive API.

    Parameters
    ----------
    ticker:
        Exchange ticker symbol (e.g. ``"SPY"``).
    start:
        Inclusive start date in ``YYYY-MM-DD`` format.
    end:
        Inclusive end date in ``YYYY-MM-DD`` format.
    api_key:
        Massive API authentication token.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ``["ticker", "date", "open", "high", "low",
        "close", "volume"]`` and one row per trading day.

    Raises
    ------
    ImportError
        If the ``massive`` package is not installed.
    Exception
        Any network or API error bubbles up so the caller can fall back.
    """
    from massive import RESTClient  # local import – optional dependency

    client = RESTClient(api_key=api_key)

    aggs: list = []
    for agg in client.list_aggs(
        ticker=ticker,
        multiplier=1,
        timespan="day",
        from_=start,
        to=end,
        limit=50_000,
        adjusted=True,
    ):
        aggs.append(agg)

    if not aggs:
        raise ValueError(f"Massive returned no data for {ticker}")

    rows = []
    for agg in aggs:
        rows.append(
            {
                "ticker": ticker,
                "date":   pd.Timestamp(agg.timestamp, unit="ms").normalize(),
                "open":   agg.open,
                "high":   agg.high,
                "low":    agg.low,
                "close":  agg.close,
                "volume": agg.volume,
            }
        )

    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    return df


def _download_all_massive(
    tickers: list[str],
    start: str,
    end: str,
    api_key: str,
) -> Optional[pd.DataFrame]:
    """Download OHLCV data for *all* tickers from Massive.

    Returns ``None`` if any single ticker fails so the caller can fall back
    to Yahoo Finance for the whole batch.

    Parameters
    ----------
    tickers:
        List of ticker symbols.
    start:
        Inclusive start date in ``YYYY-MM-DD`` format.
    end:
        Inclusive end date in ``YYYY-MM-DD`` format.
    api_key:
        Massive API authentication token.

    Returns
    -------
    pd.DataFrame or None
        Concatenated long-format DataFrame, or ``None`` on any failure.
    """
    frames: list[pd.DataFrame] = []
    for ticker in tickers:
        try:
            logger.info("Massive: downloading %s …", ticker)
            df = _fetch_massive(ticker, start, end, api_key)
            frames.append(df)
            logger.info("  → %d rows", len(df))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Massive failed for %s: %s", ticker, exc)
            return None

    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Yahoo Finance fallback
# ---------------------------------------------------------------------------

def _download_all_yfinance(
    tickers: list[str],
    start: str,
    end: str,
) -> pd.DataFrame:
    """Download daily OHLCV data for *tickers* via Yahoo Finance.

    Parameters
    ----------
    tickers:
        List of ticker symbols understood by Yahoo Finance.
    start:
        Inclusive start date in ``YYYY-MM-DD`` format.
    end:
        The day *after* the desired end date (yfinance convention); this
        function adds one day automatically.
    end:
        Inclusive end date in ``YYYY-MM-DD`` format.

    Returns
    -------
    pd.DataFrame
        Long-format DataFrame with columns ``["ticker", "date", "open",
        "high", "low", "close", "volume"]``.

    Raises
    ------
    RuntimeError
        If yfinance returns an empty result for every ticker.
    """
    import yfinance as yf

    # yfinance's ``end`` is exclusive, so push it forward by one calendar day.
    end_exclusive = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    logger.info("yfinance: downloading %s …", tickers)
    raw = yf.download(
        tickers=tickers,
        start=start,
        end=end_exclusive,
        auto_adjust=True,
        progress=False,
        group_by="ticker",
    )

    if raw.empty:
        raise RuntimeError("yfinance returned an empty DataFrame.")

    frames: list[pd.DataFrame] = []
    for ticker in tickers:
        if len(tickers) == 1:
            sub = raw.copy()
        else:
            sub = raw[ticker].copy()

        sub = sub.dropna(how="all")
        sub.columns = [c.lower() for c in sub.columns]
        sub = sub[_OHLCV_COLS].copy()
        sub.index.name = "date"
        sub = sub.reset_index()
        sub.insert(0, "ticker", ticker)
        sub["date"] = pd.to_datetime(sub["date"]).dt.normalize()
        frames.append(sub)
        logger.info("  %s → %d rows", ticker, len(sub))

    if not frames:
        raise RuntimeError("yfinance returned no usable data for any ticker.")

    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def download_prices(
    tickers: Optional[list[str]] = None,
    start: str = _DOWNLOAD_START,
    end: str = _DOWNLOAD_END,
    out_path: Path = _RAW_PATH,
) -> pd.DataFrame:
    """Download raw daily OHLCV prices and save them to *out_path*.

    Tries the Massive API first (when ``MASSIVE_TOKEN`` is set in the
    environment); falls back to Yahoo Finance automatically.

    Parameters
    ----------
    tickers:
        Ticker symbols to download.  Defaults to the full asset universe
        defined in :mod:`config`.
    start:
        Inclusive start date (``YYYY-MM-DD``).  Defaults to
        ``"2018-01-15"``.
    end:
        Inclusive end date (``YYYY-MM-DD``).  Defaults to
        ``"2023-02-28"``.
    out_path:
        Destination CSV file path.  Parent directory is created if needed.

    Returns
    -------
    pd.DataFrame
        Long-format DataFrame with columns ``["ticker", "date", "open",
        "high", "low", "close", "volume"]``.

    Raises
    ------
    RuntimeError
        If both Massive and Yahoo Finance fail to return any data.
    """
    if tickers is None:
        tickers = list(ASSET_TICKERS.values())

    df: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------ #
    # Attempt 1: Massive API
    # ------------------------------------------------------------------ #
    api_key = os.getenv("MASSIVE_TOKEN", "")
    if api_key:
        df = _download_all_massive(tickers, start, end, api_key)
        if df is not None:
            logger.info("Using Massive data (%d total rows).", len(df))
    else:
        logger.info("MASSIVE_TOKEN not set – skipping Massive API.")

    # ------------------------------------------------------------------ #
    # Attempt 2: Yahoo Finance fallback
    # ------------------------------------------------------------------ #
    if df is None:
        logger.info("Falling back to Yahoo Finance …")
        df = _download_all_yfinance(tickers, start, end)
        logger.info("Using yfinance data (%d total rows).", len(df))

    # ------------------------------------------------------------------ #
    # Persist
    # ------------------------------------------------------------------ #
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info("Raw prices saved to %s", out_path)

    return df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """CLI entry-point: download prices and save ``data/raw_prices.csv``."""
    download_prices()


if __name__ == "__main__":
    main()
