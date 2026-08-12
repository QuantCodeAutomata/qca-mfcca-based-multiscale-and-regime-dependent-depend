"""
exp1_mfcca_analysis.py
----------------------
Experiment 1 — Multifractal Cross-Correlation Analysis (MFCCA).

Loads processed return data and regime labels, runs the custom MFCCA
pipeline for all 10 asset pairs on the full sample and for the four
equity-commodity pairs within each of the three market regimes, generates
five publication-quality figures, and exports tabular summaries.

Usage
-----
Run from the project root::

    python exp/exp1_mfcca_analysis.py

Outputs (written to results/)
------------------------------
fig1_prices.png              — cumulative log-price index with regime shading
fig2_returns.png             — log-return time series with regime shading
fig3_rho_heatmap_<pair>.png  — rho_q(s) heatmaps for each S&P 500-commodity pair
fig4_hxy_profiles.png        — scaling-exponent profiles lambda_xy(q) by regime
fig5_loglog_q2.png           — log-log fluctuation plots at q = 2
mfcca_full_results.csv       — all scaling exponents and rho statistics
descriptive_stats.csv        — per-asset descriptive statistics
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Path setup — must precede all project imports so that both `src` and
# `data` packages resolve correctly from within the exp/ subdirectory.
# ---------------------------------------------------------------------------
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DATA = os.path.join(_ROOT, "data")
for _p in [_ROOT, _DATA]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ---------------------------------------------------------------------------
# Standard library / third-party imports
# ---------------------------------------------------------------------------
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")       # headless rendering — no display required
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import seaborn as sns

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
from src.mfcca import (
    run_mfcca_pair,
    compute_hxy_profile,
    estimate_scaling_exponent,
)
from data.preprocess import demean_returns, compute_descriptive_stats
from data.config import (
    ASSET_PAIRS,
    Q_GRID,
    DETREND_ORDER,
    CS_VARIANT,
    SCALE_MIN,
    SCALE_MAX,
)

# ---------------------------------------------------------------------------
# Experiment-level constants
# ---------------------------------------------------------------------------
RESULTS_DIR: str = os.path.join(_ROOT, "results")
DATA_DIR: str    = _DATA

# String regime codes (as stored in regime_labels.csv) -> display labels
REGIME_NAME_MAP: dict[str, str] = {
    "pre_covid": "Pre-COVID",
    "covid":     "COVID",
    "ru_war":    "Russia-Ukraine War",
}
# Matplotlib-compatible fill colours for regime background shading
REGIME_COLORS: dict[str, str] = {
    "pre_covid": "#c8e6c9",   # soft green
    "covid":     "#ffcdd2",   # soft red
    "ru_war":    "#bbdefb",   # soft blue
}

SCALE_STEP: int = 5     # step size between consecutive scales (matches config)

# The four equity-commodity pairs (S&P 500 vs each commodity)
EQUITY_COMMODITY_PAIRS: list[tuple[str, str]] = [
    (a, b) for a, b in ASSET_PAIRS if a == "SP500"
]


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _ensure_dir(path: str) -> None:
    """Create *path* if it does not already exist."""
    os.makedirs(path, exist_ok=True)


def _pair_label(asset_x: str, asset_y: str) -> str:
    """Return a short slug suitable for filenames: e.g. 'SP500_Gold'."""
    return f"{asset_x}_{asset_y}"


def _add_regime_shading(
    ax: plt.Axes,
    dates: pd.DatetimeIndex,
    regime_labels: pd.Series,
) -> None:
    """Shade the background of *ax* by regime using axvspan.

    Parameters
    ----------
    ax            : matplotlib Axes to shade.
    dates         : DatetimeIndex aligned with *regime_labels*.
    regime_labels : Integer regime codes (0, 1, 2) indexed by date.
    """
    if regime_labels is None or len(regime_labels) == 0:
        return

    current_regime = None
    start_date     = None

    for date, code in zip(dates, regime_labels):
        # Treat NaN / unlabelled rows as a distinct "unlabelled" block
        code_str = None if (code is None or (isinstance(code, float) and np.isnan(code))) else str(code)
        if code_str != current_regime:
            if current_regime is not None and current_regime in REGIME_COLORS:
                ax.axvspan(
                    start_date, date,
                    alpha=0.25,
                    color=REGIME_COLORS[current_regime],
                    lw=0,
                )
            current_regime = code_str
            start_date     = date

    # Close the last block
    if current_regime is not None and current_regime in REGIME_COLORS:
        ax.axvspan(
            start_date, dates[-1],
            alpha=0.25,
            color=REGIME_COLORS[current_regime],
            lw=0,
        )


def _regime_legend_patches() -> list[mpatches.Patch]:
    """Return a list of Patch objects for the regime legend."""
    # Iterate in a meaningful chronological order
    order = ["pre_covid", "covid", "ru_war"]
    return [
        mpatches.Patch(
            facecolor=REGIME_COLORS[code],
            alpha=0.5,
            label=REGIME_NAME_MAP[code],
        )
        for code in order
        if code in REGIME_NAME_MAP
    ]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data() -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Load processed returns and regime labels from the data directory.

    Returns
    -------
    returns_df : pd.DataFrame
        Wide-format log-return DataFrame (date index × asset columns).
    regime_labels : pd.Series
        Integer regime codes (0 / 1 / 2) indexed by date.
    asset_cols : list[str]
        Ordered list of asset column names present in *returns_df*.
    """
    returns_path = os.path.join(DATA_DIR, "returns.csv")
    labels_path  = os.path.join(DATA_DIR, "regime_labels.csv")

    if not os.path.isfile(returns_path):
        raise FileNotFoundError(
            f"Returns file not found: {returns_path}\n"
            "Run the data pipeline first:\n"
            "    cd /workspace/project/data && python preprocess.py"
        )

    returns_df    = pd.read_csv(returns_path, index_col=0, parse_dates=True)
    regime_labels = pd.read_csv(labels_path,  index_col=0, parse_dates=True).squeeze()

    # Align indices
    common_idx    = returns_df.index.intersection(regime_labels.index)
    returns_df    = returns_df.loc[common_idx]
    regime_labels = regime_labels.loc[common_idx]

    # Determine the numeric asset columns (exclude any stray 'regime' column)
    asset_cols = [
        c for c in returns_df.columns
        if c in {a for pair in ASSET_PAIRS for a in pair}
    ]

    print(
        f"Loaded returns: {returns_df.shape[0]} rows × {len(asset_cols)} assets "
        f"({', '.join(asset_cols)})"
    )
    for code, name in REGIME_NAME_MAP.items():
        n = int((regime_labels == code).sum())
        print(f"  {name}: {n} trading days")

    return returns_df, regime_labels, asset_cols


# ---------------------------------------------------------------------------
# Scale helpers
# ---------------------------------------------------------------------------

def full_sample_scales(N: int) -> np.ndarray:
    """Return the scale array for the full sample.

    Spans SCALE_MIN to SCALE_MAX in steps of SCALE_STEP, capped at *N* to
    ensure at least one complete segment.

    Parameters
    ----------
    N : int
        Number of observations in the full sample.

    Returns
    -------
    np.ndarray of integer box sizes.
    """
    max_s = min(SCALE_MAX, N)
    return np.arange(SCALE_MIN, max_s + 1, SCALE_STEP, dtype=int)


def regime_scales(regime_length: int) -> np.ndarray:
    """Return the scale array for a regime sub-sample.

    The maximum scale is capped at ``min(SCALE_MAX, regime_length // 4)``
    to ensure enough segments for a reliable fluctuation estimate.

    Parameters
    ----------
    regime_length : int
        Number of observations in the regime sub-sample.

    Returns
    -------
    np.ndarray of integer box sizes.
    """
    max_s = min(SCALE_MAX, regime_length // 4)
    if max_s < SCALE_MIN:
        # Regime too short for any analysis
        return np.array([], dtype=int)
    return np.arange(SCALE_MIN, max_s + 1, SCALE_STEP, dtype=int)


# ---------------------------------------------------------------------------
# Full-sample MFCCA
# ---------------------------------------------------------------------------

def run_full_sample(
    returns_df: pd.DataFrame,
    asset_cols: list[str],
    scales: np.ndarray,
    q_grid: list,
) -> dict[str, dict]:
    """Run MFCCA for all pairs on the full sample.

    Parameters
    ----------
    returns_df : pd.DataFrame
        Returns DataFrame containing all asset columns.
    asset_cols : list[str]
        Names of the asset return columns.
    scales     : np.ndarray
        Box-size array for the full-sample analysis.
    q_grid     : list
        Moment orders.

    Returns
    -------
    dict mapping ``"{asset_x}_{asset_y}"`` -> run_mfcca_pair result dict.
    """
    print(f"\n--- Full-sample MFCCA ({len(ASSET_PAIRS)} pairs, {len(scales)} scales) ---")

    # Demean returns over the full sample
    dm_returns = demean_returns(returns_df[asset_cols])

    results: dict[str, dict] = {}
    for i, (ax_label, ay_label) in enumerate(ASSET_PAIRS, start=1):
        if ax_label not in asset_cols or ay_label not in asset_cols:
            continue
        print(
            f"  [{i:02d}/{len(ASSET_PAIRS)}] {ax_label} x {ay_label} ... ",
            end="", flush=True,
        )
        x = dm_returns[ax_label].values
        y = dm_returns[ay_label].values

        res = run_mfcca_pair(
            x, y,
            asset_x=ax_label,
            asset_y=ay_label,
            regime="Full",
            scales=scales,
            q_grid=q_grid,
            detrend_order=DETREND_ORDER,
            cs_variant=CS_VARIANT,
        )
        results[_pair_label(ax_label, ay_label)] = res

        # Print quick summary
        q2_idx = q_grid.index(2) if 2 in q_grid else -1
        rho_q2_mean = float(np.nanmean(res["rho"][:, q2_idx])) if q2_idx >= 0 else np.nan
        print(
            f"delta_h={res['delta_h']:.4f}  "
            f"lambda_xy(q=2)={res['lambda_xy'][q2_idx]:.4f}  "
            f"mean_rho(q=2)={rho_q2_mean:.4f}"
        )

    return results


# ---------------------------------------------------------------------------
# Regime-specific MFCCA
# ---------------------------------------------------------------------------

def run_regime_analysis(
    returns_df: pd.DataFrame,
    regime_labels: pd.Series,
    asset_cols: list[str],
    q_grid: list,
) -> dict[str, dict[str, dict]]:
    """Run MFCCA for equity-commodity pairs within each market regime.

    Parameters
    ----------
    returns_df    : pd.DataFrame
        Returns DataFrame.
    regime_labels : pd.Series
        Integer regime codes aligned with *returns_df*.
    asset_cols    : list[str]
        Asset column names.
    q_grid        : list
        Moment orders.

    Returns
    -------
    dict mapping regime_code -> pair_label -> run_mfcca_pair result.
    """
    print(f"\n--- Regime-specific MFCCA ({len(EQUITY_COMMODITY_PAIRS)} pairs) ---")
    regime_results: dict[str, dict[str, dict]] = {}

    # Fixed chronological order for the three regimes
    for code in ["pre_covid", "covid", "ru_war"]:
        regime_name = REGIME_NAME_MAP[code]
        mask = regime_labels == code
        regime_returns = returns_df.loc[mask, asset_cols]
        N_regime = len(regime_returns)
        scales_r = regime_scales(N_regime)

        print(
            f"\n  Regime: {regime_name} ({N_regime} days, "
            f"scales {scales_r[0] if len(scales_r) else 'N/A'} - "
            f"{scales_r[-1] if len(scales_r) else 'N/A'})"
        )

        if len(scales_r) == 0:
            print(f"    Skipped (regime too short).")
            regime_results[code] = {}
            continue

        # Demean within the regime
        dm_regime = demean_returns(regime_returns)
        pair_results: dict[str, dict] = {}

        for j, (ax_label, ay_label) in enumerate(EQUITY_COMMODITY_PAIRS, start=1):
            if ax_label not in asset_cols or ay_label not in asset_cols:
                continue
            print(
                f"    [{j}/{len(EQUITY_COMMODITY_PAIRS)}] "
                f"{ax_label} x {ay_label} ... ",
                end="", flush=True,
            )
            x = dm_regime[ax_label].values
            y = dm_regime[ay_label].values

            res = run_mfcca_pair(
                x, y,
                asset_x=ax_label,
                asset_y=ay_label,
                regime=regime_name,
                scales=scales_r,
                q_grid=q_grid,
                detrend_order=DETREND_ORDER,
                cs_variant=CS_VARIANT,
            )
            pair_results[_pair_label(ax_label, ay_label)] = res

            q2_idx = q_grid.index(2) if 2 in q_grid else -1
            print(
                f"delta_h={res['delta_h']:.4f}  "
                f"lambda_xy(q=2)={res['lambda_xy'][q2_idx]:.4f}"
            )

        regime_results[code] = pair_results

    return regime_results


# ---------------------------------------------------------------------------
# Figure 1 — Cumulative log-price with regime shading
# ---------------------------------------------------------------------------

def fig_prices(
    returns_df: pd.DataFrame,
    regime_labels: pd.Series,
    asset_cols: list[str],
    out_path: str,
) -> None:
    """Generate Fig 1: cumulative log-return (proxy for log-price) per asset.

    Parameters
    ----------
    returns_df    : pd.DataFrame
        Log-return DataFrame.
    regime_labels : pd.Series
        Integer regime codes (aligned index).
    asset_cols    : list[str]
        Asset columns to plot.
    out_path      : str
        Full path for the output PNG.
    """
    dates = returns_df.index
    n_assets = len(asset_cols)
    fig, axes = plt.subplots(n_assets, 1, figsize=(12, 2.8 * n_assets), sharex=True)
    if n_assets == 1:
        axes = [axes]

    for ax, col in zip(axes, asset_cols):
        cum_ret = returns_df[col].cumsum()
        ax.plot(dates, cum_ret, lw=1.2, color="steelblue", label=col)
        _add_regime_shading(ax, dates, regime_labels)
        ax.set_ylabel("Cum. log-return", fontsize=9)
        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", alpha=0.3, lw=0.5)

    # Shared regime legend on the bottom axis
    legend_patches = _regime_legend_patches()
    axes[-1].legend(
        handles=legend_patches, loc="lower right",
        fontsize=8, framealpha=0.7,
    )
    axes[-1].set_xlabel("Date", fontsize=9)

    fig.suptitle("Cumulative Log-Returns by Asset and Regime", fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Figure 2 — Return time series with regime shading
# ---------------------------------------------------------------------------

def fig_returns(
    returns_df: pd.DataFrame,
    regime_labels: pd.Series,
    asset_cols: list[str],
    out_path: str,
) -> None:
    """Generate Fig 2: log-return time series per asset with regime shading.

    Parameters
    ----------
    returns_df    : pd.DataFrame
        Log-return DataFrame.
    regime_labels : pd.Series
        Integer regime codes.
    asset_cols    : list[str]
        Asset columns to plot.
    out_path      : str
        Full path for the output PNG.
    """
    dates = returns_df.index
    n_assets = len(asset_cols)
    fig, axes = plt.subplots(n_assets, 1, figsize=(12, 2.5 * n_assets), sharex=True)
    if n_assets == 1:
        axes = [axes]

    for ax, col in zip(axes, asset_cols):
        ax.plot(dates, returns_df[col], lw=0.6, color="steelblue", alpha=0.85)
        _add_regime_shading(ax, dates, regime_labels)
        ax.set_ylabel("Log-return", fontsize=9)
        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.tick_params(labelsize=8)
        ax.axhline(0, color="black", lw=0.5, ls="--", alpha=0.5)
        ax.grid(axis="y", alpha=0.3, lw=0.5)

    legend_patches = _regime_legend_patches()
    axes[-1].legend(
        handles=legend_patches, loc="lower right",
        fontsize=8, framealpha=0.7,
    )
    axes[-1].set_xlabel("Date", fontsize=9)

    fig.suptitle("Log-Returns by Asset and Regime", fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Figure 3 — rho_q(s) heatmaps
# ---------------------------------------------------------------------------

def fig_rho_heatmaps(
    full_results: dict[str, dict],
    out_dir: str,
) -> None:
    """Generate Fig 3: one rho_q(s) heatmap per equity-commodity pair.

    For each pair the rho matrix (shape: scales x q_grid) is displayed as a
    seaborn heatmap with q on the y-axis and scale on the x-axis.

    Parameters
    ----------
    full_results : dict
        Full-sample MFCCA results keyed by pair label.
    out_dir      : str
        Directory in which to write the PNG files.
    """
    for ax_label, ay_label in EQUITY_COMMODITY_PAIRS:
        key = _pair_label(ax_label, ay_label)
        if key not in full_results:
            continue

        res     = full_results[key]
        rho_mat = res["rho"]        # shape (n_scales, n_q)
        scales  = res["scales"]
        q_grid  = res["q_grid"]

        # Transpose so rows = q (y-axis), columns = scales (x-axis)
        rho_T = rho_mat.T           # shape (n_q, n_scales)

        # Subsample scales for readable x-axis labels (show at most 20 ticks)
        n_scales = len(scales)
        tick_step = max(1, n_scales // 20)
        x_tick_pos = list(range(0, n_scales, tick_step))
        x_tick_labels = [str(scales[i]) for i in x_tick_pos]

        fig, ax = plt.subplots(figsize=(11, 4))

        # Replace NaN with 0 for display (NaN cells shown in white via mask)
        rho_plot = np.where(np.isfinite(rho_T), rho_T, np.nan)
        sns.heatmap(
            rho_plot,
            ax=ax,
            cmap="RdBu_r",
            vmin=-1.0, vmax=1.0,
            xticklabels=False,
            yticklabels=[str(q) for q in q_grid],
            linewidths=0,
            cbar_kws={"label": r"$\rho_q(s)$", "shrink": 0.8},
        )
        # Manually set x-tick positions and labels
        ax.set_xticks(x_tick_pos)
        ax.set_xticklabels(x_tick_labels, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(len(q_grid)))
        ax.set_yticklabels([str(q) for q in q_grid], rotation=0, fontsize=8)

        ax.set_xlabel("Scale s (trading days)", fontsize=10)
        ax.set_ylabel("Moment q", fontsize=10)
        ax.set_title(
            rf"$\rho_q(s)$ Heatmap — {ax_label} vs {ay_label} (Full Sample)",
            fontsize=11, fontweight="bold",
        )

        fig.tight_layout()
        out_path = os.path.join(out_dir, f"fig3_rho_heatmap_{key}.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Figure 4 — Scaling-exponent profiles h_xy(q) by regime
# ---------------------------------------------------------------------------

def fig_hxy_profiles(
    full_results: dict[str, dict],
    regime_results: dict[str, dict[str, dict]],
    out_path: str,
) -> None:
    """Generate Fig 4: lambda_xy(q) profiles for equity-commodity pairs by regime.

    One subplot per equity-commodity pair; each subplot contains one line
    for the full sample and one line per regime.

    Parameters
    ----------
    full_results   : dict
        Full-sample MFCCA results.
    regime_results : dict
        Regime-specific MFCCA results.
    out_path       : str
        Full path for the output PNG.
    """
    n_pairs = len(EQUITY_COMMODITY_PAIRS)
    fig, axes = plt.subplots(1, n_pairs, figsize=(4 * n_pairs, 4.5), sharey=False)
    if n_pairs == 1:
        axes = [axes]

    # Style: full sample = black dashed; regimes = coloured solid (chronological order)
    style_full   = {"color": "black",  "ls": "--",  "lw": 1.8, "label": "Full"}
    regime_order  = ["pre_covid", "covid", "ru_war"]
    style_regime  = [
        {"color": "#388e3c", "ls": "-", "lw": 1.4},   # green: Pre-COVID
        {"color": "#c62828", "ls": "-", "lw": 1.4},   # red:   COVID
        {"color": "#1565c0", "ls": "-", "lw": 1.4},   # blue:  Russia-Ukraine War
    ]

    for ax, (ax_label, ay_label) in zip(axes, EQUITY_COMMODITY_PAIRS):
        key = _pair_label(ax_label, ay_label)

        # Full sample
        if key in full_results:
            res = full_results[key]
            ax.plot(res["q_grid"], res["lambda_xy"], **style_full)

        # Each regime in chronological order
        for code, style in zip(regime_order, style_regime):
            regime_pair_results = regime_results.get(code, {})
            if key not in regime_pair_results:
                continue
            r = regime_pair_results[key]
            ax.plot(
                r["q_grid"],
                r["lambda_xy"],
                label=REGIME_NAME_MAP[code],
                **style,
            )

        ax.axhline(0.5, color="grey", lw=0.8, ls=":", alpha=0.6)   # H = 0.5 reference
        ax.set_xlabel("Moment q", fontsize=9)
        ax.set_ylabel(r"$\lambda_{xy}(q)$", fontsize=9)
        ax.set_title(f"{ax_label} vs {ay_label}", fontsize=10, fontweight="bold")
        ax.legend(fontsize=8, loc="best")
        ax.grid(alpha=0.3, lw=0.5)

    fig.suptitle(
        r"Cross-Correlation Scaling Exponents $\lambda_{xy}(q)$ by Regime",
        fontsize=12, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Figure 5 — Log-log fluctuation plots at q = 2
# ---------------------------------------------------------------------------

def fig_loglog_q2(
    full_results: dict[str, dict],
    q_grid: list,
    out_path: str,
) -> None:
    """Generate Fig 5: log|F_xy(s, q=2)| vs log(s) for equity-commodity pairs.

    Each line represents one pair; the slope gives lambda_xy(q=2).

    Parameters
    ----------
    full_results : dict
        Full-sample MFCCA results.
    q_grid       : list
        Moment orders (used to locate q=2 index).
    out_path     : str
        Full path for the output PNG.
    """
    q2_idx = q_grid.index(2) if 2 in q_grid else None
    if q2_idx is None:
        print("  fig5 skipped: q=2 not in q_grid.")
        return

    # Use equity-commodity pairs for a clean plot
    plot_pairs = EQUITY_COMMODITY_PAIRS
    colors = plt.cm.tab10(np.linspace(0, 1, len(plot_pairs)))

    fig, ax = plt.subplots(figsize=(8, 5))

    for (ax_label, ay_label), colour in zip(plot_pairs, colors):
        key = _pair_label(ax_label, ay_label)
        if key not in full_results:
            continue
        res    = full_results[key]
        scales = res["scales"]
        F_xy   = res["F_xy"][:, q2_idx]
        lam    = res["lambda_xy"][q2_idx]
        r2     = res["r2"][q2_idx]

        # Restrict to valid (finite, positive) entries
        abs_F = np.abs(F_xy)
        valid = np.isfinite(abs_F) & (abs_F > 0)
        if valid.sum() < 2:
            continue

        log_s = np.log(scales[valid].astype(float))
        log_F = np.log(abs_F[valid])

        ax.scatter(log_s, log_F, s=15, alpha=0.6, color=colour)
        # Regression line over the full valid range
        fit_x = np.array([log_s.min(), log_s.max()])
        fit_y = lam * fit_x + np.polyfit(log_s, log_F, 1)[1]
        ax.plot(
            fit_x, fit_y,
            color=colour, lw=1.8,
            label=f"{ax_label}-{ay_label}: λ={lam:.3f}, R²={r2:.3f}",
        )

    ax.set_xlabel(r"$\ln(s)$", fontsize=11)
    ax.set_ylabel(r"$\ln|F_{xy}(s,\,q=2)|$", fontsize=11)
    ax.set_title(
        r"Log-Log Fluctuation Function $F_{xy}(s, q=2)$ — Full Sample",
        fontsize=11, fontweight="bold",
    )
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3, lw=0.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ---------------------------------------------------------------------------
# Results export
# ---------------------------------------------------------------------------

def save_mfcca_csv(
    full_results: dict[str, dict],
    regime_results: dict[str, dict[str, dict]],
    q_grid: list,
    out_path: str,
) -> pd.DataFrame:
    """Save MFCCA results to a tidy CSV file.

    One row per (pair, regime, q) combination containing the scaling
    exponent, R^2, delta_h, and rho statistics.

    Parameters
    ----------
    full_results   : dict
        Full-sample MFCCA results.
    regime_results : dict
        Regime-specific MFCCA results.
    q_grid         : list
        Moment orders.
    out_path       : str
        Destination CSV file path.

    Returns
    -------
    pd.DataFrame
        The exported results table.
    """
    records = []

    def _extract_rows(res: dict, pair_label: str, regime_label: str) -> None:
        lambda_xy = res["lambda_xy"]
        r2_arr    = res["r2"]
        rho_mat   = res["rho"]     # shape (n_scales, n_q)
        delta_h   = res["delta_h"]

        for qi, q in enumerate(q_grid):
            rho_col = rho_mat[:, qi]
            records.append({
                "pair":            pair_label,
                "asset_x":         res["asset_x"],
                "asset_y":         res["asset_y"],
                "regime":          regime_label,
                "q":               q,
                "lambda_xy":       float(lambda_xy[qi]) if np.isfinite(lambda_xy[qi]) else np.nan,
                "r2":              float(r2_arr[qi])    if np.isfinite(r2_arr[qi])    else np.nan,
                "delta_h":         float(delta_h)       if np.isfinite(delta_h)       else np.nan,
                "rho_mean":        float(np.nanmean(rho_col)),
                "rho_std":         float(np.nanstd(rho_col)),
                "rho_min":         float(np.nanmin(rho_col)),
                "rho_max":         float(np.nanmax(rho_col)),
            })

    # Full-sample rows
    for key, res in full_results.items():
        _extract_rows(res, key, "Full")

    # Regime rows
    for code, pair_dict in regime_results.items():
        regime_name = REGIME_NAME_MAP.get(code, str(code))
        for key, res in pair_dict.items():
            _extract_rows(res, key, regime_name)

    df = pd.DataFrame(records)
    df.to_csv(out_path, index=False)
    print(f"  Saved: {out_path}  ({len(df)} rows)")
    return df


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def print_summary(
    full_results: dict[str, dict],
    regime_results: dict[str, dict[str, dict]],
    q_grid: list,
) -> None:
    """Print a tabular summary of delta_h, lambda_xy(q=2), and mean rho(q=2).

    Parameters
    ----------
    full_results   : dict
        Full-sample MFCCA results.
    regime_results : dict
        Regime-specific MFCCA results.
    q_grid         : list
        Moment orders.
    """
    q2_idx = q_grid.index(2) if 2 in q_grid else -1

    hdr = (
        f"{'Pair':<18} {'Regime':<14} "
        f"{'delta_h':>8} {'lambda(q=2)':>12} {'rho_q2_mean':>12}"
    )
    sep = "-" * len(hdr)
    print(f"\n{sep}")
    print(hdr)
    print(sep)

    def _print_row(res: dict, regime_label: str) -> None:
        lam_q2   = float(res["lambda_xy"][q2_idx]) if q2_idx >= 0 else np.nan
        rho_q2   = float(np.nanmean(res["rho"][:, q2_idx])) if q2_idx >= 0 else np.nan
        delta_h  = float(res["delta_h"])
        pair_lbl = f"{res['asset_x']}-{res['asset_y']}"
        print(
            f"{pair_lbl:<18} {regime_label:<14} "
            f"{delta_h:>8.4f} {lam_q2:>12.4f} {rho_q2:>12.4f}"
        )

    for key, res in full_results.items():
        _print_row(res, "Full")

    print(sep)
    for code, pair_dict in regime_results.items():
        regime_name = REGIME_NAME_MAP.get(code, str(code))
        for key, res in pair_dict.items():
            _print_row(res, regime_name)

    print(sep)


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def main() -> None:
    """Run Experiment 1 end-to-end."""
    _ensure_dir(RESULTS_DIR)

    # ------------------------------------------------------------------ #
    # 1. Load data
    # ------------------------------------------------------------------ #
    print("=" * 60)
    print("Experiment 1 — MFCCA Analysis")
    print("=" * 60)
    returns_df, regime_labels, asset_cols = load_data()
    N_full = len(returns_df)

    # ------------------------------------------------------------------ #
    # 2. Descriptive statistics
    # ------------------------------------------------------------------ #
    print("\n--- Descriptive Statistics ---")
    desc_stats = compute_descriptive_stats(returns_df[asset_cols])
    stats_path = os.path.join(RESULTS_DIR, "descriptive_stats.csv")
    desc_stats.to_csv(stats_path)
    print(desc_stats[["mean", "std", "skewness", "kurtosis"]].round(6).to_string())
    print(f"  Saved: {stats_path}")

    # ------------------------------------------------------------------ #
    # 3. Define scales
    # ------------------------------------------------------------------ #
    scales_full = full_sample_scales(N_full)
    print(
        f"\nFull-sample scales: {scales_full[0]} to {scales_full[-1]} "
        f"(step {SCALE_STEP}, {len(scales_full)} values)"
    )

    # ------------------------------------------------------------------ #
    # 4. Full-sample MFCCA (all 10 pairs)
    # ------------------------------------------------------------------ #
    full_results = run_full_sample(returns_df, asset_cols, scales_full, Q_GRID)

    # ------------------------------------------------------------------ #
    # 5. Regime-specific MFCCA (4 equity-commodity pairs x 3 regimes)
    # ------------------------------------------------------------------ #
    regime_results = run_regime_analysis(
        returns_df, regime_labels, asset_cols, Q_GRID
    )

    # ------------------------------------------------------------------ #
    # 6. Figures
    # ------------------------------------------------------------------ #
    print("\n--- Generating Figures ---")

    # Fig 1: prices
    fig_prices(
        returns_df, regime_labels, asset_cols,
        os.path.join(RESULTS_DIR, "fig1_prices.png"),
    )

    # Fig 2: returns
    fig_returns(
        returns_df, regime_labels, asset_cols,
        os.path.join(RESULTS_DIR, "fig2_returns.png"),
    )

    # Fig 3: rho heatmaps (one per equity-commodity pair)
    fig_rho_heatmaps(full_results, RESULTS_DIR)

    # Fig 4: h_xy(q) profiles by regime
    fig_hxy_profiles(
        full_results, regime_results,
        os.path.join(RESULTS_DIR, "fig4_hxy_profiles.png"),
    )

    # Fig 5: log-log fluctuation at q=2
    fig_loglog_q2(
        full_results, Q_GRID,
        os.path.join(RESULTS_DIR, "fig5_loglog_q2.png"),
    )

    # ------------------------------------------------------------------ #
    # 7. Save MFCCA results CSV
    # ------------------------------------------------------------------ #
    print("\n--- Saving Results ---")
    csv_path = os.path.join(RESULTS_DIR, "mfcca_full_results.csv")
    results_df = save_mfcca_csv(full_results, regime_results, Q_GRID, csv_path)

    # ------------------------------------------------------------------ #
    # 8. Print summary table
    # ------------------------------------------------------------------ #
    print_summary(full_results, regime_results, Q_GRID)

    print("\n" + "=" * 60)
    print("Experiment 1 complete.")
    print(f"All outputs written to: {RESULTS_DIR}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
