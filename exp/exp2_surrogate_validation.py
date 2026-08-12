"""
exp2_surrogate_validation.py
----------------------------
Experiment 2 — Phase-Randomized Surrogate Validation of MF-CCA Results.

Tests whether the empirical multifractal cross-correlation width Δh for each
asset pair is statistically significant relative to a null distribution built
from 100 phase-randomized surrogate pairs.

Usage
-----
Run from the project root:
    python exp/exp2_surrogate_validation.py

Outputs
-------
results/surrogate_test_results.csv  — tabular results for all 10 pairs
results/fig6_surrogate_test.png     — bar chart: Δh_real vs surrogate CI
"""

# ---------------------------------------------------------------------------
# Path setup — must come before any src.* or data.* imports so that joblib
# worker processes (which re-import this module's dependencies) also resolve
# the packages correctly.
# ---------------------------------------------------------------------------
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# ---------------------------------------------------------------------------
# Standard library / third-party imports
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # headless rendering — no display required
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from joblib import Parallel, delayed

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
from data.config import (
    ASSET_PAIRS,
    Q_GRID,
    SCALE_MIN,
    SCALE_MAX,
    DETREND_ORDER,
    CS_VARIANT,
    NUM_SURROGATES,
)
from src.mfcca import compute_hxy_profile
from src.surrogates import run_surrogate_test

# ---------------------------------------------------------------------------
# Experiment constants
# ---------------------------------------------------------------------------
N_SURROGATES: int = NUM_SURROGATES       # 100
N_JOBS: int = 4
RANDOM_SEED: int = 42
ALPHA: float = 0.05                       # significance threshold

RESULTS_DIR = os.path.join(_ROOT, "results")
DATA_DIR = os.path.join(_ROOT, "data")
RETURNS_PATH = os.path.join(DATA_DIR, "returns.csv")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_returns(path: str) -> pd.DataFrame:
    """Load the processed log-return matrix from *path*.

    Parameters
    ----------
    path : absolute path to returns.csv

    Returns
    -------
    DataFrame with asset-label columns and a DatetimeIndex.

    Raises
    ------
    FileNotFoundError : if the file does not exist (pipeline not yet run).
    ValueError        : if required asset columns are missing.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Returns file not found: {path}\n"
            "Please run the data pipeline first:\n"
            "    cd /workspace/project/data && python preprocess.py"
        )

    # The CSV uses an unnamed first column as the date index.
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.index.name = "date"

    # Validate that all assets referenced by ASSET_PAIRS are present
    required = {asset for pair in ASSET_PAIRS for asset in pair}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"returns.csv is missing columns for assets: {sorted(missing)}\n"
            f"Found columns: {df.columns.tolist()}"
        )

    return df.dropna()


# ---------------------------------------------------------------------------
# Scale grid
# ---------------------------------------------------------------------------

def build_scales(scale_min: int, scale_max: int, n_scales: int = 20) -> np.ndarray:
    """Return *n_scales* log-spaced integer box sizes in [scale_min, scale_max].

    Parameters
    ----------
    scale_min, scale_max : inclusive range endpoints (trading days)
    n_scales             : number of scale values (default 20)

    Returns
    -------
    scales : 1-D int array with unique values
    """
    raw = np.geomspace(scale_min, scale_max, n_scales)
    return np.unique(np.round(raw).astype(int))


# ---------------------------------------------------------------------------
# Results table
# ---------------------------------------------------------------------------

def build_results_table(test_results: list[dict]) -> pd.DataFrame:
    """Convert a list of surrogate-test result dicts to a formatted DataFrame.

    Parameters
    ----------
    test_results : list of dicts returned by :func:`run_surrogate_test`

    Returns
    -------
    DataFrame with columns: Pair, Delta_h_real, Surr_mean, Surr_std,
                            p_value, Significant_05
    """
    rows = []
    for r in test_results:
        pair_label = f"{r['asset_x']}-{r['asset_y']}"
        rows.append(
            {
                "Pair": pair_label,
                "Delta_h_real": round(r["delta_h_real"], 4),
                "Surr_mean": round(r["surrogate_mean"], 4),
                "Surr_std": round(r["surrogate_std"], 4),
                "p_value": round(r["p_value"], 4),
                "Significant_05": r["significant_05"],
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figure generation
# ---------------------------------------------------------------------------

def plot_surrogate_results(
    test_results: list[dict],
    out_path: str,
    alpha: float = 0.05,
) -> None:
    """Generate a bar chart comparing empirical Δh against surrogate CIs.

    Layout
    ------
    * Blue bars   : empirical Δh_real for each pair.
    * Orange bars : surrogate mean Δh with ±2·σ error bars (≈95 % CI).
    * Stars (*)   : mark pairs whose p-value ≤ alpha (significant).

    Parameters
    ----------
    test_results : list of dicts from :func:`run_surrogate_test`
    out_path     : absolute path where the PNG figure is saved
    alpha        : significance level (default 0.05)
    """
    pair_labels = [f"{r['asset_x']}-{r['asset_y']}" for r in test_results]
    delta_h_real = np.array([r["delta_h_real"] for r in test_results])
    surr_mean = np.array([r["surrogate_mean"] for r in test_results])
    surr_std = np.array([r["surrogate_std"] for r in test_results])
    p_values = np.array([r["p_value"] for r in test_results])
    significant = np.array([r["significant_05"] for r in test_results])

    n_pairs = len(test_results)
    x_pos = np.arange(n_pairs)
    bar_width = 0.35

    fig, ax = plt.subplots(figsize=(14, 6))

    # ---- Empirical Δh bars (colour-coded by significance) -----------------
    real_colors = ["#2196F3" if sig else "#90CAF9" for sig in significant]
    bars_real = ax.bar(
        x_pos - bar_width / 2,
        delta_h_real,
        width=bar_width,
        color=real_colors,
        edgecolor="white",
        linewidth=0.8,
        label=r"$\Delta h_{\mathrm{real}}$",
        zorder=3,
    )

    # ---- Surrogate mean bars with ±2σ error bars (95 % CI under Gaussian) -
    surr_ci = 2.0 * surr_std          # ±2σ ≈ 95 % interval
    bars_surr = ax.bar(
        x_pos + bar_width / 2,
        surr_mean,
        width=bar_width,
        color="#FF7043",
        alpha=0.75,
        edgecolor="white",
        linewidth=0.8,
        label=r"Surrogate mean $\pm 2\sigma$",
        zorder=3,
    )
    ax.errorbar(
        x_pos + bar_width / 2,
        surr_mean,
        yerr=surr_ci,
        fmt="none",
        color="#B71C1C",
        capsize=5,
        linewidth=1.5,
        zorder=4,
    )

    # ---- Significance annotations (*) ------------------------------------
    top_vals = np.maximum(delta_h_real, surr_mean + surr_ci)
    for i, (sig, pv) in enumerate(zip(significant, p_values)):
        if sig:
            ax.text(
                x_pos[i] - bar_width / 2,
                top_vals[i] + 0.01,
                "*",
                ha="center",
                va="bottom",
                fontsize=16,
                color="#1A237E",
                fontweight="bold",
            )
            ax.text(
                x_pos[i] - bar_width / 2,
                top_vals[i] + 0.035,
                f"p={pv:.3f}",
                ha="center",
                va="bottom",
                fontsize=7,
                color="#37474F",
            )

    # ---- Aesthetics -------------------------------------------------------
    ax.set_xticks(x_pos)
    ax.set_xticklabels(pair_labels, rotation=30, ha="right", fontsize=9)
    ax.set_xlabel("Asset Pair", fontsize=11)
    ax.set_ylabel(r"Multifractal Width $\Delta h$", fontsize=11)
    ax.set_title(
        "MF-CCA Surrogate Validation: Multifractal Width per Asset Pair\n"
        r"(Blue = empirical $\Delta h$; Orange = surrogate mean $\pm 2\sigma$; "
        "* p ≤ 0.05)",
        fontsize=10,
        pad=12,
    )
    ax.set_xlim(-0.5, n_pairs - 0.5)
    ax.yaxis.grid(True, linestyle="--", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)

    # Legend: use patch proxies so colour coding is clear
    legend_handles = [
        mpatches.Patch(color="#2196F3", label=r"$\Delta h_{\mathrm{real}}$ (significant, p ≤ 0.05)"),
        mpatches.Patch(color="#90CAF9", label=r"$\Delta h_{\mathrm{real}}$ (not significant)"),
        mpatches.Patch(color="#FF7043", alpha=0.75, label=r"Surrogate mean $\pm 2\sigma$"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=8, framealpha=0.9)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[fig6] Saved → {out_path}")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> pd.DataFrame:
    """Run the full surrogate validation experiment.

    Returns
    -------
    table : DataFrame with one row per asset pair
    """
    # ---- Setup --------------------------------------------------------
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 60)
    print("Experiment 2 — Phase-Randomized Surrogate Validation")
    print("=" * 60)

    # ---- Load data ----------------------------------------------------
    print(f"\nLoading returns: {RETURNS_PATH}")
    returns = load_returns(RETURNS_PATH)
    print(f"  Shape: {returns.shape}  |  Columns: {returns.columns.tolist()}")

    # ---- Build scale grid ---------------------------------------------
    scales = build_scales(SCALE_MIN, SCALE_MAX, n_scales=20)
    print(f"\nScale grid ({len(scales)} values): {scales[0]} … {scales[-1]} days")
    print(f"Q-grid: {Q_GRID}")
    print(f"Surrogates: {N_SURROGATES}  |  Workers: {N_JOBS}  |  Seed: {RANDOM_SEED}")

    # ---- Run surrogate tests for all pairs ----------------------------
    print(f"\nRunning surrogate tests for {len(ASSET_PAIRS)} pairs …")
    test_results = []

    for i, (ax_label, ay_label) in enumerate(ASSET_PAIRS, start=1):
        x = returns[ax_label].values
        y = returns[ay_label].values

        print(f"  [{i:02d}/{len(ASSET_PAIRS)}] {ax_label} × {ay_label} …", end=" ", flush=True)
        result = run_surrogate_test(
            x=x,
            y=y,
            asset_x=ax_label,
            asset_y=ay_label,
            scales=scales,
            q_grid=Q_GRID,
            n_surrogates=N_SURROGATES,
            n_jobs=N_JOBS,
            detrend_order=DETREND_ORDER,
            cs_variant=CS_VARIANT,
            random_seed=RANDOM_SEED,
        )
        test_results.append(result)
        sig_marker = "✓ significant" if result["significant_05"] else "  not sig."
        print(
            f"Δh_real={result['delta_h_real']:.4f}  "
            f"surr_mean={result['surrogate_mean']:.4f}  "
            f"p={result['p_value']:.3f}  {sig_marker}"
        )

    # ---- Build and display results table ---------------------------------
    table = build_results_table(test_results)

    print("\n" + "=" * 60)
    print("Surrogate Test Results")
    print("=" * 60)
    print(table.to_string(index=False))

    # ---- Significant pairs -----------------------------------------------
    sig_pairs = table[table["Significant_05"]]["Pair"].tolist()
    if sig_pairs:
        print(f"\nSignificant pairs (p ≤ {ALPHA}): {', '.join(sig_pairs)}")
    else:
        print(f"\nNo pairs reached significance at p ≤ {ALPHA}.")

    # ---- Save results table ----------------------------------------------
    csv_path = os.path.join(RESULTS_DIR, "surrogate_test_results.csv")
    table.to_csv(csv_path, index=False)
    print(f"\n[table] Saved → {csv_path}")

    # ---- Generate figure -------------------------------------------------
    fig_path = os.path.join(RESULTS_DIR, "fig6_surrogate_test.png")
    plot_surrogate_results(test_results, fig_path, alpha=ALPHA)

    print("\nExperiment 2 complete.\n")
    return table


if __name__ == "__main__":
    main()
