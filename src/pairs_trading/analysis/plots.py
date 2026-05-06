"""Plot generation."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pairs_trading.paths import PLOTS_DIR, ensure_directories


def _plot_path(output_name: str) -> str:
    return str(PLOTS_DIR / output_name)


def plot_equity_curve(
    combined: pd.DataFrame,
    output_name: str = "combined_equity_curve.png",
    title: str = "Equal-Weight Combined Equity Curve",
) -> None:
    """Save combined equity curve."""
    if combined.empty:
        return
    ensure_directories()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(pd.to_datetime(combined["date"]), combined["equity"])
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Growth of $1")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(_plot_path(output_name), dpi=150)
    plt.close(fig)


def plot_drawdown(
    combined: pd.DataFrame,
    output_name: str = "combined_drawdown.png",
    title: str = "Combined Portfolio Drawdown",
) -> None:
    """Save combined drawdown plot."""
    if combined.empty:
        return
    ensure_directories()
    df = combined.sort_values("date").copy()
    df["running_max"] = df["equity"].cummax()
    df["drawdown"] = df["equity"] / df["running_max"] - 1.0

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(pd.to_datetime(df["date"]), df["drawdown"])
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(_plot_path(output_name), dpi=150)
    plt.close(fig)


def plot_signal_counts(
    signals: pd.DataFrame,
    output_name: str = "signal_counts.png",
    title: str = "Signal Counts",
) -> None:
    """Save signal-count plot."""
    if signals.empty:
        return
    ensure_directories()
    counts = signals["signal"].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(counts.index, counts.values)
    ax.set_title(title)
    ax.set_xlabel("Signal")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(_plot_path(output_name), dpi=150)
    plt.close(fig)


def plot_equity_curve_comparison(
    original: pd.DataFrame,
    filtered: pd.DataFrame,
    output_name: str = "equity_curve_comparison.png",
) -> None:
    """Compare original and ML-filtered equity curves."""
    if original.empty and filtered.empty:
        return

    ensure_directories()
    fig, ax = plt.subplots(figsize=(10, 5))
    if not original.empty:
        ax.plot(pd.to_datetime(original["date"]), original["equity"], label="Original")
    if not filtered.empty:
        ax.plot(pd.to_datetime(filtered["date"]), filtered["equity"], label="ML filtered")

    ax.set_title("Original vs ML-Filtered Equity Curve")
    ax.set_xlabel("Date")
    ax.set_ylabel("Growth of $1")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(_plot_path(output_name), dpi=150)
    plt.close(fig)


def plot_trade_pnl_distribution(
    original_trades: pd.DataFrame,
    filtered_trades: pd.DataFrame,
    output_name: str = "trade_pnl_distribution.png",
) -> None:
    """Plot side-by-side trade PnL distributions."""
    original = original_trades["profit"].dropna().to_numpy() if "profit" in original_trades else np.array([])
    filtered = filtered_trades["profit"].dropna().to_numpy() if "profit" in filtered_trades else np.array([])
    if len(original) == 0 and len(filtered) == 0:
        return

    ensure_directories()
    bins_source = np.concatenate([arr for arr in [original, filtered] if len(arr) > 0])
    bins = np.histogram_bin_edges(bins_source, bins=min(20, max(len(bins_source) // 2, 5)))

    fig, ax = plt.subplots(figsize=(10, 5))
    if len(original) > 0:
        ax.hist(original, bins=bins, alpha=0.6, label="Original")
    if len(filtered) > 0:
        ax.hist(filtered, bins=bins, alpha=0.6, label="ML filtered")

    ax.set_title("Trade PnL Distribution")
    ax.set_xlabel("Trade PnL")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(_plot_path(output_name), dpi=150)
    plt.close(fig)


def plot_prediction_accuracy(
    predictions: pd.DataFrame,
    output_name: str = "prediction_accuracy.png",
) -> None:
    """Save a confusion-matrix style prediction accuracy plot."""
    if predictions.empty:
        return

    actual = predictions["profit_label"].astype(int)
    predicted = predictions["predicted_label"].astype(int)

    tn = int(((actual == 0) & (predicted == 0)).sum())
    fp = int(((actual == 0) & (predicted == 1)).sum())
    fn = int(((actual == 1) & (predicted == 0)).sum())
    tp = int(((actual == 1) & (predicted == 1)).sum())
    matrix = np.array([[tn, fp], [fn, tp]])
    accuracy = float((actual == predicted).mean()) if len(predictions) else 0.0

    ensure_directories()
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set_xticks([0, 1], labels=["Pred 0", "Pred 1"])
    ax.set_yticks([0, 1], labels=["Actual 0", "Actual 1"])
    ax.set_title(f"Prediction Accuracy ({accuracy:.1%})")

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color="black")

    fig.tight_layout()
    fig.savefig(_plot_path(output_name), dpi=150)
    plt.close(fig)
