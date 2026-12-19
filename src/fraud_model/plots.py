"""Charts saved to outputs/figures."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BLUE = "#2a78d6"
INK = "#52514e"


def _clean(ax):
    ax.tick_params(colors=INK, length=0)
    ax.grid(False)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)


def _fraud_rate_bars(ax, train, column, target):
    rates = train.groupby(column)[target].mean().sort_values() * 100
    ax.barh(rates.index.astype(str), rates.values, color=BLUE, height=0.7)
    for pos, value in enumerate(rates.values):
        ax.text(value + 0.1, pos, f"{value:.1f}%", va="center", color=INK, fontsize=9)
    ax.set_title(column, loc="left", fontsize=11)
    ax.set_xlim(0, max(8, rates.max() * 1.2))
    ax.set_xlabel("Fraud rate (%)", color=INK)
    _clean(ax)


def plot_fraud_rates(train: pd.DataFrame, path, target="is_fraud"):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    _fraud_rate_bars(axes[0], train, "device_type", target)
    _fraud_rate_bars(axes[1], train, "auth_method", target)
    fig.suptitle("Fraud rate barely changes by device, but varies widely by authentication method",
                 x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_importance(model, feature_names, path, top=10):
    importance = pd.Series(model.feature_importances_, index=feature_names).nlargest(top).sort_values()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(importance.index, importance.values, color=BLUE, height=0.7)
    ax.set_title(f"Top {top} columns by importance", loc="left", fontsize=13)
    ax.set_xlabel("Importance", color=INK)
    _clean(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
