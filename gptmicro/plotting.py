"""Performance-metric visualisation across hypotheses.

The original notebooks repeated ~500 lines of branching matplotlib code to plot
MSE / R^2 for whichever of train/validation/test happened to be available. That
logic is consolidated here into a single reusable helper.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

_COLORS = {"train": "#0c6cda", "val": "#ff7b00", "test": "#52d109"}
_LABELS = {"train": "Training", "val": "Validation", "test": "Testing"}


def plot_metric_bars(metrics, title="Model performance across hypotheses",
                     save_path=None, show=True):
    """Bar charts of MSE (top row) and R^2 (bottom row) per hypothesis.

    ``metrics`` maps a split name ('train' | 'val' | 'test') to a dict with keys
    ``'mse'`` and ``'r2'`` (equal-length sequences). Only the splits present are
    plotted, each in its own column.
    """
    splits = [s for s in ("train", "val", "test")
              if s in metrics and len(metrics[s].get("mse", [])) > 0]
    if not splits:
        print("No metrics available to plot.")
        return None

    n = len(splits)
    fig, axes = plt.subplots(2, n, figsize=(6.5 * n, 10), squeeze=False)
    fig.suptitle(title, fontsize=16)

    for col, split in enumerate(splits):
        mse = metrics[split]["mse"]
        r2 = metrics[split]["r2"]
        x = np.arange(1, len(mse) + 1)
        color = _COLORS[split]

        axes[0, col].bar(x, mse, color=color, alpha=0.7, edgecolor="black")
        axes[0, col].set_title(f"{_LABELS[split]} MSE", fontsize=14)
        axes[0, col].set_xlabel("Hypothesis")
        axes[0, col].set_ylabel("MSE")

        axes[1, col].bar(x, r2, color=color, alpha=0.7, edgecolor="black")
        axes[1, col].set_title(f"{_LABELS[split]} R²", fontsize=14)
        axes[1, col].set_xlabel("Hypothesis")
        axes[1, col].set_ylabel("R² Score")
        finite = [v for v in r2 if np.isfinite(v)]
        if finite:
            axes[1, col].set_ylim(0.9 * min(finite), 1.1 * max(finite))

    fig.tight_layout()
    fig.subplots_adjust(top=0.93)
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved plot: {save_path}")
    if show:
        plt.show()
    return fig
