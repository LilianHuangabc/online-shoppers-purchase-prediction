"""Shared matplotlib style so every figure in the project looks the same."""
import matplotlib.pyplot as plt

from . import config


def set_style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "font.size": 12, "axes.titlesize": 14, "axes.titleweight": "bold", "axes.labelsize": 12,
        "axes.edgecolor": config.GRID, "axes.labelcolor": config.TEXT_PRIMARY,
        "text.color": config.TEXT_PRIMARY,
        "xtick.color": config.TEXT_SECONDARY, "ytick.color": config.TEXT_SECONDARY,
        "axes.grid": True, "grid.color": config.GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "legend.frameon": False, "lines.linewidth": 2,
    })


def save(fig, name):
    config.FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(config.FIG_DIR / f"{name}.png")
