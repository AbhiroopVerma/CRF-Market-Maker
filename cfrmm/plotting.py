"""One consistent, quiet chart style for every figure in the project."""

from __future__ import annotations

import matplotlib.pyplot as plt

# Categorical slots, always assigned in this order (never cycled / re-ranked).
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
)
INK, INK_2 = "#191919", "#666666"  # primary / secondary text
GRID, AXIS = "#e7e7e7", "#c2c2c2"
REFERENCE = "#8a8a8a"  # dashed reference lines (1/sqrt(T), known values)


def use_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 10,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "lines.linewidth": 2.0,
            "lines.markersize": 5,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "legend.labelcolor": INK_2,
            "font.size": 10,
            "text.color": INK,
            "figure.dpi": 110,
        }
    )
