"""One visual style for every figure.

Colour is used for meaning only:

    the three COBRA variants   three hues that stay apart for readers with colour-vision deficiency
                               (checked pairwise; worst pair ΔE 9.2 under deuteranopia)
    BMA baseline               dark neutral
    underlying models          mid grey (context, not the subject of the figure)
    counts and single series   the first hue

A method keeps its colour in every figure. Everything else (grid, axes, text) is neutral.
"""
from __future__ import annotations

INK = "#0b0b0b"            # titles
INK_SECONDARY = "#52514e"  # axis labels, tick labels, annotations
AXIS = "#b5b4ad"           # axis lines and ticks
GRID = "#e9e8e3"           # grid lines
LAND = "#efeeea"           # land on maps
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
BASELINE = "#3d3d3a"       # BMA
CONTEXT = "#9a9993"        # underlying models

VARIANT_COLOURS = {"cobra_conventional": AQUA, "cobra_combined": ORANGE, "delta_cobra": BLUE, "delta_cobra_expanded": BLUE}
VARIANT_MARKERS = {"cobra_conventional": "s", "cobra_combined": "D", "delta_cobra": "o", "delta_cobra_expanded": "o"}
CONTEXT_MARKERS = ["^", "v", "X", "P", "<", ">"]
CONTEXT_DASHES = [(4, 2), (1, 1.5), (5, 1.5, 1, 1.5), (3, 1), (2, 2), (6, 2)]
SINGLE = BLUE

FULL_WIDTH = 7.2           # inches: a figure across both columns of the journal page
COLUMN_WIDTH = 3.5


def apply():
    """Set the style and return (matplotlib.pyplot, seaborn)."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(context="paper", style="white", rc={
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 8,
        "text.color": INK, "axes.titlecolor": INK, "axes.labelcolor": INK_SECONDARY,
        "xtick.color": INK_SECONDARY, "ytick.color": INK_SECONDARY,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.bottom": True, "ytick.left": True, "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.minor.size": 0, "ytick.minor.size": 0,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.7,
        "lines.linewidth": 1.6, "lines.markersize": 5, "lines.markeredgewidth": 0,
        "legend.frameon": False, "legend.handlelength": 2.2,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
        "mathtext.default": "regular",
    })
    return plt, sns


def grid(ax, axis: str = "y"):
    """Light grid lines behind the data, along one axis."""
    ax.grid(True, axis=axis, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def log_axis(ax, axis: str = "x", subs=(1.0,), every: int = 1):
    """A logarithmic axis with plain-number tick labels (0.1, 1, 10, 1,000), never powers of ten.

    subs  : multiples of each power of ten that get a tick, e.g. (1, 2, 5)
    every : label every n-th power of ten (2 -> 0.1, 10, 1,000)
    """
    from matplotlib.ticker import LogLocator, NullFormatter, NullLocator

    which = ax.xaxis if axis == "x" else ax.yaxis
    (ax.set_xscale if axis == "x" else ax.set_yscale)("log")
    which.set_major_locator(LogLocator(base=10.0 ** every, subs=subs, numticks=20))
    which.set_minor_locator(NullLocator())
    which.set_minor_formatter(NullFormatter())
    thousands(ax, axis)


def thousands(ax, axis: str = "y"):
    """Tick labels with a thousands separator (1,000 not 1000 or 10^3)."""
    from matplotlib.ticker import FuncFormatter

    fmt = FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 or v == 0 else f"{v:g}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)
