"""One chart style for every figure in the project.

Colours follow a fixed order and each colour keeps one meaning throughout,
so a reader who has seen one figure can read the next. The palette was
checked for colour-vision-deficiency separation. Some of its colours have
low contrast against white, so every figure labels its key marks directly
and the data behind each figure is saved as a CSV table next to it.
"""
import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
MAGENTA, GREEN, VIOLET, RED = "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
CATEGORICAL = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
SEQUENTIAL = ["#cce3fd", "#99c6fa", "#62a4f2", "#257de0", "#1a5fb4", "#0e3d7e"]
INK, INK_SOFT, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#b8b8b8"

# Fixed meanings used across figures.
COLOUR_BASELINE = NEUTRAL      # everyone else, or a reference distribution
COLOUR_FOCUS = ORANGE          # the people or records a figure is about
COLOUR_PRIMARY = BLUE          # the main series
COLOUR_SCENE = RED             # the crime scene marker (reserved)


def use_style():
    """Apply the shared matplotlib settings."""
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "font.family": "DejaVu Sans", "font.size": 10,
        "text.color": INK, "axes.labelcolor": INK_SOFT, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 9.5, "xtick.color": INK_SOFT, "ytick.color": INK_SOFT,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.edgecolor": NEUTRAL, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
        "lines.linewidth": 2.0, "lines.markersize": 5,
        "legend.frameon": False, "legend.fontsize": 9,
        "axes.prop_cycle": matplotlib.cycler(color=CATEGORICAL),
    })


def save(fig, folder, name):
    """Save a figure as PNG and close it."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def label_points(ax, xs, ys, labels, dx=6, dy=4, **kwargs):
    """Write a short label next to each point."""
    for x, y, text in zip(xs, ys, labels):
        ax.annotate(str(text), (x, y), xytext=(dx, dy), textcoords="offset points",
                    fontsize=8.5, color=INK, **kwargs)


def date_axis(ax, fmt="%d %b", interval_days=7):
    """Short date labels at a fixed spacing, so they never overlap."""
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=interval_days))
    ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))
    ax.set_xlabel("")
