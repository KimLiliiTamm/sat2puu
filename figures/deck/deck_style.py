"""Dark look for the charts that go on the team's slide deck as full-slide pictures.

    .venv/bin/python figures/deck/fig_progress_steps.py     # writes figures/deck/out/progress_steps.png

A picture is the whole 16:9 slide (10 x 5.625 in, 1920 x 1080 px) with a transparent background: the
deck's dark frame and panel show through, and the plot stays inside the panel. Sizes are slide points,
so 14 here is 14 pt on the slide. Data and bar helpers come from ../style.py, imported here as s.
preview(name) lays a picture over a stand-in for the slide, to look at it without the deck."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import style as s  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"

# the deck's colours
FRAME = "#141712"      # the slide's background
PANEL = "#20251e"      # the panel on it: also for marks that must read as background
TEXT = "#ffffff"
TEXT_2 = "#c3ccbf"     # tick labels, axis titles, legend
TEXT_3 = "#8e988a"     # quiet marks
GRID = "#353d32"
BASELINE = "#5a6456"
# the deck's two accents and its pale green; on the slide "Results and model comparison" the final
# model is GREEN and our XGBoost GREEN_PALE, and the names in the keys follow that slide too
GREEN_DARK, GREEN, GREEN_PALE = "#4c6448", "#7ca276", "#c5d6bf"
# error in pp on a dark ground: small is close to the panel, large is bright
ERROR_CMAP = LinearSegmentedColormap.from_list(
    "deck_error", ["#33452f", GREEN_DARK, "#64875e", GREEN, "#a3bf9c", GREEN_PALE, "#e8f0e4"])
# the demo's status colours, lifted for a dark ground
CONFIDENCE_COLORS = {"high": "#58c46a", "medium": "#f0b23e", "low": "#f0625f"}

FONT = "PT Serif"      # the deck's text is Lora; PT Serif is the closest face installed here
TEXT_SIZE, VALUE_SIZE = 14, 15
SLIDE = (10.0, 5.625)  # inches
DPI = 192              # 1920 x 1080 px
# the panel covers x 0.37-9.64 in and y 0.375-5.24 in of the slide, measured from the top left
PANEL_BOX = (0.37, 0.375, 9.64, 5.24)
# the plot with its labels fills this box inside the panel: left, top, right, bottom in inches
BOX = (0.87, 0.80, 9.14, 4.86)


def figure(box=BOX):
    """One axes on a slide-sized transparent figure; the axes with its labels fills box."""
    s.use_style()
    plt.rcParams.update({
        "font.family": "serif", "font.serif": [FONT], "font.size": TEXT_SIZE, "text.color": TEXT,
        "axes.labelcolor": TEXT_2, "axes.labelsize": TEXT_SIZE, "axes.edgecolor": BASELINE, "axes.facecolor": "none",
        "grid.color": GRID, "xtick.color": BASELINE, "ytick.color": BASELINE,
        "xtick.labelcolor": TEXT_2, "ytick.labelcolor": TEXT_2, "xtick.labelsize": TEXT_SIZE, "ytick.labelsize": TEXT_SIZE,
        "legend.labelcolor": TEXT_2, "legend.fontsize": TEXT_SIZE,
        "figure.facecolor": "none", "savefig.facecolor": "none",
    })
    width, height = SLIDE
    left, top, right, bottom = box
    fig, ax = plt.subplots(figsize=SLIDE, layout="constrained")
    fig.get_layout_engine().set(rect=(left / width, 1 - bottom / height, (right - left) / width, (bottom - top) / height),
                                w_pad=0, h_pad=0)
    return fig, ax


def axes_style(ax, grid="y", spines=("bottom",)):
    """Hairline grid on one axis ("x", "y" or None) and only the named spines, as style.axes_style."""
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(side in spines)
    if grid:
        ax.grid(True, axis=grid, color=GRID, linewidth=0.9)
    ax.tick_params(length=0)


def on_panel(color, amount):
    """The colour at this opacity over the panel, as an opaque colour."""
    return to_hex([amount * c + (1 - amount) * p for c, p in zip(to_rgb(color), to_rgb(PANEL))])


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=DPI, transparent=True)
    plt.close(fig)
    print(f"wrote {OUT / name}.png")


def preview(name, folder):
    """The picture over a stand-in for the slide (frame and panel), written to folder/<name>.png."""
    from PIL import Image, ImageDraw
    picture = Image.open(OUT / f"{name}.png").convert("RGBA")
    slide = Image.new("RGBA", picture.size, FRAME)
    ImageDraw.Draw(slide).rectangle([round(v * DPI) for v in PANEL_BOX], fill=PANEL)
    Path(folder).mkdir(parents=True, exist_ok=True)
    Image.alpha_composite(slide, picture).convert("RGB").save(Path(folder) / f"{name}.png")
