"""Shared look and data helpers for the slide charts in figures.

    import style as s                       # run scripts from the repo root: .venv/bin/python figures/fig_x.py
    fig, ax = s.figure("wide")              # "wide" 16:9 (1920 x 1080 px), "standard" 4:3 (1440 x 1080), "square" (1080 x 1080)
    s.title(fig, "Finding as a sentence", "What is shown, on how many stands")
    s.note(fig, "Source: final run, 46,828 test stands")
    s.save(fig, "name")                     # out/name.png (200 dpi) and out/name.svg (text kept as text)

figure() applies use_style() and a constrained layout whose box title() and note() shrink, so the
headline, the plot and the note never overlap. Colours: INK / INK_2 / INK_3 for text, SPECIES_COLORS,
MODEL_COLORS, CONFIDENCE_COLORS, ERROR_CMAP (sequential), DIFF_CMAP (diverging). Text never wears a
data colour; identity comes from the mark beside it. Data: load_scored(), stack(), one_network(),
load_metrics(), share_error(), confidence_level().
"""
from __future__ import annotations

import json
import sqlite3
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.transforms import IdentityTransform

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "out"
DATA = HERE / "data"
STORE = ROOT / "data/final_ensemble/store.sqlite"
METRICS = ROOT / "data/final_ensemble/final_metrics.json"
CALIBRATION = ROOT / "data/final_ensemble/calibration.json"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------- ink and surfaces

INK = "#1d2226"        # headlines, values, direct labels
INK_2 = "#5b6369"      # subtitles, tick labels, axis titles, legend
INK_3 = "#8a9197"      # notes, quiet annotations
GRID = "#e7e9eb"       # hairline gridlines
BASELINE = "#c2c7cb"   # the zero line / axis spine
BACKGROUND = "#ffffff"
REGISTER = "#50565c"   # the forest register as a reference series (as in the demo)

# ---------------------------------------------------------------- species

SPECIES = ["MA", "KS", "KU", "LV", "LM", "HB", "OTHER"]
SPECIES_NAMES = {"MA": "Pine", "KS": "Birch", "KU": "Spruce", "LV": "Grey alder",
                 "LM": "Black alder", "HB": "Aspen", "OTHER": "Other"}
# pine, birch, spruce as in the demo; the two alders are one violet family (light grey alder,
# dark black alder), aspen gold, other a neutral grey. validated in this stack order: worst
# adjacent CVD dE 15.1, normal-vision dE 18.0 (only "other" is below the chroma floor, on purpose).
SPECIES_COLORS = {"MA": "#f47230", "KS": "#257de0", "KU": "#00b894", "LV": "#9d86ee",
                  "LM": "#4f2fb8", "HB": "#e8a300", "OTHER": "#9aa0a6"}
# text set inside a species fill (white, except on the light fills)
SPECIES_TEXT = {"MA": "#ffffff", "KS": "#ffffff", "KU": "#ffffff", "LV": "#ffffff",
                "LM": "#ffffff", "HB": INK, "OTHER": "#ffffff"}
# maps and scatters (any two colours can touch): only pine, birch, spruce pass the all-pairs
# check, so every other main species shares one grey there, as in the demo
SPECIES_MAP_COLORS = {"MA": "#f47230", "KS": "#257de0", "KU": "#00b894"}
SPECIES_MAP_REST = "#b4b9be"

# ---------------------------------------------------------------- models

MODELS = ["network", "one_network", "xgb_own", "xgb_thesis", "average"]
MODEL_NAMES = {"network": "Neural network (4 networks averaged)",
               "one_network": "One network",
               "xgb_own": "XGBoost, our features",
               "xgb_thesis": "XGBoost, thesis recipe (Sentinel-2 part)",
               "average": "Average composition"}
MODEL_SHORT = {"network": "Neural network", "one_network": "One network", "xgb_own": "XGBoost, ours",
               "xgb_thesis": "XGBoost, thesis", "average": "Average"}
# emphasis: the network is the one dark indigo, one network its lighter step, the XGBoosts
# slate, the average a pale neutral. all five pass the all-pairs check (CVD dE >= 15.9,
# normal-vision dE >= 16.5); the pale ones are below 3:1, so their values are always written.
MODEL_COLORS = {"network": "#25318a", "one_network": "#5f74e4", "xgb_own": "#596170",
                "xgb_thesis": "#9ca3ac", "average": "#d4d7da"}

# ---------------------------------------------------------------- confidence (expected error)

CONFIDENCE_LEVELS = ["high", "medium", "low"]
CONFIDENCE_LIMITS = (10.0, 20.0)  # expected error in pp: high below 10, medium 10-20, low above 20
CONFIDENCE_NAMES = {"high": "High confidence", "medium": "Medium confidence", "low": "Low confidence"}
CONFIDENCE_RANGES = {"high": "expected error below 10 pp", "medium": "10-20 pp", "low": "above 20 pp"}
# status colours of the demo; always shown with a word or a marker, never colour alone
CONFIDENCE_COLORS = {"high": "#0aac23", "medium": "#e09a00", "low": "#dc3c3d"}
CONFIDENCE_MARKERS = {"high": "o", "medium": "s", "low": "^"}
CONFIDENCE_TEXT = {"high": "#ffffff", "medium": INK, "low": "#ffffff"}

# ---------------------------------------------------------------- growth stages

STAGES = ["L", "K", "V", "Y", "N"]
STAGE_NAMES = {"L": "Pole", "K": "Middle-aged", "V": "Maturing", "Y": "Mature", "N": "Young"}

# ---------------------------------------------------------------- ramps

# error in pp, light (small) to dark (large): the demo's six blues (its map uses these steps)
ERROR_COLORS = ["#b6d5f8", "#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]
ERROR_CMAP = LinearSegmentedColormap.from_list("error", ERROR_COLORS)
# differences: blue (smaller error / better) through a grey midpoint to red (larger / worse)
DIFF_COLORS = ["#0f4a96", "#3f84d6", "#9cc3ee", "#efefef", "#f1a99a", "#d9604d", "#a3271c"]
DIFF_CMAP = LinearSegmentedColormap.from_list("difference", DIFF_COLORS)

# ---------------------------------------------------------------- type and sizes (points)

FONTS = ["Helvetica Neue", "Arial", "DejaVu Sans"]
HEADLINE_SIZE = 20   # fits about 60 characters on one line of a wide chart, 35 on a square one
HEADLINE_WEIGHT = "medium"  # Helvetica Neue Medium
SUBTITLE_SIZE = 14
TEXT_SIZE = 13      # ticks, axis titles, direct labels
VALUE_SIZE = 14     # numbers written on the chart
NOTE_SIZE = 10.5
BIG_SIZE = 30       # one hero number on a chart, if any

KINDS = {"wide": (9.6, 5.4), "standard": (7.2, 5.4), "square": (5.4, 5.4)}  # inches; x200 dpi on save
DPI = 200
MARGIN = 0.42       # inches, left and right page margin; the headline starts here


def use_style():
    """Set matplotlib defaults for slide charts (figure() calls it)."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": FONTS,
        "font.size": TEXT_SIZE,
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "axes.labelsize": TEXT_SIZE,
        "axes.labelpad": 8,
        "axes.edgecolor": BASELINE,
        "axes.linewidth": 0.9,
        "axes.facecolor": BACKGROUND,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.axisbelow": True,
        "axes.titlesize": TEXT_SIZE,
        "axes.titleweight": "medium",
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.prop_cycle": plt.cycler(color=[MODEL_COLORS["network"]]),
        "grid.color": GRID,
        "grid.linewidth": 0.9,
        "grid.linestyle": "-",
        "xtick.color": BASELINE,
        "ytick.color": BASELINE,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "xtick.labelsize": TEXT_SIZE,
        "ytick.labelsize": TEXT_SIZE,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 7,
        "ytick.major.pad": 7,
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,
        "lines.linewidth": 2.2,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "lines.markersize": 7,
        "patch.linewidth": 0,
        "legend.frameon": False,
        "legend.fontsize": TEXT_SIZE,
        "legend.labelcolor": INK_2,
        "legend.handlelength": 1.0,
        "legend.handleheight": 0.8,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.6,
        "legend.borderaxespad": 0,
        "figure.facecolor": BACKGROUND,
        "figure.dpi": 100,
        "savefig.facecolor": BACKGROUND,
        "savefig.dpi": DPI,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })


# ---------------------------------------------------------------- figure, title, note, save

def figure(kind="wide", nrows=1, ncols=1, **subplots_kw):
    """A slide picture: returns (fig, ax) or (fig, axes) like plt.subplots.

    kind: "wide" 16:9, "standard" 4:3, "square". Extra keywords go to plt.subplots
    (sharex, sharey, gridspec_kw, subplot_kw). Without title()/note() the plot fills the page."""
    use_style()
    width, height = KINDS[kind]
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), layout="constrained", **subplots_kw)
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.06, wspace=0.06, hspace=0.08)
    fig._s_top = 0.30 / height       # top band in figure fraction (title() grows it)
    fig._s_bottom = 0.26 / height    # bottom band (note() grows it)
    _apply_rect(fig)
    return fig, axes


def _apply_rect(fig):
    width, height = fig.get_size_inches()
    left = (MARGIN - 0.06) / width
    fig.get_layout_engine().set(rect=(left, fig._s_bottom, 1 - 2 * left, 1 - fig._s_top - fig._s_bottom))


def _wrap(fig, text, size, weight, max_inches):
    """Wrap text to max_inches with the real font, lines balanced (no single orphan word)."""
    lines = _greedy(fig, text, size, weight, max_inches)
    if len(lines) > 1:
        narrower = max_inches
        while narrower > max_inches * 0.5:
            trial = _greedy(fig, text, size, weight, narrower * 0.97)
            if len(trial) > len(lines):
                break
            narrower *= 0.97
            lines = trial
    return lines


def _greedy(fig, text, size, weight, max_inches):
    renderer = fig.canvas.get_renderer()
    probe = fig.text(0, 0, "", fontsize=size, fontweight=weight)
    lines = []
    for paragraph in text.split("\n"):
        line = ""
        for word in paragraph.split(" "):
            candidate = word if not line else line + " " + word
            probe.set_text(candidate)
            if line and probe.get_window_extent(renderer).width / fig.dpi > max_inches:
                lines.append(line)
                line = word
            else:
                line = candidate
        lines.append(line)
    probe.remove()
    return lines


def title(fig, headline, subtitle=None):
    """The chart's headline and subtitle. They are NOT drawn on the picture: the pictures are the
    graphic alone, to be placed on a slide that has its own title. The texts are kept with the
    figure and written to out/captions.json by save(), for the gallery and for slide notes."""
    fig._s_caption = {"headline": headline, "subtitle": subtitle}


def note(fig, text):
    """A source / sample-size line. Not drawn either; kept in out/captions.json."""
    fig._s_note = text


def _height_inches(fig, text):
    return text.get_window_extent(fig.canvas.get_renderer()).height / fig.dpi


def save(fig, name):
    """Write out/<name>.png (200 dpi, white) and out/<name>.svg (text as text), cropped to the
    graphic with a small margin, and the figure's headline, subtitle and note to out/captions.json.
    Closes the figure."""
    import json

    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{suffix}", dpi=DPI, facecolor=BACKGROUND, bbox_inches="tight", pad_inches=0.18)
    captions_file = OUT / "captions.json"
    captions = json.loads(captions_file.read_text(encoding="utf-8")) if captions_file.exists() else {}
    captions[name] = {**getattr(fig, "_s_caption", {"headline": None, "subtitle": None}), "note": getattr(fig, "_s_note", None)}
    captions_file.write_text(json.dumps(dict(sorted(captions.items())), indent=1, ensure_ascii=False), encoding="utf-8")
    plt.close(fig)
    print(f"wrote {OUT / name}.png and .svg")


# ---------------------------------------------------------------- axes helpers

def axes_style(ax, grid="y", spines=("bottom",)):
    """Recessive axes: hairline grid on one axis ("x", "y", "both" or None), only the named spines."""
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(side in spines)
    if grid:
        ax.grid(True, axis=grid, color=GRID, linewidth=0.9)
    ax.tick_params(length=0)


def bars(ax, positions, values, colors, horizontal=True, thickness=0.62, radius=4, start=0.0):
    """Bars from a common baseline with a rounded data end (radius in px at 100 dpi) and a square base.

    positions: bar centres on the category axis; values: bar ends; colors: one colour or a list.
    Returns the patches. Set the value-axis limits yourself (from 0)."""
    colors = [colors] * len(values) if isinstance(colors, str) else list(colors)
    patches = []
    for position, value, color in zip(positions, values, colors):
        patch = _RoundedBar(ax, position, start, value, thickness, radius, horizontal, facecolor=color)
        ax.add_patch(patch)
        patches.append(patch)
    if horizontal:
        ax.update_datalim([(start, min(positions) - thickness / 2), (max(values), max(positions) + thickness / 2)])
    else:
        ax.update_datalim([(min(positions) - thickness / 2, start), (max(positions) + thickness / 2, max(values))])
    ax.autoscale_view()
    return patches


class _RoundedBar(PathPatch):
    """A bar whose path is built in display space at draw time, so the corner stays round at any aspect."""

    def __init__(self, ax, position, start, end, thickness, radius, horizontal, **kw):
        super().__init__(MplPath([(0, 0)]), **kw)
        self._s = (ax, position, start, end, thickness, radius, horizontal)
        self.set_transform(IdentityTransform())

    def get_path(self):
        ax, position, start, end, thickness, radius, horizontal = self._s
        to_display = ax.transData.transform
        if horizontal:
            (x0, y0), (x1, y1) = to_display([(start, position - thickness / 2), (end, position + thickness / 2)])
        else:
            (x0, y0), (x1, y1) = to_display([(position - thickness / 2, start), (position + thickness / 2, end)])
        r = radius * ax.figure.dpi / 100
        if horizontal:
            r = min(r, abs(x1 - x0), abs(y1 - y0) / 2)
            d = 1 if x1 >= x0 else -1
            ylo, yhi = min(y0, y1), max(y0, y1)
            pts = [(x0, ylo), (x1 - d * r, ylo), (x1, ylo), (x1, ylo + r), (x1, yhi - r), (x1, yhi),
                   (x1 - d * r, yhi), (x0, yhi), (x0, ylo)]
        else:
            r = min(r, abs(y1 - y0), abs(x1 - x0) / 2)
            d = 1 if y1 >= y0 else -1
            xlo, xhi = min(x0, x1), max(x0, x1)
            pts = [(xlo, y0), (xlo, y1 - d * r), (xlo, y1), (xlo + r, y1), (xhi - r, y1), (xhi, y1),
                   (xhi, y1 - d * r), (xhi, y0), (xlo, y0)]
        codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO,
                 MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO, MplPath.CLOSEPOLY]
        return MplPath(pts, codes)


def value_labels(ax, positions, values, texts=None, horizontal=True, fmt="{:.1f}", offset=6,
                 color=INK, size=VALUE_SIZE, weight="normal"):
    """Write each value just past its bar end (offset in points). texts overrides fmt per bar.
    The labels sit outside the bars: leave headroom on the value axis (about 10-15 % past the largest)."""
    texts = texts or [fmt.format(v) for v in values]
    out = []
    for position, value, text in zip(positions, values, texts):
        if horizontal:
            out.append(ax.annotate(text, (value, position), xytext=(offset, 0), textcoords="offset points",
                                   ha="left", va="center", fontsize=size, color=color, fontweight=weight))
        else:
            out.append(ax.annotate(text, (position, value), xytext=(0, offset), textcoords="offset points",
                                   ha="center", va="bottom", fontsize=size, color=color, fontweight=weight))
    return out


def direct_label(ax, x, y, text, dx=8, dy=0, color=INK, size=TEXT_SIZE, ha="left", va="center", weight="normal"):
    """A label at a data point, nudged by (dx, dy) points: line ends, a marked extreme, a band."""
    return ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                       fontsize=size, color=color, fontweight=weight)


def legend(ax, items, loc="lower left", anchor=(0, 1.02), ncols=None, marker="s"):
    """A one-row key above the plot. items: [(label, color)] or [(label, color, kind)] with kind
    "patch", "line" or a marker code. Use it for two or more series, beside the direct labels."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = []
    for item in items:
        label, color, kind = (*item, "patch") if len(item) == 2 else item
        if kind == "patch":
            handles.append(Patch(facecolor=color, label=label))
        elif kind == "line":
            handles.append(Line2D([], [], color=color, linewidth=2.2, label=label))
        else:
            handles.append(Line2D([], [], color=color, marker=kind, linestyle="", markersize=8,
                                  markeredgecolor=BACKGROUND, markeredgewidth=1, label=label))
    return ax.legend(handles=handles, loc=loc, bbox_to_anchor=anchor, ncols=ncols or len(handles))


def pp(value, digits=1):
    """14.52 -> '14.5 pp'."""
    return f"{value:.{digits}f} pp"


def thousands(n):
    """46828 -> '46,828'."""
    return f"{int(n):,}"


# ---------------------------------------------------------------- data

_BLOBS = {"register": (7,), "uncorrected": (7,), "corrected": (7,), "members": (4, 7), "dominant_head": (7,),
          "baseline_liis": (7,), "baseline_liis_corrected": (7,), "baseline_own": (7,), "baseline_own_corrected": (7,)}


def load_scored(set_name="test"):
    """The scored stands of one set (test, validation, calibration, benchmark, blocks, young) as a DataFrame.

    Scalar columns as in the store (error_pp is the model, error_own_pp / error_liis_pp the corrected
    XGBoosts) plus lon, lat, square_x, square_y. Share columns hold one numpy array per row: register,
    uncorrected, corrected (the model's final shares), members (4 x 7), dominant_head, baseline_liis(_corrected),
    baseline_own(_corrected). Filter rows first, then stack(df, "corrected") gives an (n, 7) array."""
    with sqlite3.connect(f"file:{STORE}?mode=ro", uri=True) as db:
        df = pd.read_sql_query(
            "select s.*, g.lon, g.lat, g.square_x, g.square_y from scored s "
            "join scored_geometry g using (stand_id) where s.set_name = ? order by s.stand_id",
            db, params=(set_name,))
    for column, shape in _BLOBS.items():
        decoded = np.frombuffer(b"".join(df[column]), dtype="<f8").reshape(len(df), *shape)
        df[column] = list(decoded)
    return df


def stack(df, column):
    """The array column of load_scored() as one array: (n, 7), or (n, 4, 7) for members."""
    return np.stack(df[column].to_numpy())


def one_network(df):
    """One network alone, as the final report scores it: the first member with its own correction."""
    from sat2puu.calibration import apply_correction
    correction = json.loads(CALIBRATION.read_text())["own_corrections"]["first_member"]
    return apply_correction(correction, stack(df, "members")[:, 0, :])


def load_metrics():
    """data/final_ensemble/final_metrics.json as a dict (headline: ["sets"]["test"]["corrected"]["1"])."""
    return json.loads(METRICS.read_text())


def share_error(a, b):
    """Half the summed absolute difference of two share arrays (last axis), in percentage points."""
    return 50.0 * np.abs(np.asarray(a) - np.asarray(b)).sum(axis=-1)


def confidence_level(expected_error_pp):
    """'high' / 'medium' / 'low' per stand from the expected error (below 10, 10 to below 20, 20 pp and up), as in the demo."""
    e = np.asarray(expected_error_pp)
    return np.where(e < CONFIDENCE_LIMITS[0], "high", np.where(e < CONFIDENCE_LIMITS[1], "medium", "low"))


# ---------------------------------------------------------------- density ramp and maps (species and maps charts)

# counts and agreement shares (hexbin density, confusion matrix): one hue, pale to the network's indigo
DENSITY_COLORS = ["#eef0fb", "#c9cef1", "#97a2e4", "#6273cf", "#3a48a8", "#25318a"]
DENSITY_CMAP = LinearSegmentedColormap.from_list("density", DENSITY_COLORS)

COUNTIES = DATA / "counties_3301.geojson"  # EHAK counties in EPSG:3301, fetched once from gsavalik.envir.ee (baasandmed:ehak_maakond)
SQUARE_M = 5000.0      # the 5 km grid of scored_geometry: square_x * 5000 m is the square's west edge
MAP_LAND = "#eef0f1"   # land without test stands
SMALL_SQUARE = 0.5     # side of a square drawn for few stands, as a fraction of 5 km


def county_shapes(tolerance=150.0, min_area=1e6):
    """The 15 counties as shapely geometries in EPSG:3301, {'Harju': geometry}, simplified to tolerance
    metres and without islets under min_area square metres."""
    from shapely.geometry import MultiPolygon, shape
    out = {}
    for feature in json.loads(COUNTIES.read_text())["features"]:
        geometry = shape(feature["geometry"]).simplify(tolerance)
        parts = [p for p in getattr(geometry, "geoms", [geometry]) if p.area >= min_area]
        out[feature["properties"]["nimi"].removesuffix(" maakond")] = MultiPolygon(parts)
    return dict(sorted(out.items()))


def _geometry_path(geometries):
    vertices, codes = [], []
    for geometry in geometries:
        for polygon in getattr(geometry, "geoms", [geometry]):
            for ring in [polygon.exterior, *polygon.interiors]:
                xy = np.asarray(ring.coords)
                vertices.extend(xy)
                codes += [MplPath.MOVETO] + [MplPath.LINETO] * (len(xy) - 2) + [MplPath.CLOSEPOLY]
    return MplPath(np.asarray(vertices), codes)


def square_map(ax, square_x, square_y, colors, small=None, counties=None, size=SQUARE_M):
    """Estonia in 5 km squares: a pale land fill, the squares (clipped to the coast), white county borders.

    square_x, square_y: grid indices; colors: one colour per square; small: True where a square
    rests on few stands, drawn at SMALL_SQUARE of the full side. counties: county_shapes() to reuse.
    size: the square side in metres (10000 for a 10 km grid whose index is the 5 km index // 2)."""
    from matplotlib.collections import PolyCollection
    counties = counties or county_shapes()
    land = _geometry_path(counties.values())
    ax.add_patch(PathPatch(land, facecolor=MAP_LAND, edgecolor="none", zorder=1))
    clip = PathPatch(land, transform=ax.transData, facecolor="none", edgecolor="none")
    ax.add_patch(clip)
    x0 = np.asarray(square_x, dtype=float) * size
    y0 = np.asarray(square_y, dtype=float) * size
    side = np.full(len(x0), size) if small is None else np.where(small, SMALL_SQUARE * size, size)
    inset = (size - side) / 2
    boxes = [[(x + i, y + i), (x + i + d, y + i), (x + i + d, y + i + d), (x + i, y + i + d)]
             for x, y, i, d in zip(x0, y0, inset, side)]
    squares = PolyCollection(boxes, facecolors=colors, edgecolors="none", zorder=2)
    squares.set_clip_path(clip)
    ax.add_collection(squares)
    for geometry in counties.values():
        ax.add_patch(PathPatch(_geometry_path([geometry]), facecolor="none", edgecolor=BACKGROUND, linewidth=0.9, zorder=3))
    ax.add_patch(PathPatch(land, facecolor="none", edgecolor=BASELINE, linewidth=0.5, zorder=4))
    ax.set_xlim(366000, 742000)
    ax.set_ylim(6374000, 6637000)
    ax.set_aspect("equal")
    ax.set_anchor("W")
    ax.set_axis_off()


def map_key(ax, heading, rows, x=1.04, top=0.92, step=0.085):
    """A key beside a square_map: heading, then rows of (label, colour, small) top-down; small draws
    the swatch at SMALL_SQUARE size, a None label leaves a gap. Positions are in the map's axes fraction."""
    from matplotlib.patches import Rectangle
    ax.text(x, top, heading, transform=ax.transAxes, fontsize=TEXT_SIZE, color=INK, fontweight="medium",
            va="center", clip_on=False)
    y = top - step * 1.15
    side = 0.055  # swatch side in axes height
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    ratio = (y1 - y0) / (x1 - x0)  # the map's box has the data aspect, so this keeps swatches square
    for label, color, small in rows:
        if label is None:
            y -= step * 0.4
            continue
        d = side * (SMALL_SQUARE if small else 1)
        ax.add_patch(Rectangle((x + (side - d) / 2 * ratio, y - d / 2), d * ratio, d, facecolor=color, edgecolor="none",
                               transform=ax.transAxes, clip_on=False))
        ax.text(x + side * ratio + 0.025, y, label, transform=ax.transAxes, fontsize=TEXT_SIZE, color=INK_2,
                va="center", clip_on=False)
        y -= step


# ---------------------------------------------------------------- dataset roles (added by the training charts)

ROLES = ["training", "validation", "calibration", "test"]
# the indigo family for the stands the model learns or is tuned on, a dark neutral for the test;
# adjacent pairs pass the CVD and normal-vision checks (dE >= 16); calibration is below 3:1, so its count is always written
ROLE_COLORS = {"training": "#25318a", "validation": "#5f74e4", "calibration": "#9aa9ef", "test": "#33393f"}
ROLE_TEXT = {"training": "#ffffff", "validation": "#ffffff", "calibration": INK, "test": "#ffffff"}
ARROW = r"$\rightarrow$"  # Helvetica Neue has no arrow glyph; mathtext draws one


# ---------------------------------------------------------------- map pictures (added by the species charts)

# every map picture draws Estonia at the same size, its key in a band below, so single maps and pairs line up on a slide
MAP_X = (367000, 741500)        # EPSG:3301 metres: the land's extent with a hair of margin (land 369.5-739.2 km east,
MAP_Y = (6375000, 6618500)      # 6377.1-6616.1 km north); square_map's own limits leave more air above the coast
MAP_W = 4.6                     # inches, one map (the land fills the width)
MAP_H = MAP_W * (MAP_Y[1] - MAP_Y[0]) / (MAP_X[1] - MAP_X[0])
MAP_GAP = 0.35                  # between two maps
MAP_NAME = 0.40                 # band above a map for its panel name (pairs only)
MAP_KEY = 1.05                  # band below the maps for the key
MAP_FEW_COLOR = INK_3           # the half-size square in a key: a size cue, so a neutral colour


def map_figure(names=None, n=1):
    """A picture of n maps of the same size side by side: returns (fig, axes list).
    names: panel names written above the maps (one per map), or None for a single unnamed map."""
    use_style()
    n = len(names) if names else n
    top = MAP_NAME if names else 0.05
    width = n * MAP_W + (n - 1) * MAP_GAP
    height = top + MAP_H + MAP_KEY
    fig = plt.figure(figsize=(width, height))
    axes = []
    for i in range(n):
        x = i * (MAP_W + MAP_GAP)
        axes.append(fig.add_axes([x / width, MAP_KEY / height, MAP_W / width, MAP_H / height]))
        if names:
            fig.text(x / width, (MAP_KEY + MAP_H + 0.06) / height, names[i], fontsize=SUBTITLE_SIZE, color=INK,
                     fontweight="medium", va="bottom")
    return fig, axes


def map_panel(ax, *args, **kw):
    """square_map(ax, ...) cut to the land, for the axes of map_figure()."""
    square_map(ax, *args, **kw)
    ax.set_xlim(*MAP_X)
    ax.set_ylim(*MAP_Y)


def _key_swatch(fig, x, y, side, color, small=False):
    """A square swatch centred on (x + side / 2, y), in inches from the figure's lower left."""
    from matplotlib.patches import Rectangle
    d = side * (SMALL_SQUARE if small else 1)
    fig.add_artist(Rectangle((x + (side - d) / 2, y - d / 2), d, d, facecolor=color, edgecolor="none",
                             transform=fig.dpi_scale_trans))


def _text_width(fig, text, size=TEXT_SIZE):
    probe = fig.text(0, 0, text, fontsize=size)
    width = probe.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    probe.remove()
    return width


def map_scale_key(fig, heading, edges, colors, extras=(), x=0.0, step=0.42):
    """A stepped key for classed map colours in the band below the map(s): heading, a bar of adjacent
    swatches with the class limits under the joins, and extras [(label, colour, small)] in a column at the right."""
    from matplotlib.patches import Rectangle
    top = MAP_KEY - 0.30
    fig.text(x, top, heading, fontsize=TEXT_SIZE, color=INK, fontweight="medium", va="center",
             transform=fig.dpi_scale_trans)
    bar_y, bar_h = top - 0.36, 0.20
    for i, color in enumerate(colors):
        fig.add_artist(Rectangle((x + i * step, bar_y - bar_h / 2), step - 0.02, bar_h, facecolor=color, edgecolor="none",
                                 transform=fig.dpi_scale_trans))
    for i, edge in enumerate(edges, start=1):
        fig.text(x + i * step - 0.01, bar_y - bar_h / 2 - 0.08, f"{edge:g}", fontsize=TEXT_SIZE, color=INK_2,
                 ha="center", va="top", transform=fig.dpi_scale_trans)
    column = x + len(colors) * step + 0.45
    for row, (label, color, small) in enumerate(extras):
        y = top - row * 0.36
        _key_swatch(fig, column, y, 0.20, color, small)
        fig.text(column + 0.30, y, label, fontsize=TEXT_SIZE, color=INK_2, va="center", transform=fig.dpi_scale_trans)


def map_category_key(fig, heading, items, x=0.0, spacing=0.36):
    """A one-row key in the band below the map(s): heading, then items [(label, colour, small)] left to right."""
    top = MAP_KEY - 0.30
    fig.text(x, top, heading, fontsize=TEXT_SIZE, color=INK, fontweight="medium", va="center",
             transform=fig.dpi_scale_trans)
    y = top - 0.36
    for label, color, small in items:
        _key_swatch(fig, x, y, 0.20, color, small)
        fig.text(x + 0.30, y, label, fontsize=TEXT_SIZE, color=INK_2, va="center", transform=fig.dpi_scale_trans)
        x += 0.30 + _text_width(fig, label) + spacing
