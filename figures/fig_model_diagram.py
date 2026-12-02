"""A schematic of one network of the final ensemble, sizes taken from sat2puu/model.py."""
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

import style as s
from sat2puu.model import OpticalCompositionModel

# the final recipe: width 384, one extra layer per stage, compact inputs, cell coverage
model = OpticalCompositionModel("optical_mean", np.full(7, 1 / 7), hidden=384, cell_inside="coverage", compact=True,
                                extra_layers=(1, 1, 1))
total = model.parameter_counts()["all"]
assert total == 1049488, total


def stage(name):
    return sum(p.numel() for n, p in model.named_parameters() if n.startswith(name))


def widths(sequential):
    """the in -> out sizes of the linear layers of one stage"""
    layers = [m for m in sequential if hasattr(m, "in_features")]
    return [layers[0].in_features] + [m.out_features for m in layers]


observation, cell, stand = widths(model.observation), widths(model.cell), widths(model.stand)
assert observation == [19, 384, 384, 384] and cell == [385, 384, 384] and stand == [771, 384, 384], (observation, cell, stand)
heads = stage("composition_head") + stage("dominant_head") + stage("purity_head")
params = {"observation": stage("observation"), "cell": stage("cell"), "stand": stage("stand")}
print(params, "heads", heads, "total", total)

fig, ax = s.figure("wide")
fig.set_size_inches(9.6, 3.0)  # a strip of boxes: no need for a full 16:9 page
A = s.ARROW
hero = s.MODEL_COLORS["network"]
LEARNED = s.DENSITY_COLORS[0]  # the palest step of the network's indigo
Y, H = 4, 24  # bottom and height of the stage boxes; one data unit is the same length on both axes


def box(x, w, title, lines, kind, foot=None):
    face, edge = {"learned": (LEARNED, hero), "pool": (s.BACKGROUND, s.BASELINE), "input": ("#eef0f2", "#eef0f2")}[kind]
    ax.add_patch(FancyBboxPatch((x, Y), w, H, boxstyle="round,pad=0,rounding_size=1.2", facecolor=face, edgecolor=edge,
                                linewidth=1.3))
    ax.text(x + w / 2, Y + H - 2.4, title, ha="center", va="top", fontsize=s.TEXT_SIZE, color=s.INK, fontweight="medium")
    ax.text(x + w / 2, Y + H - 7.2, lines, ha="center", va="top", fontsize=s.NOTE_SIZE + 1, color=s.INK_2, linespacing=1.4)
    if foot:
        ax.text(x + w / 2, Y + 2.0, foot, ha="center", va="bottom", fontsize=s.NOTE_SIZE + 1, color=s.INK)


def arrow(x0, x1, y0=Y + H / 2, y1=Y + H / 2):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10, color=s.INK_3, linewidth=1.2,
                                 shrinkA=1, shrinkB=1))


def shape(x, w, text):
    """the size of what leaves a stage, under its box"""
    ax.text(x + w / 2, Y - 1.4, text, ha="center", va="top", fontsize=s.NOTE_SIZE + 0.5, color=s.INK_3)


def layers(sizes):
    return "\n".join(f"{a} {A} {b}" for a, b in zip(sizes[:-1], sizes[1:]))


# stages, left to right: (x, width)
gap = 2.6
stages, x = [], 0.0
for w in (10.4, 11.0, 10.4, 11.0, 10.4, 11.0):
    stages.append((x, w))
    x += w + gap
(x0, w0), (x1, w1), (x2, w2), (x3, w3), (x4, w4), (x5, w5) = stages
box(x0, w0, "Input", "19 values\nper cell\nand date", "input")
box(x1, w1, "Per date", layers(observation), "learned", foot=f"{params['observation'] / 1000:.0f} k")
box(x2, w2, "Mean", "over the\ndates of\na cell", "pool")
box(x3, w3, "Per cell", layers(cell), "learned", foot=f"{params['cell'] / 1000:.0f} k")
box(x4, w4, "Pool", "mean and\nspread\nover cells", "pool")
box(x5, w5, "Per stand", layers(stand), "learned", foot=f"{params['stand'] / 1000:.0f} k")
for (xa, wa), (xb, _) in zip(stages[:-1], stages[1:]):
    arrow(xa + wa, xb)
shape(x0, w0, "128 × 48 × 19")
shape(x1, w1, "128 × 48 × 384")
shape(x2, w2, "128 × 384")
shape(x3, w3, "128 × 384")
shape(x4, w4, f"{2 * cell[-1]}")  # mean and spread, before the three stand numbers join
shape(x5, w5, "384")
# what joins on the way: the cell's coverage, and three stand numbers (cell count, observation fraction, mean coverage)
ax.text(x3 - gap / 2, Y + H / 2 + 0.8, "+1", ha="center", va="bottom", fontsize=s.NOTE_SIZE, color=s.INK_2)
ax.text(x5 - gap / 2, Y + H / 2 + 0.8, "+3", ha="center", va="bottom", fontsize=s.NOTE_SIZE, color=s.INK_2)
assert cell[0] == observation[-1] + 1 and stand[0] == 2 * cell[-1] + 3  # what the +1 and +3 add

# three outputs, stacked
hx = x5 + w5 + 4.0
hw, hh = 100 - hx, 6.6
outputs = [("Seven shares", Y + H - hh), ("Main species", Y + H / 2 - hh / 2), ("Pure or mixed", Y)]
for name, y in outputs:
    ax.add_patch(FancyBboxPatch((hx, y), hw, hh, boxstyle="round,pad=0,rounding_size=1.2", facecolor=s.BACKGROUND,
                                edgecolor=s.BASELINE, linewidth=1.3))
    ax.text(hx + 1.4, y + hh / 2 + (1.1 if name == "Seven shares" else 0), name, ha="left", va="center", fontsize=s.TEXT_SIZE,
            color=s.INK, fontweight="medium")
    arrow(x5 + w5, hx, Y + H / 2, y + hh / 2)
# the seven shares as a little species strip, in the species colours (an illustrative mixed stand)
strip = [0.42, 0.25, 0.18, 0.06, 0.04, 0.03, 0.02]
x = hx + 1.4
for code, share in zip(s.SPECIES, strip):
    ax.add_patch(Rectangle((x, Y + H - hh + 1.0), (hw - 2.8) * share, 1.5, facecolor=s.SPECIES_COLORS[code],
                           edgecolor=s.BACKGROUND, linewidth=0.6))
    x += (hw - 2.8) * share

ax.set_xlim(0, 100)
ax.set_ylim(-1.2, Y + H + 0.6)
ax.set_aspect("equal")
ax.axis("off")
# the drawing lives in the data coordinates of one axes; keep its texts out of the layout
for text in ax.texts:
    text.set_in_layout(False)

s.title(fig, f"One network: {total:,} parameters from pixels to species shares",
        "One stand at a time: up to 128 cells of 20 m, each seen on up to 48 dates of 2025. Indigo boxes are learned layers "
        f"(sizes in, out; k = thousand parameters); white ones average, with one learned weight for coverage in the pool; "
        f"the three output heads have {heads / 1000:.1f} k. Under each box: the size of what it passes on; "
        "+1 the cell's coverage, +3 three stand numbers.")
s.note(fig, "Input: 10 bands, 4 spreads of the 10 m pixels and 5 date features. Fully connected layers with GELU (sat2puu/model.py, width 384, one extra layer per stage). Four such networks (four seeds) "
            "are averaged, and a per-species threshold and power fitted on the calibration stands give the final shares. "
            "Loss: shares (cross-entropy + Brier + 0.25 Huber) + 0.25 main species + 0.1 pure or mixed.")
s.save(fig, "model_diagram")
