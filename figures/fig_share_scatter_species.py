"""Register share against predicted share for each species on the test stands, with R2 per panel.

Each register-share column (5 pp wide) shows where the predictions of its stands fall, as a percent of the
column: a plain count is useless here because most stands lack most species, so one corner cell holds
tens of thousands of stands and drowns the rest."""
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Rectangle

import style as s

BINS = 20        # 5 pp cells
LEAST = 20       # columns with fewer stands are left blank
CLASSES = [1, 5, 15, 30, 50]  # percent of the column; below 1 % is left blank
LABELS = ["1 to 5 %", "5 to 15 %", "15 to 30 %", "30 to 50 %", "50 % and more"]

df = s.load_scored("test")
register = 100 * s.stack(df, "register")
predicted = 100 * s.stack(df, "corrected")

# r2 the way final_eval.py computes it, checked against the report
reported = s.load_metrics()["sets"]["test"]["corrected"]["1"]["per_species"]
r2 = {}
for k, species in enumerate(s.SPECIES):
    residual = ((predicted[:, k] - register[:, k]) ** 2).sum()
    spread = ((register[:, k] - register[:, k].mean()) ** 2).sum()
    r2[species] = 1 - residual / spread
    assert abs(r2[species] - reported[species]["r2"]) < 1e-9, species
print({k: round(v, 3) for k, v in r2.items()})

edges = np.linspace(0, 100, BINS + 1)
colors = s.DENSITY_COLORS[1:]  # five steps, the palest left for the background
cmap = ListedColormap(colors)
norm = BoundaryNorm(CLASSES + [101], cmap.N)

fig, axes = s.figure("wide", 2, 4)
s.title(fig, "Predicted shares follow the register; \"other\" scatters most",
        f"Where the predictions fall for each register share, {s.thousands(len(df))} test stands")
s.note(fig, f"Each 5 pp column of register share sums to 100 % (blank if under {LEAST} stands). The line marks agreement.")

# square panels placed by hand in inches: the constrained layout shrinks equal-aspect grids too much
fig.set_layout_engine("none")
width, height = fig.get_size_inches()
side, gap = 1.78, 0.40                           # panel side and the gap between columns (room for "100" and "0")
name, row_gap = 0.36, 0.16                       # panel name band above each panel, extra air between the rows
left = 0.80                                      # room for the y axis title and tick labels
top = height - 0.10
for row in range(2):
    for col in range(4):
        y = top - name - side - row * (side + name + row_gap)
        axes[row, col].set_position([(left + col * (side + gap)) / width, y / height, side / width, side / height])

for k, species in enumerate(s.SPECIES):
    ax = axes.flat[k]
    counts = np.histogram2d(register[:, k], predicted[:, k], bins=[edges, edges])[0]  # [register bin, predicted bin]
    column = counts.sum(axis=1, keepdims=True)
    percent = np.where(column >= LEAST, 100 * counts / np.maximum(column, 1), np.nan)
    percent[percent < CLASSES[0]] = np.nan
    print(species, "columns left blank:", int((column < LEAST).sum()))
    ax.pcolormesh(edges, edges, percent.T, cmap=cmap, norm=norm)
    ax.plot([0, 100], [0, 100], color=s.INK, linewidth=0.8, zorder=3)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.set_yticks([0, 50, 100])
    if k % 4:
        ax.set_yticklabels([])
    if k < 4:
        ax.set_xticklabels([])
    s.axes_style(ax, grid=None, spines=("bottom", "left"))
    # species swatch and name above the panel, r2 in the empty upper left
    ax.add_patch(Rectangle((0, 1.06), 0.07, 0.07, transform=ax.transAxes, facecolor=s.SPECIES_COLORS[species], clip_on=False))
    ax.text(0.11, 1.095, s.SPECIES_NAMES[species], transform=ax.transAxes, fontsize=s.TEXT_SIZE, color=s.INK,
            fontweight="medium", va="center")
    ax.text(0.04, 0.95, f"R² {r2[species]:.2f}", transform=ax.transAxes, fontsize=s.TEXT_SIZE, color=s.INK_2,
            ha="left", va="top", zorder=4, bbox={"facecolor": s.BACKGROUND, "edgecolor": "none", "pad": 1.0, "alpha": 0.85})

# axis titles once, on the outer panels
middle = (axes[1, 0].get_position().y0 + axes[0, 0].get_position().y1) / 2
fig.text(0.10 / width, middle, "Predicted share (%)", rotation=90, ha="left", va="center", fontsize=s.TEXT_SIZE, color=s.INK_2)
row = axes[1, 0].get_position()
fig.text((axes[1, 0].get_position().x0 + axes[1, 2].get_position().x1) / 2, row.y0 - 0.55 / height, "Register share (%)",
         ha="center", va="center", fontsize=s.TEXT_SIZE, color=s.INK_2)

# the eighth cell holds the key
key = axes.flat[7]
key.set_axis_off()
key.text(0.0, 1.095, "Share of the column", transform=key.transAxes, fontsize=s.TEXT_SIZE, color=s.INK,
         fontweight="medium", va="center")
for i, (color, text) in enumerate(zip(colors[::-1], LABELS[::-1])):
    y = 0.88 - i * 0.19
    key.add_patch(Rectangle((0.0, y - 0.06), 0.12, 0.12, transform=key.transAxes, facecolor=color, clip_on=False))
    key.text(0.17, y, text, transform=key.transAxes, fontsize=s.TEXT_SIZE, color=s.INK_2, va="center")

s.save(fig, "share_scatter_species")
