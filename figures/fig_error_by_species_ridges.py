"""Ridgeline: the error density of test stands with 1, 2, 3, 4 and 5 or more species in the register, medians marked."""
import numpy as np
from scipy.stats import gaussian_kde

import style as s

df = s.load_scored("test")
error = df["error_pp"].to_numpy()
# species with a register share of at least 5 % ("other" counts as one), as in fig_error_by_species_count.py
species_count = (s.stack(df, "register") >= 0.05).sum(axis=1)

groups = [("1 species", species_count == 1), ("2 species", species_count == 2), ("3 species", species_count == 3),
          ("4 species", species_count == 4), ("5 or more species", species_count >= 5)]
colors = s.ERROR_COLORS[1:]  # ordered rows, light (pure) to dark (most mixed)

grid = np.linspace(0, 60, 601)
overlap = 0.92  # peak height in rows
fig, ax = s.figure("wide")

rows = len(groups)
densities = []
for label, mask in groups:
    values = error[mask]
    kde = gaussian_kde(values, bw_method=0.18)
    density = kde(grid) + kde(-grid)  # reflect at 0: the error cannot be negative
    densities.append(density)

for i, ((label, mask), density, color) in enumerate(zip(groups, densities, colors)):
    base = rows - 1 - i  # the pure stands on top
    values = error[mask]
    median = np.median(values)
    scale = overlap / density.max()  # every ridge the same peak height
    top = base + density * scale
    z = 10 + i  # lower rows drawn over the ones above
    ax.fill_between(grid, base, top, color=color, linewidth=0, zorder=z)
    ax.plot(grid, top, color=s.BACKGROUND, linewidth=1.6, zorder=z + 0.1)
    ax.plot([grid[0], grid[-1]], [base, base], color=s.BASELINE, linewidth=0.9, zorder=z + 0.2)
    # median: a white tick through the ridge and the value beside it
    height = np.interp(median, grid, density) * scale
    ax.plot([median, median], [base, base + height], color=s.BACKGROUND, linewidth=2.2, zorder=z + 0.3,
            solid_capstyle="butt")
    ax.annotate(f"median {s.pp(median)}", (grid[-1], base), xytext=(0, 6), textcoords="offset points",
                ha="right", va="bottom", fontsize=s.VALUE_SIZE, color=s.INK, fontweight="medium", zorder=50)
    ax.annotate(label, (0, base + 0.30), xytext=(-14, 0), textcoords="offset points", ha="right", va="center",
                fontsize=s.TEXT_SIZE + 1, color=s.INK)
    print(label, mask.sum(), round(median, 2), round(values.mean(), 2))

ax.set_xlim(0, 60)
ax.set_ylim(-0.05, rows - 1 + overlap + 0.05)
ax.set_yticks([])
ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
ax.set_xlabel("Share error of a stand (pp)")
s.axes_style(ax, grid=None, spines=())

s.title(fig, "With each extra species the whole error distribution moves right",
        f"Share error per stand by the number of register species, {s.thousands(len(df))} test stands. White tick: median")
s.note(fig, "Densities scaled to the same peak height, so the shapes compare, not the row sizes "
            f"({', '.join(f'{label} {s.thousands(mask.sum())}' for label, mask in groups)} stands). "
            f"A species counts from a 5 % share; \"other\" counts as one. Error beyond 60 pp not shown ({100 * np.mean(error > 60):.1f} % of stands).")
s.save(fig, "error_by_species_ridges")
