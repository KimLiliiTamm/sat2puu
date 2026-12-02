"""The error of the high, medium and low confidence test stands: one smoothed histogram per level, stacked as rows on one error axis, means marked."""
import numpy as np
from matplotlib.transforms import ScaledTranslation
from scipy.stats import gaussian_kde

import style as s

df = s.load_scored("test")
error = df["error_pp"].to_numpy()
level = s.confidence_level(df["expected_error_pp"].to_numpy())

grid = np.linspace(0, 60, 601)
height = 0.86  # peak height in rows
fig, ax = s.figure("wide")

rows = len(s.CONFIDENCE_LEVELS)
for i, name in enumerate(s.CONFIDENCE_LEVELS):
    base = rows - 1 - i  # high confidence on top
    values = error[level == name]
    kde = gaussian_kde(values, bw_method=0.18)
    density = kde(grid) + kde(-grid)  # reflected at 0: the error cannot be negative
    top = base + density * height / density.max()  # every row the same peak height
    color = s.CONFIDENCE_COLORS[name]
    ax.fill_between(grid, base, top, color=color, alpha=0.22, linewidth=0, zorder=2)
    ax.plot(grid, top, color=color, linewidth=2.2, zorder=3)
    ax.plot([0, 60], [base, base], color=s.BASELINE, linewidth=0.9, zorder=3)

    # the mean: a thin line and the level's marker on the curve, so the level is never told by colour alone
    mean = values.mean()
    at = base + np.interp(mean, grid, density) * height / density.max()
    ax.plot([mean, mean], [base, at], color=color, linewidth=1.6, zorder=3, solid_capstyle="butt")
    ax.plot([mean], [at], marker=s.CONFIDENCE_MARKERS[name], markersize=11, color=color,
            markeredgecolor=s.BACKGROUND, markeredgewidth=2, linestyle="", zorder=5)

    # the mean written beside its marker
    ax.annotate(f"mean {s.pp(mean)}", (mean, at), xytext=(12, 4), textcoords="offset points", ha="left",
                va="bottom", fontsize=s.TEXT_SIZE, color=s.INK)

    # the row name with its marker on the left
    mid = base + 0.30
    ax.annotate(s.CONFIDENCE_NAMES[name], (0, mid), xytext=(-34, 0),
                textcoords="offset points", ha="right", va="center", fontsize=s.TEXT_SIZE + 2, color=s.INK,
                fontweight="medium")
    ax.plot([0], [mid], marker=s.CONFIDENCE_MARKERS[name], markersize=10, color=color, linestyle="",
            transform=ax.transData + ScaledTranslation(-18 / 72, 0, fig.dpi_scale_trans), clip_on=False)
    below_10, above_20 = np.mean(values < 10), np.mean(values >= 20)
    share = len(values) / len(error)
    print(name, len(values), f"{share:.1%}", "mean", round(mean, 2), "median", round(np.median(values), 2),
          "under 10", round(100 * below_10, 1), "20+", round(100 * above_20, 1))

ax.set_xlim(0, 60)
ax.set_ylim(-0.04, rows - 1 + height + 0.12)
ax.set_yticks([])
ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
ax.set_xlabel("Share error of a stand (pp)")
s.axes_style(ax, grid=None, spines=())

s.title(fig, "The confidence label separates small errors from large ones",
        f"Share error of the {s.thousands(len(error))} test stands by the model's confidence: high below 10 pp "
        f"expected error, medium 10-20, low above 20")
counts = {n: (level == n).sum() for n in s.CONFIDENCE_LEVELS}
s.note(fig, "Share error against the forest register. Smoothed histograms, each row scaled to the same peak height, "
            f"so the shapes compare, not the row sizes ({', '.join(f'{n} {s.thousands(counts[n])}' for n in s.CONFIDENCE_LEVELS)} stands). "
            f"Under 10 pp / 20 pp and more: {', '.join(f'{n} {100 * np.mean(error[level == n] < 10):.0f} % / {100 * np.mean(error[level == n] >= 20):.0f} %' for n in s.CONFIDENCE_LEVELS)}. "
            f"Error beyond 60 pp not shown ({100 * np.mean(error > 60):.1f} % of stands).")
s.save(fig, "error_by_confidence")
