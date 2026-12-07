"""Deck version of ../fig_confidence_curves.py: the error of the high, medium and low confidence test stands as three density curves,
each with its share of the stands and its median error."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

import deck_style as d
from deck_style import s

df = s.load_scored("test")
error = df["error_pp"].to_numpy()
level = s.confidence_level(df["expected_error_pp"].to_numpy())

# density as in the original: a 0.1 pp histogram over 0-100, smoothed with a gaussian a quarter of the
# group's interquartile range wide, mirrored at 0 so no density leaks below zero; unit area per group
step = 0.1
edges = np.arange(0, 100 + step / 2, step)
centres = edges[:-1] + step / 2
curves, share, median = {}, {}, {}
for name in s.CONFIDENCE_LEVELS:
    values = error[level == name]
    q25, q75 = np.percentile(values, [25, 75])
    counts, _ = np.histogram(values, bins=edges)
    density = gaussian_filter1d(counts.astype(float), (q75 - q25) / 4 / step, mode="reflect")
    curves[name] = density / (density.sum() * step)
    share[name] = 100 * len(values) / len(error)
    median[name] = np.median(values)
    print(name, len(values), f"{share[name]:.1f} %", "median", round(median[name], 2), "mean", round(values.mean(), 2))

fig, ax = d.figure()
peak = max(c.max() for c in curves.values())
# opaque tints layered low, medium, high, then the outlines over all fills with a panel-coloured ring
# under each, so the crossings stay crisp
for name in reversed(s.CONFIDENCE_LEVELS):
    ax.fill_between(centres, 0, curves[name], color=d.on_panel(d.CONFIDENCE_COLORS[name], 0.24), linewidth=0, zorder=2)
for i, name in enumerate(reversed(s.CONFIDENCE_LEVELS)):
    ax.plot(centres, curves[name], color=d.PANEL, linewidth=6, zorder=3 + i)
    ax.plot(centres, curves[name], color=d.CONFIDENCE_COLORS[name], linewidth=2.8, zorder=3 + i)

# the median of each level: a line in its colour from the axis up to its curve
for name in s.CONFIDENCE_LEVELS:
    top = np.interp(median[name], centres, curves[name])
    ax.plot([median[name], median[name]], [0, top], color=d.CONFIDENCE_COLORS[name], linewidth=1.6, zorder=2.5)

# each curve named where it stands alone, with its share of the test stands and its median under the name:
# high and medium on their right flank, low on its long tail
for name, x, dx in (("high", 3.5, 10), ("medium", 13, 6), ("low", 32, 6)):
    y = np.interp(x, centres, curves[name])
    numbers = f"{share[name]:.0f}% of stands, median {s.pp(median[name])}"   # "75%" without a space, as the deck writes it
    s.direct_label(ax, x, y, s.CONFIDENCE_NAMES[name], dx=dx, dy=29, va="bottom", size=d.TEXT_SIZE + 3, color=d.TEXT)
    s.direct_label(ax, x, y, numbers, dx=dx, dy=8, va="bottom", size=d.TEXT_SIZE, color=d.TEXT_2)

ax.set_xlim(0, 60)
ax.set_ylim(0, peak * 1.04)
ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
ax.set_yticks([])
ax.set_xlabel("Composition error of a stand (pp)")
d.axes_style(ax, grid=None, spines=("bottom",))
d.save(fig, "confidence_curves")
