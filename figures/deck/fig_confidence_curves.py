"""Deck version of ../fig_confidence_curves.py: the error of the high, medium and low confidence test stands as three density curves."""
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
curves = {}
for name in s.CONFIDENCE_LEVELS:
    values = error[level == name]
    q25, q75 = np.percentile(values, [25, 75])
    counts, _ = np.histogram(values, bins=edges)
    density = gaussian_filter1d(counts.astype(float), (q75 - q25) / 4 / step, mode="reflect")
    curves[name] = density / (density.sum() * step)
    print(name, len(values), "mean", round(values.mean(), 2))

fig, ax = d.figure()
peak = max(c.max() for c in curves.values())
# opaque tints layered low, medium, high, then the outlines over all fills with a panel-coloured ring
# under each, so the crossings stay crisp
for name in reversed(s.CONFIDENCE_LEVELS):
    ax.fill_between(centres, 0, curves[name], color=d.on_panel(d.CONFIDENCE_COLORS[name], 0.24), linewidth=0, zorder=2)
for i, name in enumerate(reversed(s.CONFIDENCE_LEVELS)):
    ax.plot(centres, curves[name], color=d.PANEL, linewidth=6, zorder=3 + i)
    ax.plot(centres, curves[name], color=d.CONFIDENCE_COLORS[name], linewidth=2.8, zorder=3 + i)

# each curve named where it stands alone: high and medium on their right flank, low on its long tail
for name, x, dx, ha in (("high", 3.5, 10, "left"), ("medium", 13, 6, "left"), ("low", 36, 0, "center")):
    y = np.interp(x, centres, curves[name])
    s.direct_label(ax, x, y, s.CONFIDENCE_NAMES[name], dx=dx, dy=8, ha=ha, va="bottom", size=d.TEXT_SIZE + 3, color=d.TEXT)

ax.set_xlim(0, 60)
ax.set_ylim(0, peak * 1.04)
ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
ax.set_yticks([])
ax.set_xlabel("Composition error of a stand (pp)")
d.axes_style(ax, grid=None, spines=("bottom",))
d.save(fig, "confidence_curves")
