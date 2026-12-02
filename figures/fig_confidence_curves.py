"""The error of the high, medium and low confidence test stands as three overlapping smooth density curves on one axis."""
import numpy as np
from matplotlib.colors import to_rgb
from scipy.ndimage import gaussian_filter1d

import style as s

df = s.load_scored("test")
error = df["error_pp"].to_numpy()
level = s.confidence_level(df["expected_error_pp"].to_numpy())
assert abs(error.mean() - s.load_metrics()["sets"]["test"]["corrected"]["1"]["share_error_pp"]) < 1e-9

# density: a 0.1 pp histogram over the whole range 0-100, smoothed with a gaussian whose width is a quarter
# of the group's interquartile range (the same relative smoothing for a narrow and a wide group);
# mode "reflect" mirrors the histogram at 0 (and 100), so no density leaks below zero
step = 0.1
edges = np.arange(0, 100 + step / 2, step)
centres = edges[:-1] + step / 2
curves, sigmas = {}, {}
for name in s.CONFIDENCE_LEVELS:
    values = error[level == name]
    q25, q75 = np.percentile(values, [25, 75])
    sigmas[name] = (q75 - q25) / 4
    counts, _ = np.histogram(values, bins=edges)
    density = gaussian_filter1d(counts.astype(float), sigmas[name] / step, mode="reflect")
    curves[name] = density / (density.sum() * step)  # unit area per group
    print(name, len(values), f"{len(values) / len(error):.1%}", "mean", round(values.mean(), 2),
          "median", round(np.median(values), 2), "sigma", round(sigmas[name], 2),
          "area to 60 pp", round(curves[name][centres < 60].sum() * step, 3))

fig, ax = s.figure("wide")
peak = max(c.max() for c in curves.values())
# pale opaque fills, layered low, medium, high (translucent ones mixed to an olive grey where all three
# overlap); then the outlines over all fills, the narrow high curve on top
for name in reversed(s.CONFIDENCE_LEVELS):
    tint = [1 - 0.15 + 0.15 * c for c in to_rgb(s.CONFIDENCE_COLORS[name])]  # the level colour at 15 % on white
    ax.fill_between(centres, 0, curves[name], color=tint, linewidth=0, zorder=2)
for i, name in enumerate(reversed(s.CONFIDENCE_LEVELS)):
    # a white ring under each outline keeps the crossings crisp
    ax.plot(centres, curves[name], color=s.BACKGROUND, linewidth=5.5, zorder=3 + i)
    ax.plot(centres, curves[name], color=s.CONFIDENCE_COLORS[name], linewidth=2.4, zorder=3 + i)

# each curve named where it stands alone: high and medium on their right flank, low on its long tail
for name, x, dx, ha in (("high", 3.5, 10, "left"), ("medium", 13, 6, "left"), ("low", 36, 0, "center")):
    y = np.interp(x, centres, curves[name])
    s.direct_label(ax, x, y, s.CONFIDENCE_NAMES[name], dx=dx, dy=8,
                   ha=ha, va="bottom", size=s.TEXT_SIZE + 2, weight="medium")

ax.set_xlim(0, 60)
ax.set_ylim(0, peak * 1.04)
ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
ax.set_yticks([])
ax.set_xlabel("Share error of a stand (pp)")
s.axes_style(ax, grid=None, spines=("bottom",))

means = {name: error[level == name].mean() for name in s.CONFIDENCE_LEVELS}
s.title(fig, "High confidence means small errors, low confidence large ones",
        f"Share error of the {s.thousands(len(error))} test stands by the model's confidence: "
        f"high (expected error below 10 pp), medium (10-20 pp), low (above 20 pp)")
s.note(fig, "Share error against the forest register. Each curve has unit area, so the shapes compare, not the "
            f"group sizes ({', '.join(f'{n} {s.thousands((level == n).sum())}' for n in s.CONFIDENCE_LEVELS)} stands). "
            f"Mean error: {', '.join(f'{n} {s.pp(means[n])}' for n in s.CONFIDENCE_LEVELS)}. "
            "Smoothed with a gaussian a quarter of each group's interquartile range wide "
            f"({', '.join(f'{sigmas[n]:.1f}' for n in s.CONFIDENCE_LEVELS)} pp), mirrored at 0 pp so no density falls below zero. "
            f"Error beyond 60 pp not shown ({100 * np.mean(error > 60):.1f} % of stands).")
s.save(fig, "confidence_curves")
