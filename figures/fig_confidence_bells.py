"""Predicted minus register share, per species present in a stand, for the high, medium and low confidence test stands: three bells around zero."""
import numpy as np
from matplotlib.colors import to_rgb
from scipy.ndimage import gaussian_filter1d

import style as s

df = s.load_scored("test")
register = s.stack(df, "register")
predicted = s.stack(df, "corrected")
level = s.confidence_level(df["expected_error_pp"].to_numpy())
assert abs(s.share_error(predicted, register).mean() - s.load_metrics()["sets"]["test"]["corrected"]["1"]["share_error_pp"]) < 1e-9

# every species of a stand with at least 5 % in the register or in the prediction, signed difference in pp
present = (register >= 0.05) | (predicted >= 0.05)
difference = 100 * (predicted - register)

# density: a 0.1 pp histogram over -100..100, smoothed with a gaussian a quarter of the group's
# interquartile range wide (the same relative smoothing for a narrow and a wide bell), unit area per group
step = 0.1
edges = np.arange(-100, 100 + step / 2, step)
centres = edges[:-1] + step / 2
curves, sigmas, counts, medians, within = {}, {}, {}, {}, {}
for name in s.CONFIDENCE_LEVELS:
    values = difference[(level == name)[:, None] & present]
    q25, q75 = np.percentile(values, [25, 75])
    sigmas[name] = (q75 - q25) / 4
    counts[name] = len(values)
    medians[name], within[name] = np.median(values), 100 * np.mean(np.abs(values) <= 10)
    hist, _ = np.histogram(values, bins=edges)
    density = gaussian_filter1d(hist.astype(float), sigmas[name] / step, mode="constant")
    curves[name] = density / (density.sum() * step)
    print(name, len(values), "median", round(np.median(values), 2), "IQR", round(q25, 1), round(q75, 1),
          "within 10 pp", f"{np.mean(np.abs(values) <= 10):.1%}", "sigma", round(sigmas[name], 2))

fig, ax = s.figure("wide")
peak = max(c.max() for c in curves.values())
# pale opaque fills, layered low, medium, high (translucent ones mixed to an olive grey where all three
# overlap); then the outlines over all fills, the narrow high bell on top
for name in reversed(s.CONFIDENCE_LEVELS):
    tint = [1 - 0.15 + 0.15 * c for c in to_rgb(s.CONFIDENCE_COLORS[name])]  # the level colour at 15 % on white
    ax.fill_between(centres, 0, curves[name], color=tint, linewidth=0, zorder=2)
for i, name in enumerate(reversed(s.CONFIDENCE_LEVELS)):
    ax.plot(centres, curves[name], color=s.BACKGROUND, linewidth=5.5, zorder=3 + i)
    ax.plot(centres, curves[name], color=s.CONFIDENCE_COLORS[name], linewidth=2.4, zorder=3 + i)

# each bell named on its right flank, where it stands alone
for name, x in (("high", 3.5), ("medium", 9), ("low", 19)):
    y = np.interp(x, centres, curves[name])
    s.direct_label(ax, x, y, s.CONFIDENCE_NAMES[name], dx=8, dy=6, ha="left", va="bottom",
                   size=s.TEXT_SIZE + 2, weight="medium")

ax.set_xlim(-40, 40)
ax.set_ylim(0, peak * 1.08)
ticks = [-40, -30, -20, -10, 0, 10, 20, 30, 40]
ax.set_xticks(ticks, [f"+{t}" if t > 0 else f"\u2212{-t}" if t < 0 else "0" for t in ticks])
ax.set_yticks([])
ax.set_xlabel("Predicted minus register share of a species (pp)")
s.axes_style(ax, grid=None, spines=("bottom",))

s.title(fig, "At high confidence the predicted shares stay close to the register",
        "Predicted minus register share of each species in a test stand, by the model's confidence: "
        "high (expected error below 10 pp), medium (10-20 pp), low (above 20 pp)")
s.note(fig, "Every species with at least 5 % in the register or in the prediction counts once "
            f"({', '.join(f'{n} {s.thousands(counts[n])}' for n in s.CONFIDENCE_LEVELS)} species shares "
            f"from {' / '.join(s.thousands((level == n).sum()) for n in s.CONFIDENCE_LEVELS)} stands). Each curve has unit area, so the shapes compare, not the group sizes. "
            f"Medians {', '.join(f'{medians[n] + 0.0:+.1f}'.replace('-', '\u2212').replace('\u22120.0', '0.0') for n in s.CONFIDENCE_LEVELS)} pp; "
            f"within ±10 pp: {', '.join(f'{within[n]:.0f} %' for n in s.CONFIDENCE_LEVELS)} (high, medium, low). "
            "Smoothed with a gaussian a quarter of each group's interquartile range wide "
            f"({', '.join(f'{sigmas[n]:.1f}' for n in s.CONFIDENCE_LEVELS)} pp). Differences beyond ±40 pp not shown.")
s.save(fig, "confidence_bells")
