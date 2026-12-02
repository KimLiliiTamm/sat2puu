"""Signed share differences (predicted minus register, pp) of the network and both XGBoost models as smooth density curves."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

import style as s

df = s.load_scored("test")
register = s.stack(df, "register")
predictions = {"network": s.stack(df, "corrected"), "xgb_own": s.stack(df, "baseline_own_corrected"),
               "xgb_thesis": s.stack(df, "baseline_liis_corrected")}

# a gaussian kernel density: counts in 0.1 pp bins, smoothed with a 2.5 pp kernel. register shares are whole
# percents, two thirds of them multiples of 5, so a kernel of half that step gives clean curves without the steps
STEP, BANDWIDTH = 0.1, 2.5
edges = np.arange(-100 - STEP / 2, 100 + STEP, STEP)
centres = (edges[:-1] + edges[1:]) / 2

curves, stats = {}, {}
for key, shares in predictions.items():
    # every species of a stand with at least 5 % in the register or in this model's prediction
    keep = (register >= 0.05) | (shares >= 0.05)
    difference = 100 * (shares - register)[keep]
    counts, _ = np.histogram(difference, edges)
    curves[key] = 100 * gaussian_filter1d(counts / len(difference) / STEP, BANDWIDTH / STEP)  # % of pairs per pp
    stats[key] = (len(difference), np.abs(difference).mean(), difference.std(), (np.abs(difference) <= 10).mean())
    # the smoothed curve keeps the total (a small loss only past +-100 pp)
    assert abs(curves[key].sum() * STEP - 100) < 0.5, key
    print(key, stats[key][0], [round(v, 3) for v in stats[key][1:]], round(curves[key].max(), 2))

fig, ax = s.figure("wide")
fig.set_size_inches(9.6, 4.8)
order = ["xgb_thesis", "xgb_own", "network"]  # widest first, the network on top


def tint(color, amount):
    """the colour mixed with white, as an opaque fill (translucent fills turn muddy where three overlap)"""
    rgb = np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return tuple(1 - amount * (1 - rgb))


tints = {"xgb_thesis": 0.22, "xgb_own": 0.16, "network": 0.17}
for key in order:
    ax.fill_between(centres, curves[key], color=tint(s.MODEL_COLORS[key], tints[key]), linewidth=0, zorder=2)
for key in order:
    ax.plot(centres, curves[key], color=s.MODEL_COLORS[key], linewidth=2.6 if key == "network" else 2.0, zorder=3)
ax.axvline(0, color=s.BACKGROUND, linewidth=1.2, alpha=0.9, zorder=2.5)  # a quiet zero: a white hairline through the fills


def at(key, x):
    """height of a curve at x"""
    return np.interp(x, centres, curves[key])


# labels: the network above its peak, the XGBoosts on the right flank with a short leader to their curve
peak = centres[curves["network"].argmax()]
s.direct_label(ax, peak, curves["network"].max(), s.MODEL_SHORT["network"], dx=0, dy=8, ha="center", va="bottom",
               weight="medium")
for key, x, text_xy in (("xgb_own", 13.0, (17.0, 2.45)), ("xgb_thesis", 22.0, (26.0, 1.45))):
    y = at(key, x)
    ax.annotate(s.MODEL_SHORT[key], (x, y), xytext=text_xy, textcoords="data", ha="left", va="center",
                fontsize=s.TEXT_SIZE, color=s.INK,
                arrowprops=dict(arrowstyle="-", color=s.INK_3, linewidth=0.9, shrinkA=4, shrinkB=0))
    ax.scatter([x], [y], s=30, color=s.MODEL_COLORS[key], edgecolor=s.BACKGROUND, linewidth=1, zorder=4)

ax.set_xlim(-45, 45)
ax.set_ylim(0, curves["network"].max() * 1.16)
ax.set_xticks([-40, -30, -20, -10, 0, 10, 20, 30, 40], [f"+{t}" if t > 0 else f"\u2212{-t}" if t < 0 else "0" for t in [-40, -30, -20, -10, 0, 10, 20, 30, 40]])
ax.set_yticks([])
ax.set_xlabel("Predicted minus register share of a species (pp)")
s.axes_style(ax, grid=None, spines=("bottom",))

net, own, thesis = stats["network"], stats["xgb_own"], stats["xgb_thesis"]
s.title(fig, "The network's share errors cluster tightest around zero",
        f"Predicted minus register share for each species with at least 5 % in the register or the prediction, "
        f"on {s.thousands(len(df))} test stands; smoothed density per model.")
s.note(fig, f"Mean absolute difference: network {net[1]:.1f} pp, XGBoost (our features) {own[1]:.1f}, thesis recipe "
            f"{thesis[1]:.1f}; within 10 pp of the register: {100 * net[3]:.0f} %, {100 * own[3]:.0f} %, {100 * thesis[3]:.0f} %. "
            f"Species-stand pairs: {s.thousands(net[0])}, {s.thousands(own[0])}, {s.thousands(thesis[0])} (the 5 % rule uses each "
            f"model's own prediction). The shoulders either side of zero are species that only one side has at 5 % or more: "
            "a register species the model leaves out (left) or a species the model adds (right); pairs where both have it "
            f"form one peak at zero. Gaussian kernel of {BANDWIDTH} pp; curve area 100 %; differences beyond ±45 pp are off the axis.")
s.save(fig, "difference_bells_models")
