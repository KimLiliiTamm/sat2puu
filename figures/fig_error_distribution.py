"""Per-stand share error on the test stands: a right-skewed histogram, bands of 0-10 / 10-20 / 20+ pp, median and mean marked."""
import matplotlib.pyplot as plt
import numpy as np

import style as s

df = s.load_scored("test")
error = df["error_pp"].to_numpy()
metrics = s.load_metrics()["sets"]["test"]["corrected"]["1"]
assert abs(error.mean() - metrics["share_error_pp"]) < 1e-9

mean, median = error.mean(), np.median(error)
print(f"mean {mean:.2f}, median {median:.2f}, above 60 pp {np.mean(error >= 60):.3%}, max {error.max():.1f}")

# 1 pp bins; the last bin collects everything from 60 pp up
top = 60
counts, edges = np.histogram(np.minimum(error, top - 1e-9), bins=np.arange(0, top + 1, 1))
centres = edges[:-1] + 0.5

# bands, light (small error) to dark (large), the demo's error ramp
bands = [(0, 10), (10, 20), (20, top)]
band_colors = [s.ERROR_COLORS[1], s.ERROR_COLORS[3], s.ERROR_COLORS[5]]
colors = [band_colors[next(i for i, (lo, hi) in enumerate(bands) if lo <= c < hi)] for c in centres]
shares = [np.mean((error >= lo) & (error < hi)) if hi < top else np.mean(error >= lo) for lo, hi in bands]
print("band shares", [f"{x:.1%}" for x in shares])

fig, ax = s.figure("wide")
s.bars(ax, centres, counts, colors, horizontal=False, thickness=0.8, radius=2)
ymax = counts.max() * 1.25
ax.set_ylim(0, ymax)
ax.set_xlim(-0.8, top + 0.8)

# a compact key in the empty upper right: each band's colour and its share of stands
band_names = ["under 10 pp", "10\u201320 pp", "20 pp and more"]
key = s.legend(ax, [(f"{name}: {100 * share:.0f} %", color) for name, share, color in zip(band_names, shares, band_colors)],
               loc="upper right", anchor=(1, 1), ncols=1)
key.set_title("Stands with an error of", prop={"size": s.TEXT_SIZE})
key.get_title().set_color(s.INK_2)
key._legend_box.align = "left"
key.set_frame_on(True)  # a white ground, so the gridline does not run through the key
key.get_frame().set(facecolor=s.BACKGROUND, edgecolor="none")

near = error < 1
pure = (s.stack(df, "register")[near] > 0).sum(axis=1) == 1

# median and mean: thin lines from the base to just above the bars, labelled
for value, label in ((median, "median"), (mean, "mean")):
    height = counts.max() * 1.13
    ax.plot([value, value], [0, height], color=s.INK, linewidth=1.1, solid_capstyle="butt", zorder=3)
    ha, dx = ("right", 2) if label == "median" else ("left", -2)
    s.direct_label(ax, value, height, f"{label} {s.pp(value)}", dx=dx, dy=4, ha=ha, va="bottom",
                   size=s.TEXT_SIZE, weight="medium" if label == "mean" else "normal")

ax.set_xticks([0, 10, 20, 30, 40, 50, 60], ["0", "10", "20", "30", "40", "50", "60+"])
ax.set_xlabel("Share error of a stand (pp)")
yt = [0, 1000, 2000, 3000]
ax.set_yticks(yt, [s.thousands(v) for v in yt])
ax.set_ylabel("Stands per 1 pp")
s.axes_style(ax, grid="y", spines=("bottom",))

s.title(fig, f"Half the stands are within {median:.1f} pp; a long tail lifts the mean",
        f"Share error per stand against the forest register, {s.thousands(len(df))} test stands, in 1 pp steps")
s.note(fig, f"Share error: the part of a stand's composition put on the wrong species. "
            f"The first bar: {s.thousands(near.sum())} stands under 1\u00a0pp, {100 * pure.mean():.0f} % of them pure (one species). "
            f"The last bar holds the {100 * np.mean(error >= top):.1f} % of stands at {top} pp or more (up to 100 pp).")
s.save(fig, "error_distribution")
