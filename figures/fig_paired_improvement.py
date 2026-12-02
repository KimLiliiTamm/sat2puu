"""Per test stand: XGBoost's (our features) share error minus the network's, as a histogram split at zero."""
import numpy as np

import style as s

df = s.load_scored("test")
metrics = s.load_metrics()["sets"]["test"]
difference = (df["error_own_pp"] - df["error_pp"]).to_numpy()  # positive: the network is closer to the register

mean, median = difference.mean(), np.median(difference)
better, worse, tied = (difference > 0).mean(), (difference < 0).mean(), (difference == 0).mean()
# check: the mean difference is the report's gap between the two models
assert abs(-mean - metrics["baselines"]["own"]["ensemble_minus_baseline_corrected"]["difference_pp"]) < 1e-9
print(f"mean {mean:.2f} median {median:.2f} better {better:.4f} worse {worse:.4f} tied {tied:.4f}")

# 1 pp bins from -30 to 50; the few stands beyond are pooled into the end bins
low, high = -30, 50
clipped = np.clip(difference, low + 0.5, high - 0.5)
edges = np.arange(low, high + 1, 1)
counts, _ = np.histogram(clipped, edges)
percent = 100 * counts / len(df)
centres = edges[:-1] + 0.5
outside_low, outside_high = (difference < low).mean(), (difference > high).mean()
print(f"pooled below {low}: {100 * outside_low:.2f} %, above {high}: {100 * outside_high:.2f} %")

better_color, worse_color = s.DIFF_COLORS[1], s.DIFF_COLORS[5]
fig, ax = s.figure("wide")
colors = [better_color if c > 0 else worse_color for c in centres]
s.bars(ax, centres, percent, colors, horizontal=False, thickness=0.78, radius=3)

top = percent.max()
ax.set_ylim(0, top * 1.12)
ax.set_xlim(low, high)
ax.set_xticks([-30, -20, -10, 0, 10, 20, 30, 40, 50], [f"\u2212{-t}" if t < 0 else str(t) for t in [-30, -20, -10, 0, 10, 20, 30, 40, 50]])
ax.set_yticks([0, 2, 4, 6, 8])
ax.set_yticklabels(["0 %", "2 %", "4 %", "6 %", "8 %"])
s.axes_style(ax, grid=None, spines=("bottom",))  # no grid: it ran through the big figures
ax.set_xlabel("Share error of XGBoost (our features) minus the network's, per stand (pp)")
ax.set_ylabel("Stands per 1 pp step")

# zero and the mean
ax.axvline(0, color=s.INK, linewidth=1.1, zorder=3)
ax.axvline(mean, color=s.INK_2, linewidth=1.1, zorder=3, ymax=0.97)
s.direct_label(ax, mean, top * 1.07, f"mean {mean:.1f} pp", dx=6, ha="left", va="center", color=s.INK)

# each side's share of stands, a compact label with its colour key
for x, side, share, text, color in ((-7, "right", worse, "XGBoost closer", worse_color),
                                    (13, "left", better, "network closer", better_color)):
    ax.text(x, top * 0.66, f"{100 * share:.0f} %", ha=side, va="bottom", fontsize=s.VALUE_SIZE + 6, color=s.INK,
            fontweight="medium")
    ax.text(x, top * 0.645, text, ha=side, va="top", fontsize=s.TEXT_SIZE, color=s.INK_2)
    swatch = x - 1.4 if side == "left" else x + 1.4
    ax.scatter([swatch], [top * 0.705], s=90, marker="s", color=color, zorder=4)

s.title(fig, f"The network is closer to the register on {100 * better:.0f} % of stands",
        f"Per test stand, XGBoost's (our features) share error minus the network's, in 1 pp steps; "
        f"right of zero the network is better. {s.thousands(len(df))} stands.")
s.note(fig, f"Bar height: share of all test stands; the percentages are the stands on each side of zero. Median difference {median:.1f} pp. The end bins also hold the stands beyond -30 pp "
            f"({100 * outside_low:.1f} %) and 50 pp ({100 * outside_high:.1f} %). "
            + ("No stand is tied." if tied == 0 else f"Tied: {100 * tied:.1f} %."))
s.save(fig, "paired_improvement")
