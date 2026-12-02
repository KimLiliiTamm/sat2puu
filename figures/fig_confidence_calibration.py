"""Expected against observed error in ten equal groups of test stands (sorted by expected error); the dots sit on the diagonal."""
import numpy as np
from scipy.stats import spearmanr

import style as s

df = s.load_scored("test")
error = df["error_pp"].to_numpy()
expected = df["expected_error_pp"].to_numpy()

# ten equal groups by expected error, as rocket/final_eval.py makes them
order = np.argsort(expected)
groups = np.array_split(order, 10)
mean_expected = np.array([expected[g].mean() for g in groups])
mean_observed = np.array([error[g].mean() for g in groups])
q25 = np.array([np.percentile(error[g], 25) for g in groups])
q75 = np.array([np.percentile(error[g], 75) for g in groups])
rho = spearmanr(expected, error).statistic

# check against the final report
report = s.load_metrics()["sets"]["test"]["expected_error"]
for row, e, o in zip(report["deciles"], mean_expected, mean_observed):
    assert abs(row["expected_pp"] - e) < 1e-6 and abs(row["observed_pp"] - o) < 1e-6, (row, e, o)
assert abs(report["spearman"] - rho) < 1e-6, (report["spearman"], rho)
print("expected", mean_expected.round(1), "\nobserved", mean_observed.round(1), "\nspearman", round(rho, 3))

fig, ax = s.figure("standard")
network = s.MODEL_COLORS["network"]
lim = 45
ax.plot([0, lim], [0, lim], color=s.BASELINE, linewidth=1.2, zorder=1)  # expected = observed

# the middle half of the stands in each group, then the group mean
ax.vlines(mean_expected, q25, q75, color=network, alpha=0.20, linewidth=7, zorder=2, capstyle="round")
ax.plot(mean_expected, mean_observed, color=network, linewidth=0, marker="o", markersize=11,
        markeredgecolor=s.BACKGROUND, markeredgewidth=2, zorder=3)

# confidence levels of the demo as a coloured strip over the expected-error axis, named above it
for level, (lo, hi) in zip(s.CONFIDENCE_LEVELS, [(0, 10), (10, 20), (20, lim)]):
    ax.plot([lo + 0.25, hi - 0.25], [lim, lim], color=s.CONFIDENCE_COLORS[level], linewidth=3.5,
            solid_capstyle="butt", clip_on=False, zorder=4)
    ax.annotate(s.CONFIDENCE_NAMES[level].replace(" confidence", ""), ((lo + hi) / 2, lim), xytext=(0, 8),
                textcoords="offset points", ha="center", va="bottom", fontsize=s.TEXT_SIZE - 1, color=s.INK_2)

ax.set_aspect("equal")
ax.set_xlim(0, lim)
ax.set_ylim(0, lim)
ticks = [0, 10, 20, 30, 40]
ax.set_xticks(ticks)
ax.set_yticks(ticks)
ax.set_xlabel("Expected error (pp)")
ax.set_ylabel("Observed error (pp)")
s.axes_style(ax, grid="both", spines=("bottom", "left"))

n = len(groups[0])
s.title(fig, "The expected error matches the observed error in every tenth",
        f"{s.thousands(len(df))} test stands in ten equal groups of about {s.thousands(n)}, sorted by the model's expected error")
s.note(fig, "Grey diagonal: expected = observed. Dot: the group's mean expected and mean observed error; bar: 25th to 75th percentile of the observed "
            f"error in the group. Most confident tenth: expected {s.pp(mean_expected[0])}, observed {s.pp(mean_observed[0])}; "
            f"least confident: {s.pp(mean_expected[-1])} and {s.pp(mean_observed[-1])}. Observed: share error against the forest "
            f"register. Per stand the rank correlation is {rho:.2f}: the groups agree, single stands scatter. "
            "Strip on top: the confidence levels (expected error below 10 pp, 10-20, above 20).")
s.save(fig, "confidence_calibration")
