"""Keep only the most confident X % of test stands: the mean error of the kept stands, from the most confident tenth to all."""
import numpy as np

import style as s

df = s.load_scored("test")
error = df["error_pp"].to_numpy()
expected = df["expected_error_pp"].to_numpy()

# most confident first, as rocket/final_eval.py orders them
order = np.argsort(expected)
n = len(order)
kept_mean = np.cumsum(error[order]) / np.arange(1, n + 1)  # mean error of the first k stands


def mean_of_most_confident(fraction):
    return error[order[:int(fraction * n)]].mean()


# check against the final report
report = s.load_metrics()["sets"]["test"]["expected_error"]["most_confident"]
for key, value in report.items():
    fraction = int(key.split()[0]) / 100
    assert abs(mean_of_most_confident(fraction) - value) < 1e-9, (key, value)
print({k: round(v, 2) for k, v in report.items()})

fractions = np.linspace(0.10, 1.0, 400)
curve = np.array([kept_mean[int(f * n) - 1] for f in fractions])

fig, ax = s.figure("wide")
network = s.MODEL_COLORS["network"]
ax.fill_between(100 * fractions, 0, curve, color=network, alpha=0.08, linewidth=0)
ax.plot(100 * fractions, curve, color=network, linewidth=2.6)

# all stands as the reference: keeping stands at random would stay on this line
everything = error.mean()
ax.axhline(everything, color=s.BASELINE, linewidth=1.2, zorder=1)
s.direct_label(ax, 10, everything, f"all stands {s.pp(everything)}", dx=2, dy=8,
               va="bottom", color=s.INK_2, size=s.TEXT_SIZE - 1)

# labelled points: the most confident tenth (where the curve starts), quarter, half, three quarters;
# the x ticks name the fraction, so the label is the value alone
for fraction in (0.10, 0.25, 0.50, 0.75):
    value = mean_of_most_confident(fraction)
    big = fraction > 0.10
    ax.plot([100 * fraction], [value], marker="o", markersize=11 if big else 8, color=network,
            markeredgecolor=s.BACKGROUND, markeredgewidth=2 if big else 1.5, zorder=5)
    # the first point's label goes below right, clear of the rising curve
    s.direct_label(ax, 100 * fraction, value, s.pp(value), dx=-6 if big else 8, dy=14 if big else -10,
                   ha="right" if big else "left", va="bottom" if big else "top", size=s.VALUE_SIZE + 2 if big else s.TEXT_SIZE, weight="medium" if big else "normal",
                   color=s.INK if big else s.INK_2)

ax.set_xlim(8, 102)
ax.set_ylim(0, 16.5)
ax.set_xticks([10, 25, 50, 75, 100], ["10 %", "25 %", "50 %", "75 %", "100 %"])
ax.set_yticks([0, 5, 10])  # no 15 gridline beside the all-stands line at 14.5
ax.set_xlabel("Share of stands kept, most confident first")
ax.set_ylabel("Mean share error (pp)")
s.axes_style(ax, grid="y", spines=("bottom",))

s.title(fig, f"Keep the most confident half and the error drops to {mean_of_most_confident(0.5):.0f} pp",
        f"Mean share error of the kept stands, most confident first; {s.thousands(n)} test stands "
        f"sorted by the model's expected error")
s.note(fig, "Share error against the forest register. The curve starts at the most confident tenth. "
            f"The grey line is all stands ({s.pp(everything)}), which is also what a random selection would keep on average. "
            "Each point is a mean over the kept stands: single stands still scatter.")
s.save(fig, "coverage_curve")
