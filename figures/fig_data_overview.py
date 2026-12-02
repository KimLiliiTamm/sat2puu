"""The stands by role as one proportional bar, and two histograms of the test stands: cells per stand and usable dates."""
import json

import matplotlib
import numpy as np
from matplotlib.patches import Rectangle

import style as s

# counts per role: training from a final member's run record, the others from the final report
history = json.loads((s.DATA / "training/member_00_seed42/run_history.json").read_text())[-1]
selection = history["data"]["selection"]
sets = s.load_metrics()["sets"]
roles = [("Training", selection["fit_stands"]), ("Validation", selection["validation_stands"]),
         ("Calibration", sets["calibration"]["corrected"]["1"]["stands"]), ("Test", sets["test"]["corrected"]["1"]["stands"])]
assert [n for _, n in roles] == [259847, 38335, 38334, 46828], roles
total = sum(n for _, n in roles)

df = s.load_scored("test")
assert len(df) == roles[3][1]
held_out = int(df["used_earlier"].sum())
cells, dates = df["cells"].to_numpy(), df["usable_dates"].to_numpy()
print("total", total, "held out in test", held_out, "median cells", np.median(cells), "at the cap", (cells == 128).mean(),
      "median dates", np.median(dates), "range", dates.min(), dates.max())


fig, axes = s.figure("wide", nrows=2, ncols=2, gridspec_kw={"height_ratios": [0.42, 1]})
grid = axes[0, 0].get_gridspec()
for ax in axes[0]:
    ax.remove()
top = fig.add_subplot(grid[0, :])
left, right = axes[1]

# the proportional bar: one block per role with its share inside, a thin white gap between blocks,
# and a key under it with the names and counts in block order
start = 0
for name, n in roles:
    width = n / total
    top.add_patch(Rectangle((start, 0), width, 1, facecolor=s.ROLE_COLORS[name.lower()], edgecolor=s.BACKGROUND, linewidth=2.5))
    top.text(start + 0.008, 0.5, f"{100 * width:.0f} %", ha="left", va="center", fontsize=s.VALUE_SIZE, color=s.ROLE_TEXT[name.lower()])
    start += width
top.set_xlim(0, 1)
top.set_ylim(0, 1)
top.axis("off")
s.legend(top, [(f"{name} {s.thousands(n)}", s.ROLE_COLORS[name.lower()]) for name, n in roles], loc="upper left", anchor=(0, -0.12))

def median_line(ax, x, bar_top, label_y):
    """the median: a white cut through its bar, then a dark line up to its label"""
    ax.plot([x, x], [0, bar_top], color=s.BACKGROUND, linewidth=1.8, zorder=3)
    ax.plot([x, x], [bar_top, label_y], color=s.INK, linewidth=1.2, zorder=3)


# cells per stand: bins of four cells, and the cap of 128 as its own bar
color = s.ROLE_COLORS["test"]
LABEL_Y = 15.5  # height of both median labels in %, above the tallest bar of either panel; both panels share the scale
edges = np.arange(1, 129, 4)  # 1-4, 5-8, ..., 125-127 (the cap of 128 apart)
counts, _ = np.histogram(cells[cells < 128], bins=np.append(edges, 128))
share = 100 * counts / len(cells)
left.bar(edges, share, width=4, align="edge", color=color, edgecolor=s.BACKGROUND, linewidth=1.2)
cap_share = 100 * (cells == 128).mean()
left.bar(134, cap_share, width=4, align="edge", color=color, edgecolor=s.BACKGROUND, linewidth=1.2)
median_cells = np.median(cells)
median_line(left, median_cells, share[np.searchsorted(edges, median_cells, side="right") - 1], LABEL_Y)
s.direct_label(left, median_cells, LABEL_Y, f"median {median_cells:.0f}", dx=0, dy=3, ha="center", va="bottom")
left.set_ylim(0, LABEL_Y * 1.13)
left.set_xlim(0, 141)
# the cap of 128 (stands with more cells are read at 128) as its own bar, apart from the bins
left.set_xticks([1, 32, 64, 96, 136], ["1", "32", "64", "96", "128+"])
left.set_xlabel("20 m cells in the stand")
left.set_ylabel("Test stands")
left.set_title("Cells per stand", loc="left")

# days with usable imagery per stand in 2025: one bar per count
values, counts = np.unique(dates, return_counts=True)
day_share = 100 * counts / len(dates)
assert max(share.max(), cap_share, day_share.max()) < LABEL_Y - 1
right.bar(values, day_share, width=0.8, color=color)
median_dates = np.median(dates)
median_line(right, median_dates, day_share[values == median_dates][0], LABEL_Y)
s.direct_label(right, median_dates, LABEL_Y, f"median {median_dates:.0f}", dx=0, dy=3, ha="center", va="bottom")
right.set_ylim(0, LABEL_Y * 1.13)
right.set_xlim(9, 42)
right.set_xticks([10, 20, 30, 40])
right.set_xlabel("Days with usable imagery, 2025")
right.set_title("Clear days per stand", loc="left")

for ax in (left, right):
    ax.set_yticks([0, 5, 10])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f} %"))
    s.axes_style(ax, grid="y", spines=("bottom",))

s.title(fig, f"About {roles[0][1] / 1000:.0f},000 training stands; {s.thousands(roles[3][1])} held back for the one test",
        "Stands by role, and how much a test stand gives the network: Sentinel-2 cells in its polygon "
        "and days of clear imagery from March to November 2025.")
s.note(fig, f"Stands of at least 0.25 ha in stages pole to mature, inventoried 2022-2025, split at random by physical stand group. "
            f"The test includes {s.thousands(held_out)} earlier-used stands held out of training. The network reads at most 128 cells "
            f"and 48 scenes (two per ten-day window); {cap_share:.1f} % of test stands reach the cap of 128 cells. Median {median_cells:.0f} cells "
            f"(about {median_cells * 0.04:.0f} ha) and {median_dates:.0f} days. Histograms on all {s.thousands(len(df))} test stands.")
s.save(fig, "data_overview")
