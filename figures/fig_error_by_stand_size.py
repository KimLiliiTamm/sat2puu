"""Share error by stand size (20 m cells) for the network and the two XGBoost models, the network's lead shaded."""
import numpy as np
import pandas as pd

import style as s

df = s.load_scored("test")
reported = s.load_metrics()["sets"]["test"]["corrected"]["1"]["groups"]["cells"]

# the report's cell groups (a stand has at most 128 cells)
edges = [0, 5, 10, 25, 60, 127, 128]
names = ["1-5", "6-10", "11-25", "26-60", "61-127", "128"]
group = pd.cut(df["cells"], edges, labels=names)
table = df.groupby(group, observed=True).agg(stands=("error_pp", "size"), network=("error_pp", "mean"),
                                             xgb_own=("error_own_pp", "mean"), xgb_thesis=("error_liis_pp", "mean"))
table["lead"] = table["xgb_own"] - table["network"]
table["relative"] = table["lead"] / table["xgb_own"]

# check the network's groups against the report
for name, key in zip(names, ["1-5", "6-10", "11-25", "26-60", "61-127", "128-128"]):
    assert table.loc[name, "stands"] == reported[key]["stands"], name
    assert abs(table.loc[name, "network"] - reported[key]["share_error_pp"]) < 1e-6, name
print(table.round(3))

x = np.arange(len(names))
fig, ax = s.figure("wide")

# the network's lead over XGBoost (ours) as a soft band
ax.fill_between(x, table["network"], table["xgb_own"], color=s.MODEL_COLORS["network"], alpha=0.08, linewidth=0)
for key in ["xgb_thesis", "xgb_own", "network"]:
    color = s.MODEL_COLORS[key]
    ax.plot(x, table[key], color=color, linewidth=2.6 if key == "network" else 2, zorder=3)
    ax.scatter(x, table[key], s=80, color=color, edgecolor=s.BACKGROUND, linewidth=2, zorder=4)
for xi, value in zip(x, table["network"]):
    s.direct_label(ax, xi, value, f"{value:.1f}", dx=0, dy=-12, ha="center", va="top", weight="bold")

ax.set_ylim(0, 32)
ax.set_yticks([0, 10, 20, 30])
ax.set_ylabel("Mean share error (pp)")
ax.set_xticks(x, names)
ax.set_xlim(-0.35, len(names) - 0.65)
ax.set_xlabel("Stand size in 20 m cells (one cell is 0.04 ha)")
s.axes_style(ax, grid="y", spines=("bottom",))
s.legend(ax, [(s.MODEL_SHORT["network"], s.MODEL_COLORS["network"], "o"),
              (s.MODEL_NAMES["xgb_own"], s.MODEL_COLORS["xgb_own"], "o"),
              (s.MODEL_NAMES["xgb_thesis"], s.MODEL_COLORS["xgb_thesis"], "o")], anchor=(0, 1.04))

counts = ", ".join(f"{name}: {s.thousands(n)}" for name, n in zip(names, table["stands"]))
leads = ", ".join(f"{lead:.1f}" for lead in table["lead"])
s.title(fig, "Small stands are hardest; the network leads at every size",
        f"Mean share error against the forest register on {s.thousands(len(df))} test stands, by stand size. "
        "Shaded: the network's lead over XGBoost (our features).")
s.note(fig, f"Stands per group (cells): {counts}. Lead over XGBoost, ours, smallest to largest: {leads} pp; "
            f"relative to XGBoost's error it is similar in every group ({100 * table['relative'].min():.0f}-"
            f"{100 * table['relative'].max():.0f} %). No test stand has a single cell; a stand is cut to at most 128 cells.")
s.save(fig, "error_by_stand_size")
