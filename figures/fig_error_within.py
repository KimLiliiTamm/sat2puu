"""Cumulative share of test stands within a given share error, for the network and the two XGBoost models."""
import numpy as np

import style as s

df = s.load_scored("test")
errors = {"network": df["error_pp"].to_numpy(), "xgb_own": df["error_own_pp"].to_numpy(),
          "xgb_thesis": df["error_liis_pp"].to_numpy()}

grid = np.linspace(0, 45, 451)
curves = {key: 100 * (values[None, :] <= grid[:, None]).mean(axis=1) for key, values in errors.items()}
marks = (10, 20)
within = {key: {m: 100 * (values <= m).mean() for m in marks} for key, values in errors.items()}
# check: the curve at the right end and the medians
for key, values in errors.items():
    assert abs(curves[key][-1] - 100 * (values <= 45).mean()) < 1e-9
    print(key, {m: round(v, 1) for m, v in within[key].items()}, "median", round(np.median(values), 2))

fig, ax = s.figure("wide")
for m in marks:
    ax.axvline(m, color=s.BASELINE, linewidth=1, zorder=1)
for key in ["xgb_thesis", "xgb_own", "network"]:
    ax.plot(grid, curves[key], color=s.MODEL_COLORS[key], linewidth=2.6 if key == "network" else 2, zorder=3)
    for m in marks:
        ax.scatter([m], [within[key][m]], s=70, color=s.MODEL_COLORS[key], edgecolor=s.BACKGROUND, linewidth=2,
                   zorder=4)

# values at the two marks: the network above its dot (the XGBoost values are in the title and subtitle)
for m in marks:
    s.direct_label(ax, m, within["network"][m], f"{within['network'][m]:.0f} %", dx=-9, dy=6, ha="right",
                   va="bottom", weight="medium", size=s.VALUE_SIZE)
s.legend(ax, [(s.MODEL_SHORT["network"], s.MODEL_COLORS["network"], "line"),
              (s.MODEL_NAMES["xgb_own"], s.MODEL_COLORS["xgb_own"], "line"),
              (s.MODEL_NAMES["xgb_thesis"], s.MODEL_COLORS["xgb_thesis"], "line")], anchor=(0, 1.02))

ax.set_xlim(0, 45)
ax.set_ylim(0, 104)
ax.set_xticks([0, 10, 20, 30, 40])
ax.set_yticks([0, 25, 50, 75, 100], ["0 %", "25 %", "50 %", "75 %", "100 %"])
ax.set_xlabel("Share error at most (pp)")
ax.set_ylabel("Stands within")
s.axes_style(ax, grid="y", spines=("bottom",))

net, own = within["network"][10], within["xgb_own"][10]
s.title(fig, f"The network gets {net:.0f} % of stands within 10 pp; XGBoost {own:.0f} %",
        f"Share of the {s.thousands(len(df))} test stands whose share error is at most the value on the axis; "
        "higher is better. Within 20 pp: {:.0f} % against {:.0f} %.".format(within["network"][20], within["xgb_own"][20]))
s.note(fig, "Share error: the part of a stand's composition put on the wrong species. "
            "Medians: network " + f"{np.median(errors['network']):.1f}, XGBoost, ours {np.median(errors['xgb_own']):.1f}, "
            f"XGBoost, thesis recipe (Sentinel-2 part) {np.median(errors['xgb_thesis']):.1f} pp. "
            f"Dots mark 10 and 20 pp; the XGBoosts there: ours {within['xgb_own'][10]:.0f} % and {within['xgb_own'][20]:.0f} %, "
            f"thesis recipe {within['xgb_thesis'][10]:.0f} % and {within['xgb_thesis'][20]:.0f} %.")
s.save(fig, "error_within")
