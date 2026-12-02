"""Per species: R2 of the predicted share for the network and both XGBoost models (dots); RMSE goes to the caption."""
import numpy as np

import style as s

df = s.load_scored("test")
metrics = s.load_metrics()["sets"]["test"]
register = s.stack(df, "register")
predictions = {"network": s.stack(df, "corrected"), "xgb_own": s.stack(df, "baseline_own_corrected"),
               "xgb_thesis": s.stack(df, "baseline_liis_corrected")}
reported = {"network": metrics["corrected"]["1"]["per_species"],
            "xgb_own": metrics["baselines"]["own"]["corrected"]["per_species"],
            "xgb_thesis": metrics["baselines"]["liis"]["corrected"]["per_species"]}

# r2 = 1 - sum of squared errors / sum of squares around the register mean, per species (as rocket/final_eval.py)
spread = ((register - register.mean(axis=0)) ** 2).sum(axis=0)
r2, rmse = {}, {}
for key, shares in predictions.items():
    difference = shares - register
    r2[key] = 1 - (difference ** 2).sum(axis=0) / spread
    rmse[key] = 100 * np.sqrt((difference ** 2).mean(axis=0))
    for k, species in enumerate(s.SPECIES):
        assert abs(r2[key][k] - reported[key][species]["r2"]) < 1e-9, (key, species)
        assert abs(rmse[key][k] - reported[key][species]["rmse_pp"]) < 1e-9, (key, species)
    print(key, np.round(r2[key], 3), np.round(rmse[key], 2))
assert all(r2["network"] > r2["xgb_own"]) and all(rmse["network"] < rmse["xgb_own"])

fig, ax = s.figure("wide")
rows = np.arange(len(s.SPECIES))[::-1]
order = ["xgb_thesis", "xgb_own", "network"]  # the network drawn last, on top

for y, k in zip(rows, range(len(s.SPECIES))):
    row = [r2[key][k] for key in order]
    ax.plot([min(row), max(row)], [y, y], color=s.GRID, linewidth=2.4, zorder=1)
    for key in order:
        ax.scatter(r2[key][k], y, s=150 if key == "network" else 110, color=s.MODEL_COLORS[key],
                   edgecolor=s.BACKGROUND, linewidth=2, zorder=3)
    s.direct_label(ax, r2["network"][k], y, f"{r2['network'][k]:.2f}", dx=12, weight="bold", size=s.VALUE_SIZE)

ax.set_xlim(0.3, 1.0)
ax.set_xticks([0.4, 0.6, 0.8, 1.0], ["0.4", "0.6", "0.8", "1.0"])
ax.set_xlabel("R² of the predicted share (1 is perfect)")
ax.set_ylim(-0.6, len(s.SPECIES) - 0.4)
ax.set_yticks([])
s.axes_style(ax, grid="x", spines=())

# species names with their colour swatch at the left
for y, species in zip(rows, s.SPECIES):
    ax.annotate(s.SPECIES_NAMES[species], (0, y), xycoords=("axes fraction", "data"), xytext=(-30, 0),
                textcoords="offset points", ha="right", va="center", fontsize=s.TEXT_SIZE + 1, color=s.INK)
    ax.scatter([-0.025], [y], s=110, marker="s", color=s.SPECIES_COLORS[species],
               transform=ax.get_yaxis_transform(), clip_on=False, zorder=3)

s.legend(ax, [(s.MODEL_SHORT[key], s.MODEL_COLORS[key], "o") for key in ["network", "xgb_own", "xgb_thesis"]],
         anchor=(0, 1.04))

rmse_text = "; ".join(f"{s.SPECIES_NAMES[sp].lower()} {rmse['network'][k]:.1f} / {rmse['xgb_own'][k]:.1f}"
                      for k, sp in enumerate(s.SPECIES))
s.title(fig, "The network leads on all seven species; pine is easiest",
        f"R² of each species' predicted share against the forest register, on {s.thousands(len(df))} test stands. "
        "\"Other\", a pool of every species outside the six, is the hardest for every model.")
s.note(fig, "R²: the share of the register's variation across stands that the prediction explains; it puts all species "
            f"on one scale. XGBoost, thesis: the Sentinel-2 part of the earlier thesis recipe. RMSE in pp, network / XGBoost (our features): {rmse_text}; it is small for rare species "
            "because their shares are mostly near zero.")
s.save(fig, "per_species_quality")
