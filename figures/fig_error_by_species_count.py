"""Share error by the number of species in the register (shares of at least 5 %), the network against XGBoost (ours)."""
import numpy as np

import style as s

df = s.load_scored("test")
register = s.stack(df, "register")

# species with a register share of at least 5 % ("other" counts as one), five and more pooled
count = np.minimum((register >= 0.05).sum(axis=1), 5)
groups = [1, 2, 3, 4, 5]
labels = ["1", "2", "3", "4", "5 or more"]
table = df.groupby(count).agg(stands=("error_pp", "size"), network=("error_pp", "mean"), xgb_own=("error_own_pp", "mean"))
table["percent"] = 100 * table["stands"] / len(df)
assert table["stands"].sum() == len(df)
# the overall means must come back from the groups
assert abs((table["network"] * table["stands"]).sum() / len(df) - df["error_pp"].mean()) < 1e-9
print(table.round(2))

x = np.arange(len(groups))
fig, ax = s.figure("wide")
width, step = 0.28, 0.15
for key, shift in (("network", -step), ("xgb_own", step)):
    values = table.loc[groups, key].to_numpy()
    s.bars(ax, x + shift, values, s.MODEL_COLORS[key], horizontal=False, thickness=width)
    s.value_labels(ax, x + shift, values, horizontal=False, size=s.VALUE_SIZE,
                   weight="bold" if key == "network" else "normal")

ax.set_xticks(x, [f"{label}" for label in labels])
ax.set_xlim(-0.6, len(groups) - 0.4)
ax.set_ylim(0, 32)
ax.set_yticks([0, 10, 20, 30])
ax.set_ylabel("Mean share error (pp)")
ax.set_xlabel("Species in the register's composition (shares of at least 5 %)")
s.axes_style(ax, grid="y", spines=("bottom",))
s.legend(ax, [(s.MODEL_SHORT["network"], s.MODEL_COLORS["network"]),
              (s.MODEL_NAMES["xgb_own"], s.MODEL_COLORS["xgb_own"])], anchor=(0, 1.0))

shares = ", ".join(f"{label}: {percent:.0f} %" for label, percent in zip(labels, table.loc[groups, "percent"]))
s.title(fig, "Mixed stands are harder: the error grows with each species",
        f"Mean share error against the forest register on {s.thousands(len(df))} test stands, by how many species "
        f"the register lists; lower is better.")
s.note(fig, f"Share of test stands by species count: {shares}. "
            "\"Other\" (every species outside the six) counts as one species. The register's shares are inventory "
            "estimates, so in mixed stands part of the error may be the register's.")
s.save(fig, "error_by_species_count")
