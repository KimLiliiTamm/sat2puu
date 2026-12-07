"""Deck version of ../fig_error_by_species_count.py: error by the number of species in the register, the final model against our XGBoost."""
import numpy as np

import deck_style as d
from deck_style import s

df = s.load_scored("test")
register = s.stack(df, "register")

# species with a register share of at least 5 % ("other" counts as one), five and more pooled
count = np.minimum((register >= 0.05).sum(axis=1), 5)
groups = [1, 2, 3, 4, 5]
labels = ["1", "2", "3", "4", "5 or more"]
table = df.groupby(count).agg(network=("error_pp", "mean"), xgb_own=("error_own_pp", "mean"))
print(table.round(2))

x = np.arange(len(groups))
fig, ax = d.figure()
width, step = 0.28, 0.15
for key, shift, color in (("network", -step, d.GREEN), ("xgb_own", step, d.GREEN_PALE)):
    values = table.loc[groups, key].to_numpy()
    s.bars(ax, x + shift, values, color, horizontal=False, thickness=width)
    s.value_labels(ax, x + shift, values, horizontal=False, size=d.VALUE_SIZE, color=d.TEXT,
                   weight="bold" if key == "network" else "normal")

ax.set_xticks(x, labels)
ax.set_xlim(-0.6, len(groups) - 0.4)
ax.set_ylim(0, 32)
ax.set_yticks([0, 10, 20, 30])
ax.set_ylabel("Mean composition error (pp)")
ax.set_xlabel("Species in the register's composition (shares of at least 5 %)")
d.axes_style(ax, grid="y", spines=("bottom",))
s.legend(ax, [("Final model", d.GREEN), ("Our XGBoost model", d.GREEN_PALE)], anchor=(0, 1.0))
d.save(fig, "error_by_species_count")
