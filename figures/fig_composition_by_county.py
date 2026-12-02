"""Average species composition of the test stands per county: the register in the left panel, the model in the right."""
import numpy as np
from matplotlib.transforms import offset_copy
import pandas as pd

import style as s

df = s.load_scored("test")
register = pd.DataFrame(100 * s.stack(df, "register"), columns=s.SPECIES).groupby(df.county.to_numpy()).mean()
model = pd.DataFrame(100 * s.stack(df, "corrected"), columns=s.SPECIES).groupby(df.county.to_numpy()).mean()
stands = df.county.value_counts()

# the whole test set on top, then the counties from the most pine to the least
total_register = pd.Series(100 * s.stack(df, "register").mean(axis=0), index=s.SPECIES)
total_model = pd.Series(100 * s.stack(df, "corrected").mean(axis=0), index=s.SPECIES)
counties = register.MA.sort_values(ascending=False).index.tolist()

# the overall difference per species is the report's bias
bias = s.load_metrics()["sets"]["test"]["corrected"]["1"]["per_species"]
for k in s.SPECIES:
    assert abs((total_model[k] - total_register[k]) - bias[k]["bias_pp"]) < 1e-9, k
gap = (model - register).abs()
largest = gap.stack().idxmax()
print(f"largest county difference {gap.to_numpy().max():.2f} pp: {largest}")
print("overall:", (total_model - total_register).round(2).to_dict())

rows = [("All test stands", total_register, total_model, len(df))] + \
       [(c, register.loc[c], model.loc[c], stands[c]) for c in counties]

fig, axes = s.figure("wide", 1, 2, sharey=True)
fig.get_layout_engine().set(wspace=0.04)
positions = -np.arange(len(rows)) - np.where(np.arange(len(rows)) > 0, 0.4, 0)  # a little air below the total
for ax, column, label in zip(axes, (1, 2), ("Forest register", "Model")):
    for position, row in zip(positions, rows):
        left = 0.0
        for k in s.SPECIES:
            # a thin surface gap between the segments
            ax.barh(position, row[column][k], left=left, height=0.66, color=s.SPECIES_COLORS[k],
                    edgecolor=s.BACKGROUND, linewidth=1.0)
            left += row[column][k]
    ax.set_xlim(0, 100)
    ax.set_xticks([])  # every bar is 100 %
    s.axes_style(ax, grid=None, spines=())
    ax.set_title(label, loc="left", fontsize=s.SUBTITLE_SIZE, pad=8)
    ax.title.set_fontweight("medium")
axes[0].set_yticks(positions, [name for name, *_ in rows])
axes[0].tick_params(axis="y", labelsize=s.TEXT_SIZE - 1)  # sixteen rows: one point smaller so names do not touch
axes[0].get_yticklabels()[0].set_color(s.INK)
axes[0].set_ylim(positions[-1] - 0.6, 0.6)
# the species key in one column at the right, in stack order; this leaves the full height to the sixteen rows
key = s.legend(axes[1], [(s.SPECIES_NAMES[k], s.SPECIES_COLORS[k]) for k in s.SPECIES], loc="upper left",
               anchor=(1.04, 1.0), ncols=1)
key.set_in_layout(True)

limit = np.ceil(gap.to_numpy().max())  # a round bound above the largest gap (1.52 pp, birch in Harju)
birch = (model - register).KS
s.title(fig, f"County averages match the register within {limit:.0f} pp",
        f"Average species shares of the test stands per county, from the most pine to the least")
s.note(fig, f"{s.thousands(len(df))} test stands ({stands.min():,} to {stands.max():,} per county). The model gives a little "
            f"more birch in every county (+{birch.min():.1f} to +{birch.max():.1f} pp).")
s.save(fig, "composition_by_county")
