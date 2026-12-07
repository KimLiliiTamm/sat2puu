"""Deck version of ../fig_error_by_stage_and_label_age.py: mean error by development stage and inventory year of the register entry."""
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, to_rgb

import deck_style as d
from deck_style import s

df = s.load_scored("test")
df["year"] = df["inventory_date"].str[:4]
stages = ["L", "K", "V", "Y"]          # pole to mature; young stands are not in the test set
years = ["2022", "2023", "2024", "2025"]

table = df.pivot_table(index="stage", columns="year", values="error_pp", aggfunc="mean").loc[stages, years]
by_stage = df.groupby("stage")["error_pp"].mean().loc[stages]
by_year = df.groupby("year")["error_pp"].mean().loc[years]
print(table.round(1), "\n", by_stage.round(1), "\n", by_year.round(1))

fig, ax = d.figure()
norm = Normalize(vmin=11, vmax=19)
gap = 0.35  # the "all years" column and "all stages" row sit a little apart


def cell(x, y, value):
    color = d.ERROR_CMAP(norm(value))
    ax.add_patch(plt.Rectangle((x - 0.48, y - 0.46), 0.96, 0.92, facecolor=color, linewidth=0))
    red, green, blue = to_rgb(color)
    light = 0.299 * red + 0.587 * green + 0.114 * blue > 0.42   # dark ink on the light cells
    ax.text(x, y, f"{value:.1f}", ha="center", va="center", fontsize=d.VALUE_SIZE + 5,
            color=d.FRAME if light else d.TEXT)


rows = len(stages)
for i, stage in enumerate(stages):
    y = rows - 1 - i
    for j, year in enumerate(years):
        cell(j, y, table.loc[stage, year])
    cell(len(years) + gap, y, by_stage[stage])
for j, year in enumerate(years):
    cell(j, -1 - gap, by_year[year])
cell(len(years) + gap, -1 - gap, df["error_pp"].mean())

ax.set_xlim(-0.6, len(years) + gap + 0.6)
ax.set_ylim(-1 - gap - 0.6, rows - 0.4)
ax.set_xticks(list(range(len(years))) + [len(years) + gap], years + ["All years"])
ax.set_yticks(list(range(rows))[::-1] + [-1 - gap], [s.STAGE_NAMES[x] for x in stages] + ["All stages"])
ax.xaxis.set_ticks_position("top")
ax.xaxis.set_label_position("top")
ax.set_xlabel("Inventory year of the register entry")
# what the cells hold, above the row labels
ax.annotate("Mean composition\nerror (pp)", xy=(0, 1), xycoords="axes fraction", xytext=(-16, 8), textcoords="offset points",
            ha="right", va="bottom", fontsize=d.TEXT_SIZE, color=d.TEXT_2, linespacing=1.3)
d.axes_style(ax, grid=None, spines=())
d.save(fig, "error_by_stage_and_label_age")
