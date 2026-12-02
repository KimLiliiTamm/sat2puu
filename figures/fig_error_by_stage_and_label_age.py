"""Heatmap of the mean share error by development stage and inventory year of the register entry, values and stand counts in the cells."""
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

import style as s

df = s.load_scored("test")
df["year"] = df["inventory_date"].str[:4]
stages = ["L", "K", "V", "Y"]          # pole to mature; young stands are not in the test set
years = ["2022", "2023", "2024", "2025"]

table = df.pivot_table(index="stage", columns="year", values="error_pp", aggfunc="mean").loc[stages, years]
counts = df.pivot_table(index="stage", columns="year", values="error_pp", aggfunc="size").loc[stages, years]
by_stage = df.groupby("stage")["error_pp"].mean().loc[stages]
by_year = df.groupby("year")["error_pp"].mean().loc[years]

# check against the final report
groups = s.load_metrics()["sets"]["test"]["corrected"]["1"]["groups"]
for stage in stages:
    assert abs(groups["growth_stage"][stage]["share_error_pp"] - by_stage[stage]) < 1e-9
    for year in years:
        entry = groups["stage_and_inventory_year"][f"{stage} {year}"]
        assert entry["stands"] == counts.loc[stage, year]
        assert abs(entry["share_error_pp"] - table.loc[stage, year]) < 1e-9, (stage, year)
for year in years:
    assert abs(groups["inventory_year"][year]["share_error_pp"] - by_year[year]) < 1e-9
print(table.round(1), "\n", by_stage.round(1), "\n", by_year.round(1))

fig, ax = s.figure("wide")
norm = Normalize(vmin=11, vmax=19)
gap = 0.35  # the "all years" column and "all stages" row sit a little apart


def cell(x, y, value):
    color = s.ERROR_CMAP(norm(value))
    ax.add_patch(plt.Rectangle((x - 0.48, y - 0.46), 0.96, 0.92, facecolor=color, linewidth=0))
    ink = s.INK if norm(value) < 0.5 else "#ffffff"  # white from 15 pp up
    ax.text(x, y, f"{value:.1f}", ha="center", va="center", fontsize=s.VALUE_SIZE + 4, color=ink, fontweight="medium")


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
ax.annotate("Mean share\nerror (pp)", xy=(0, 1), xycoords="axes fraction", xytext=(-16, 8), textcoords="offset points",
            ha="right", va="bottom", fontsize=s.TEXT_SIZE, color=s.INK_2, linespacing=1.3)
s.axes_style(ax, grid=None, spines=())

s.title(fig, "Mature stands fit worst, more so where the register entry is older",
        f"Mean share error (pp) by development stage and inventory year, {s.thousands(len(df))} test stands; "
        f"the images are all from 2025")
s.note(fig, f"An older entry has had more seasons of cutting, storms and growth before the 2025 images, so part of "
            f"the gap may be the register being out of date rather than the model. Each cell holds {s.thousands(counts.values.min())} "
            f"to {s.thousands(counts.values.max())} stands; young stands are not in the test set.")
s.save(fig, "error_by_stage_and_label_age")
