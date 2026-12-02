"""Do the predicted shares mean what they say: mean register share among test stands grouped by predicted share.
Pine in one large panel, the other six species in small panels beside it."""
import numpy as np

import style as s

EDGES = np.array([0, 5, 15, 25, 35, 45, 55, 65, 75, 85, 95, 100.001])  # groups around 0, 10, ..., 100 %
FEW = 50  # groups with fewer stands get an open marker

df = s.load_scored("test")
register = 100 * s.stack(df, "register")
predicted = 100 * s.stack(df, "corrected")

# per species and group: mean predicted share, mean register share, stands
groups = {}
for k, species in enumerate(s.SPECIES):
    group = np.digitize(predicted[:, k], EDGES) - 1
    rows = []
    for g in range(len(EDGES) - 1):
        m = group == g
        if m.any():
            rows.append((predicted[m, k].mean(), register[m, k].mean(), int(m.sum())))
    groups[species] = np.array(rows)
    gap = groups[species][:, 1] - groups[species][:, 0]
    solid = groups[species][:, 2] >= FEW
    print(f"{species}: largest gap {gap[solid][np.abs(gap[solid]).argmax()]:+.1f} pp over groups with {FEW}+ stands, "
          f"top group {groups[species][-1, 0]:.1f} -> {groups[species][-1, 1]:.1f} ({int(groups[species][-1, 2])} stands)")
# the group means average back to the overall means (the per-species bias of the report)
bias = s.load_metrics()["sets"]["test"]["corrected"]["1"]["per_species"]
for species, rows in groups.items():
    weighted = ((rows[:, 0] - rows[:, 1]) * rows[:, 2]).sum() / rows[:, 2].sum()
    assert abs(weighted - bias[species]["bias_pp"]) < 1e-9, species
largest = max(np.abs(rows[rows[:, 2] >= FEW, 1] - rows[rows[:, 2] >= FEW, 0]).max() for rows in groups.values())


def draw(ax, species_list, size, ring):
    # agreement as a pale band, so it stays visible where a species line runs along it
    ax.plot([0, 100], [0, 100], color=s.GRID, linewidth=7, solid_capstyle="butt", zorder=1)
    for species in species_list[::-1]:  # the first species on top
        rows = groups[species]
        color = s.SPECIES_COLORS[species]
        ax.plot(rows[:, 0], rows[:, 1], color=color, linewidth=2, zorder=2, clip_on=False)
        solid = rows[:, 2] >= FEW
        ax.scatter(rows[solid, 0], rows[solid, 1], s=size, color=color, edgecolors=s.BACKGROUND, linewidths=ring, zorder=3,
                   clip_on=False)
        ax.scatter(rows[~solid, 0], rows[~solid, 1], s=size, facecolors=s.BACKGROUND, edgecolors=color, linewidths=1.5, zorder=3,
                   clip_on=False)
    # exact limits, so the 0 and 100 lines of the large and the small panels line up
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.set_yticks([0, 50, 100])
    s.axes_style(ax, grid="both", spines=())


fig = s.figure("wide")[0]
fig.axes[0].remove()
s.title(fig, "Predicted shares mean what they say",
        f"Mean register share of the test stands grouped by predicted share, {s.thousands(len(df))} stands")
s.note(fig, f"Groups of 10 pp around 0, 10, ..., 100 %. Open markers: under {FEW} stands; elsewhere the register "
            f"mean is within {largest:.1f} pp of the prediction. Grey band: agreement.")

# pine in one large panel, the other six species in a 2 x 3 block of small ones, placed by hand
fig.set_layout_engine("none")
width, height = fig.get_size_inches()
top = height * (1 - fig._s_top) - 0.30  # room for the panel names
bottom = height * fig._s_bottom + 0.58
big = top - bottom
small_gap = 0.55
small = (big - small_gap) / 2
x_big = s.MARGIN + 0.45
x_small = x_big + big + 0.95
main = fig.add_axes([x_big / width, bottom / height, big / width, big / height])
draw(main, ["MA"], 70, 1.5)
main.set_xlabel("Predicted share (%)")
main.set_ylabel("Mean register share (%)")
main.annotate(s.SPECIES_NAMES["MA"], (0, 1), xycoords="axes fraction", xytext=(0, 12), textcoords="offset points",
              fontsize=s.TEXT_SIZE, color=s.INK, va="bottom", fontweight="medium")
for i, species in enumerate(["KS", "KU", "LV", "LM", "HB", "OTHER"]):
    row, col = divmod(i, 3)
    x = x_small + col * (small + 0.40)
    y = top - small - row * (small + small_gap)
    ax = fig.add_axes([x / width, y / height, small / width, small / height])
    draw(ax, [species], 22, 0)
    if col:
        ax.set_yticklabels([])
    if not row:
        ax.set_xticklabels([])
    if (row, col) == (1, 1):
        ax.set_xlabel("Predicted share (%)")  # one x title under the small block, level with the big panel's
    ax.annotate(s.SPECIES_NAMES[species], (0, 1), xycoords="axes fraction", xytext=(0, 12), textcoords="offset points",
                fontsize=s.TEXT_SIZE, color=s.INK, va="bottom", fontweight="medium")
s.save(fig, "share_reliability")
