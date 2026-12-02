"""Disagreement between the four networks of a stand against its error: ten equal groups by disagreement, mean and middle half."""
import numpy as np
from scipy.stats import spearmanr

import style as s

df = s.load_scored("test")
error = df["error_pp"].to_numpy()
members = s.stack(df, "members")  # (n, 4, 7), each network before the final correction
average = members.mean(axis=1)

# disagreement: how far each network's shares are from the four-network average, as a share error, averaged over the four
spread = s.share_error(members, average[:, None, :]).mean(axis=1)
rho = spearmanr(spread, error).statistic
rho_expected = spearmanr(df["expected_error_pp"], error).statistic

# ten equal groups by disagreement, smallest first
order = np.argsort(spread)
groups = np.array_split(order, 10)
group_spread = np.array([spread[g].mean() for g in groups])
group_error = np.array([error[g].mean() for g in groups])
q25 = np.array([np.percentile(error[g], 25) for g in groups])
q75 = np.array([np.percentile(error[g], 75) for g in groups])
assert abs(np.mean(group_error) - error.mean()) < 0.01  # near-equal groups average back to the overall mean
print("spread", group_spread.round(2), "\nerror", group_error.round(1), "\nspearman", round(rho, 3),
      "expected-error spearman", round(rho_expected, 3))

fig, ax = s.figure("wide")
network = s.MODEL_COLORS["network"]
x = np.arange(1, 11)
ax.vlines(x, q25, q75, color=network, alpha=0.20, linewidth=9, zorder=2, capstyle="round")
ax.plot(x, group_error, color=network, linewidth=2.2, zorder=3)
ax.plot(x, group_error, color=network, marker="o", markersize=11, linestyle="", markeredgecolor=s.BACKGROUND,
        markeredgewidth=2, zorder=4)

# the two ends: their mean error, above the first group's bar and left of the last point
s.direct_label(ax, x[0], q75[0], s.pp(group_error[0]), dx=0, dy=8, ha="center", va="bottom",
               size=s.VALUE_SIZE, weight="medium")
s.direct_label(ax, x[-1], group_error[-1], s.pp(group_error[-1]), dx=-16, dy=4, ha="right", va="bottom",
               size=s.VALUE_SIZE, weight="medium")

ax.set_xlim(0.4, 10.6)
ax.set_ylim(0, 44)
# the axis counts tenths; each tick names the group's mean disagreement
ax.set_xticks(x, [f"{v:.1f}" for v in group_spread])
ax.set_yticks([0, 10, 20, 30, 40])
ax.set_xlabel("Disagreement between the four networks (pp)")
ax.set_ylabel("Mean share error (pp)")
s.axes_style(ax, grid="y", spines=("bottom",))

s.title(fig, "When the four networks disagree, the error is usually larger",
        f"{s.thousands(len(df))} test stands in ten equal groups of about {s.thousands(len(groups[0]))}, "
        f"from the most to the least agreement")
s.note(fig, "Each tick is one tenth of the stands, labelled with its mean disagreement; dot: the tenth's mean error. "
            "Disagreement: the mean share error between each network's shares and the average of the four. "
            f"Share error against the forest register. Per stand the rank correlation is {rho:.2f} "
            f"(the model's expected error: {rho_expected:.2f}). Bars: 25th to 75th percentile of each group.")
s.save(fig, "spread_vs_error")
