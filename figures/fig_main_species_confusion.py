"""The register's main species against the model's: rows normalised to percent, counts per row at the side."""
import numpy as np
from matplotlib.patches import Rectangle

import style as s

df = s.load_scored("test")
register = s.stack(df, "register")
predicted = s.stack(df, "corrected")

# stands with one largest register share, as the report's dominant accuracy (661 ties left out)
unique = (register == register.max(axis=1, keepdims=True)).sum(axis=1) == 1
true = register[unique].argmax(axis=1)
guess = predicted[unique].argmax(axis=1)
counts = np.zeros((7, 7), dtype=int)
np.add.at(counts, (true, guess), 1)
rows = counts.sum(axis=1)
percent = 100 * counts / rows[:, None]
accuracy = 100 * np.trace(counts) / counts.sum()

reported = s.load_metrics()["sets"]["test"]["corrected"]["1"]["dominant_accuracy_percent"]
assert abs(accuracy - reported) < 1e-9, (accuracy, reported)
# the store's main-species columns say the same
assert (df.dominant_register[unique].map(s.SPECIES.index).to_numpy() == true).all()
print(f"{counts.sum()} stands, accuracy {accuracy:.2f} %")
off = percent.copy()
np.fill_diagonal(off, 0)
for i, j in sorted(np.ndindex(7, 7), key=lambda ij: -off[ij])[:6]:
    print(f"{s.SPECIES[i]} -> {s.SPECIES[j]}: {off[i, j]:.1f} % ({counts[i, j]})")

fig, ax = s.figure("standard")
ax.imshow(percent, cmap=s.DENSITY_CMAP, vmin=0, vmax=100, aspect="auto")
# a thin surface gap between the cells
for k in np.arange(-0.5, 7, 1):
    ax.axhline(k, color=s.BACKGROUND, linewidth=2)
    ax.axvline(k, color=s.BACKGROUND, linewidth=2)
for i in range(7):
    for j in range(7):
        value = percent[i, j]
        if value >= 0.5:
            ax.text(j, i, f"{value:.0f}", ha="center", va="center", fontsize=s.VALUE_SIZE,
                    color=s.BACKGROUND if value >= 45 else s.INK, fontweight="medium" if i == j else "normal")

names = [s.SPECIES_NAMES[k] for k in s.SPECIES]
ax.set_yticks(range(7), names)
ax.set_xticks(range(7), [n.replace(" ", "\n") for n in names])
ax.xaxis.tick_top()
ax.tick_params(axis="x", pad=6)
ax.tick_params(axis="y", pad=26)
ax.set_xlabel("Main species by the model, % of each row", labelpad=10)
ax.xaxis.set_label_position("top")
ax.annotate("In the register", (-0.5, -0.5), xytext=(-26, 6), textcoords="offset points", ha="right", va="bottom",
            fontsize=s.TEXT_SIZE, color=s.INK_2)
s.axes_style(ax, grid=None, spines=())

# a species swatch beside each row name, as everywhere else
for i, k in enumerate(s.SPECIES):
    ax.add_patch(Rectangle((-0.5 - 0.26, i - 0.13), 0.16, 0.26, facecolor=s.SPECIES_COLORS[k], clip_on=False,
                           transform=ax.transData))
s.title(fig, f"Same main species as the register for {accuracy:.1f} % of stands",
        f"Percent of each register row, {s.thousands(counts.sum())} test stands. Most mix-ups go to birch, the commonest species.")
s.note(fig, f"Main species: a stand's largest share. Rows hold {s.thousands(rows.max())} ({s.SPECIES_NAMES[s.SPECIES[rows.argmax()]].lower()}) "
            f"to {s.thousands(rows.min())} ({s.SPECIES_NAMES[s.SPECIES[rows.argmin()]].lower()}) stands. "
            f"{s.thousands((~unique).sum())} stands with tied register shares are left out, as in the final report. Blank: below 0.5 %.")
s.save(fig, "main_species_confusion")
