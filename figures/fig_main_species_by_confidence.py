"""How often the predicted main species is the register's, for the high, medium and low confidence test stands."""
import numpy as np

import style as s

df = s.load_scored("test")
register = s.stack(df, "register")
predicted = s.stack(df, "corrected")
level = s.confidence_level(df["expected_error_pp"].to_numpy())

# as sat2puu/calibration.py dominant_accuracy: stands with a tied largest register share are left out
unique = (register == register.max(axis=1, keepdims=True)).sum(axis=1) == 1
same = predicted.argmax(axis=1) == register.argmax(axis=1)

overall = 100 * same[unique].mean()
reported = s.load_metrics()["sets"]["test"]["corrected"]["1"]["dominant_accuracy_percent"]
assert abs(overall - reported) < 1e-9, (overall, reported)

rows = []
for name in s.CONFIDENCE_LEVELS:
    mask = unique & (level == name)
    rows.append((name, 100 * same[mask].mean(), mask.sum(), mask.sum() / unique.sum()))
    print(name, mask.sum(), round(100 * same[mask].mean(), 1))

fig, ax = s.figure("wide")
fig.set_size_inches(9.6, 4.4)  # three bars: a lower picture than a full 16:9
positions = np.arange(len(rows))[::-1]
values = [r[1] for r in rows]
patches = s.bars(ax, positions, values, [s.CONFIDENCE_COLORS[r[0]] for r in rows], thickness=0.58)
for patch in patches:
    patch.set_zorder(2)
s.value_labels(ax, positions, values, texts=[f"{v:.1f} %" for v in values], size=s.VALUE_SIZE + 4, weight="medium")
# row names
ax.set_yticks([])
for position, r in zip(positions, rows):
    ax.annotate(s.CONFIDENCE_NAMES[r[0]], (0, position), xytext=(-12, 0), textcoords="offset points", ha="right",
                va="center", fontsize=s.TEXT_SIZE + 1, color=s.INK)

# all stands as a reference line
ax.axvline(overall, color=s.INK_2, linewidth=1.1, zorder=1)
ax.annotate(f"all stands {overall:.1f} %", (overall, len(rows) - 0.45), xytext=(0, 4), textcoords="offset points",
            ha="center", va="bottom", fontsize=s.TEXT_SIZE - 1, color=s.INK_2)

ax.set_xlim(0, 112)
ax.set_ylim(-0.55, len(rows) - 0.45)
ax.set_xticks([0, 25, 50, 75, 100], ["0 %", "25 %", "50 %", "75 %", "100 %"])
ax.set_xlabel("Stands whose predicted main species is the register's")
s.axes_style(ax, grid="x", spines=("left",))

s.title(fig, f"At high confidence, {values[0]:.1f} % of main species match the register",
        f"Test stands whose largest predicted share is the register's largest species, by the model's confidence; "
        f"{s.thousands(unique.sum())} stands")
s.note(fig, f"Confidence from the model's expected error: high below 10 pp, medium 10 to 20 pp, low 20 pp and above. "
            f"Stands: {', '.join(f'{r[0]} {s.thousands(r[2])} ({100 * r[3]:.0f} %)' for r in rows)}; "
            f"{s.thousands((~unique).sum())} stands with a tied largest register share (such as 50/50) are left out.")
s.save(fig, "main_species_by_confidence")
