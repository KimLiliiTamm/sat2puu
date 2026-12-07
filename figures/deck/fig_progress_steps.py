"""Deck version of ../fig_progress_steps.py: what each kept change took off the validation error, in the order the changes were made."""
import json

import numpy as np

import deck_style as d
from deck_style import s

validation = s.load_metrics()["sets"]["validation"]
batch78 = json.loads((s.DATA / "experiments/batch78_result.json").read_text())["models"]

# validation error after each kept change; the sources of the numbers are named in ../fig_progress_steps.py
coverage_seeds = [15.52, 15.46, 15.51, 15.47]
start = ("First national run, width 48", 17.86)
steps = [
    ("Averaged weights, 60 epochs", 17.31),
    ("Width 120", 16.18),
    ("Edge-cell flag", 15.75),
    ("Width 192", 15.60),
    ("Cell coverage instead of the flag", float(np.mean(coverage_seeds))),
    ("One extra layer per stage", np.mean([batch78["w192 111 s42"]["raw"], batch78["w192 111 s137"]["raw"]])),
    ("Width 384", batch78["w384 111 s42"]["raw"]),
    ("Four networks averaged", validation["uncorrected"]["share_error_pp"]),
    ("Calibration: final model", validation["corrected"]["1"]["share_error_pp"]),
]

after = [v for _, v in steps]
before = [start[1]] + after[:-1]
print(f"{start[1]:6.2f}  {start[0]}")
for (name, value), b in zip(steps, before):
    print(f"{value:6.2f}  -{b - value:.2f}  {name}")

fig, ax = d.figure()
n = len(steps)
positions = np.arange(n + 1)[::-1]  # the starting point on top, then one row per step

# a falling staircase: each change is a bar from the error before it to the error after it,
# with a hairline down from the row above
ax.plot(start[1], positions[0], "o", color=d.TEXT_2, markersize=9, markeredgecolor=d.PANEL, markeredgewidth=2, zorder=3)
s.direct_label(ax, start[1], positions[0], s.pp(start[1], 2), dx=10, color=d.TEXT, size=d.VALUE_SIZE)
for position, b, a in zip(positions[1:], before, after):
    s.bars(ax, [position], [a], d.GREEN, thickness=0.62, start=b)
    ax.plot([b, b], [position, position + 1], color=d.BASELINE, linewidth=0.9, zorder=1)
    s.direct_label(ax, b, position, f"−{b - a:.2f}", dx=8, size=d.VALUE_SIZE, color=d.TEXT)
s.direct_label(ax, after[-1], positions[-1], s.pp(after[-1], 2), dx=-8, ha="right", size=d.VALUE_SIZE, color=d.TEXT, weight="bold")

ax.set_yticks(positions, [start[0]] + [name for name, _ in steps])
ax.get_yticklabels()[-1].set_color(d.TEXT)
ax.set_xlim(13.3, 18.4)   # room for the final value left of the last bar
ax.set_xticks([14, 15, 16, 17, 18], ["14", "15", "16", "17", "18"])
ax.set_ylim(-0.6, n + 0.6)
ax.set_xlabel("Validation composition error (pp)")
d.axes_style(ax, grid="x", spines=())
d.save(fig, "progress_steps")
