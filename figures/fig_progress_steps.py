"""The changes that were kept, in the order they were made: what each one took off the validation share error."""
import json

import numpy as np

import style as s

validation = s.load_metrics()["sets"]["validation"]
batch78 = json.loads((s.DATA / "experiments/batch78_result.json").read_text())["models"]
history = json.loads((s.DATA / "training/member_00_seed42/run_history.json").read_text())[-1]
validation_stands = history["data"]["selection"]["validation_stands"]

# validation share error after each kept change. single networks from docs/experiments.md (tables named
# per row, seed 42 unless noted) and batch78_result.json (deeper networks); the ensemble and the correction
# from the final report
coverage_seeds = [15.52, 15.46, 15.51, 15.47]  # docs/experiments.md, table "Batch 6", column "Cell coverage"
start = ("First national run, width 48", 17.86)  # table "State on 1 December", row 3
steps = [
    ("Averaged weights, 60 epochs", 17.31, "one_network"),       # table "Batch 2", width 48
    ("Width 120", 16.18, "one_network"),                         # table "Batch 2", width 120
    ("Edge-cell flag", 15.75, "one_network"),                    # table "Batch 3", inside-cell flag, seed 42
    ("Width 192", 15.60, "one_network"),                         # table "Batches 4 and 5", width 192, seed 42
    ("Cell coverage instead of the flag", float(np.mean(coverage_seeds)), "one_network"),
    ("One extra layer per stage", np.mean([batch78["w192 111 s42"]["raw"], batch78["w192 111 s137"]["raw"]]), "one_network"),
    ("Width 384", batch78["w384 111 s42"]["raw"], "one_network"),
    ("Four networks averaged", validation["uncorrected"]["share_error_pp"], "network"),
    ("Correction (penalty 1): final model", validation["corrected"]["1"]["share_error_pp"], "network"),
]
xgb = validation["baselines"]["own"]["corrected"]["share_error_pp"]
test = s.load_metrics()["sets"]["test"]["corrected"]["1"]["share_error_pp"]

after = [v for _, v, _ in steps]
before = [start[1]] + after[:-1]
gains = [b - a for b, a in zip(before, after)]
print(f"{start[1]:6.2f}  {start[0]}")
for (name, value, _), gain in zip(steps, gains):
    print(f"{value:6.2f}  -{gain:.2f}  {name}")
print("total", round(start[1] - after[-1], 2), "xgboost, own, corrected, validation", round(xgb, 2), "test headline", round(test, 2))

fig, ax = s.figure("wide")
n = len(steps)
positions = np.arange(n + 1)[::-1]  # the starting point on top, then one row per step
colors = [s.MODEL_COLORS[c] for _, _, c in steps]

# a falling staircase: each change is a bar from the error before it to the error after it,
# with a hairline down to the next row where that row starts
ax.plot(start[1], positions[0], "o", color=s.INK_3, markersize=9, markeredgecolor=s.BACKGROUND, markeredgewidth=2, zorder=3)
s.direct_label(ax, start[1], positions[0], s.pp(start[1], 2), dx=10, color=s.INK_2)
for position, b, a, color in zip(positions[1:], before, after, colors):
    s.bars(ax, [position], [a], color, thickness=0.62, start=b)
    ax.plot([b, b], [position, position + 1], color=s.BASELINE, linewidth=0.9, zorder=1)
    s.direct_label(ax, b, position, f"\u2212{b - a:.2f}", dx=8, size=s.VALUE_SIZE)
s.direct_label(ax, after[-1], positions[-1], s.pp(after[-1], 2), dx=-8, ha="right", size=s.VALUE_SIZE, weight="medium")

s.legend(ax, [(s.MODEL_SHORT["one_network"], s.MODEL_COLORS["one_network"]), ("Ensemble of four", s.MODEL_COLORS["network"])],
         loc="lower right", anchor=(1, 0.04), ncols=1)
ax.set_yticks(positions, [start[0]] + [name for name, _, _ in steps])
ax.get_yticklabels()[-1].set_color(s.INK)
ax.set_xlim(13.6, 18.4)
ax.set_xticks([14, 15, 16, 17, 18], ["14", "15", "16", "17", "18"])
ax.set_ylim(-0.6, n + 0.6)
ax.set_xlabel("Validation share error (pp)")
s.axes_style(ax, grid="x", spines=())

s.title(fig, f"From {start[1]:.1f} to {after[-1]:.1f} pp: widening the network gave the most",
        f"What each kept change took off the validation share error ({s.thousands(validation_stands)} stands), "
        f"in the order the changes were made. Each bar runs from the error before the change to the error after it.")
s.note(fig, f"Single networks: one or two seeds (four for cell coverage); seeds differ by up to 0.05 pp. For comparison, XGBoost with our features: {xgb:.2f} pp on the "
            f"same stands. On the {s.thousands(46828)} test stands the final model scores {test:.2f} pp.")
s.save(fig, "progress_steps")
