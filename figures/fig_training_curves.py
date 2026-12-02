"""Validation share error per epoch of the four final networks: raw weights thin, averaged weights bold, kept epoch marked."""
import json

import numpy as np

import style as s

runs = sorted((s.DATA / "training").glob("member_*"))
metrics = s.load_metrics()["sets"]["validation"]

curves = []
selection = json.loads((runs[0] / "run_history.json").read_text())[-1]["data"]["selection"]
fit_stands, validation_stands = selection["fit_stands"], selection["validation_stands"]
for run in runs:
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    epochs = [r for r in rows if r["type"] == "epoch"]
    history = json.loads((run / "run_history.json").read_text())[-1]
    kept = history["best_average_epoch"]
    curve = {
        "name": run.name,
        "epoch": np.array([e["epoch"] for e in epochs]) + 1,  # 1-based: epoch 1 = after one pass
        "raw": np.array([e["validation"]["half_l1_pp"] for e in epochs]),
        "average": np.array([e["validation_average"]["half_l1_pp"] for e in epochs]),
        "kept": kept + 1,
        "minutes": history["wall_seconds_this_session"] / 60,
    }
    curve["kept_error"] = curve["average"][kept]
    curves.append(curve)

# check: the kept epoch's error is what the final report scores for each member on validation (uncorrected)
for curve, reported in zip(curves, metrics["members_uncorrected_pp"]):
    assert abs(curve["kept_error"] - reported) < 0.01, (curve["name"], curve["kept_error"], reported)
    print(curve["name"], "kept epoch", curve["kept"], round(curve["kept_error"], 3), "first epoch", round(curve["average"][0], 2),
          f"{curve['minutes']:.0f} min")

xgb = metrics["baselines"]["own"]["uncorrected"]["share_error_pp"]
kept_errors = [c["kept_error"] for c in curves]
kept_epochs = [c["kept"] for c in curves]

fig, ax = s.figure("wide")
raw_color = s.ROLE_COLORS["calibration"]  # a pale step of the network's indigo, solid so the key matches the lines
average_color = s.MODEL_COLORS["network"]
for curve in curves:
    ax.plot(curve["epoch"], curve["raw"], color=raw_color, linewidth=1.1, zorder=2)
for curve in curves:
    ax.plot(curve["epoch"], curve["average"], color=average_color, linewidth=2.2, zorder=3)
    k = curve["kept"] - 1
    ax.plot(curve["kept"], curve["average"][k], "o", color=average_color, markersize=9,
            markeredgecolor=s.BACKGROUND, markeredgewidth=2, zorder=4)

# the best XGBoost on the same validation stands, as a reference line
ax.axhline(xgb, color=s.MODEL_COLORS["xgb_own"], linewidth=1.2, zorder=1)
s.direct_label(ax, 23.6, xgb, f"XGBoost, our features: {s.pp(xgb)}", dx=0, dy=6, ha="right", va="bottom", color=s.INK_2)

# key above the plot
s.legend(ax, [("Weights after each epoch", raw_color, "line"), ("Averaged weights", average_color, "line"),
              ("Kept epoch", average_color, "o")])

ax.set_xlim(0.5, 23.8)
ax.set_ylim(14.4, 21.6)
ax.set_xticks([1, 5, 10, 15, 20])
ax.set_yticks([15, 17, 19, 21], ["15", "17", "19", "21"])
ax.set_xlabel("Epoch")
ax.set_ylabel("Validation share error (pp)")
s.axes_style(ax, grid="y", spines=("bottom",))

first = np.mean([c["average"][0] for c in curves])
s.title(fig, "The four networks train alike and settle after 13-15 epochs",
        f"Validation share error of the four final networks after each epoch, {s.thousands(validation_stands)} stands. "
        f"After one epoch the averaged weights are at {first:.1f} pp, already below the best XGBoost ({xgb:.1f} pp). "
        f"Kept: epochs {min(kept_epochs)}-{max(kept_epochs)}, {min(kept_errors):.2f}-{max(kept_errors):.2f} pp.")
s.note(fig, f"All before the correction step. An epoch is one pass over the {s.thousands(fit_stands)} training stands. Training stops 8 epochs after the averaged weights last improved; the dot is the epoch that is kept. "
            f"A run of 21-23 epochs takes about {np.mean([c['minutes'] for c in curves]):.0f} minutes on one A100 GPU.")
s.save(fig, "training_curves")
