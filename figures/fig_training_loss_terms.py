"""One final network: training loss against validation error per epoch, with the epochs after the kept one shaded."""
import json

import numpy as np
import pandas as pd

import style as s

run = s.DATA / "training/member_00_seed42"
rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
train = pd.DataFrame([{"step": r["global_step"], "loss": r["loss"], **r["last_terms"]} for r in rows if r["type"] == "train"])
epochs = [r for r in rows if r["type"] == "epoch"]
config = json.loads((run / "config.json").read_text())
history = json.loads((run / "run_history.json").read_text())[-1]
validation_stands = history["data"]["selection"]["validation_stands"]

steps_per_epoch = int(np.ceil(history["data"]["selection"]["fit_stands"] / config["batch_size"]))  # as rocket/train.py
train["epoch"] = train["step"] / steps_per_epoch
kept = history["best_average_epoch"] + 1  # 1-based, the end of that epoch
last = len(epochs)
print("steps per epoch", steps_per_epoch, "kept epoch", kept, "last epoch", last, "logged points", len(train))

# "loss" is the mean over the 50 steps since the last log; light smoothing on top:
# a centred mean over 15 logged points (750 steps, about a third of an epoch)
smooth = train["loss"].rolling(15, center=True, min_periods=3).mean()


def epoch_mean(column, epoch):
    """mean of the logged values within one epoch (1-based)"""
    inside = (train["epoch"] > epoch - 1) & (train["epoch"] <= epoch)
    return train.loc[inside, column].mean()


# validation share error of the averaged weights (the copy that is kept), after each epoch
val_epoch = np.array([e["epoch"] for e in epochs]) + 1
val_error = np.array([e["validation_average"]["half_l1_pp"] for e in epochs])
assert abs(val_error[kept - 1] - s.load_metrics()["sets"]["validation"]["members_uncorrected_pp"][0]) < 0.01

loss_kept, loss_last = epoch_mean("loss", kept), epoch_mean("loss", last)
val_kept, val_last = val_error[kept - 1], val_error[-1]
parts = {c: (epoch_mean(c, kept), epoch_mean(c, last)) for c in ("composition", "dominant", "purity")}
print("loss", round(loss_kept, 3), "->", round(loss_last, 3), "validation", round(val_kept, 2), "->", round(val_last, 2))
for c, (a, b) in parts.items():
    print(f"{c}: {a:.3f} -> {b:.3f} ({100 * (b / a - 1):+.0f} %)")

fig, (left, right) = s.figure("wide", ncols=2)
hero, pale = s.MODEL_COLORS["network"], s.ROLE_COLORS["calibration"]
for ax in (left, right):
    ax.axvspan(kept, last + 0.5, color=s.GRID, alpha=0.7, linewidth=0, zorder=0)
    ax.set_xlim(0, last + 0.5)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_xlabel("Epoch")
    s.axes_style(ax, grid="y", spines=("bottom",))

# left: training loss, logged values faint, smoothed bold
left.plot(train["epoch"], train["loss"], color=pale, linewidth=0.6, zorder=1)
left.plot(train["epoch"], smooth, color=hero, linewidth=2.2, zorder=2)
left.plot(kept, loss_kept, "o", color=hero, markersize=9, markeredgecolor=s.BACKGROUND, markeredgewidth=2, zorder=3)
s.direct_label(left, kept, loss_kept, f"{loss_kept:.2f}", dx=0, dy=14, ha="center", va="bottom", size=s.VALUE_SIZE)
s.direct_label(left, last, loss_last, f"{loss_last:.2f}", dx=0, dy=14, ha="right", va="bottom", size=s.VALUE_SIZE)
s.direct_label(left, (kept + last) / 2, 1.18, f"{100 * (loss_last / loss_kept - 1):+.0f} %".replace("-", "\u2212"), dx=0, dy=0, ha="center",
               va="center", size=s.VALUE_SIZE, weight="medium")
left.set_ylim(0.8, 1.3)
left.set_yticks([0.9, 1.0, 1.1, 1.2, 1.3])
left.set_title("Training loss per stand", loc="left")

# right: validation share error of the kept (averaged) weights
right.plot(val_epoch, val_error, color=hero, linewidth=2.2, zorder=2)
right.plot(val_epoch, val_error, "o", color=hero, markersize=5, markeredgecolor=s.BACKGROUND, markeredgewidth=1, zorder=3)
right.plot(kept, val_kept, "o", color=hero, markersize=9, markeredgecolor=s.BACKGROUND, markeredgewidth=2, zorder=4)
s.direct_label(right, kept, val_kept, f"{val_kept:.2f}", dx=0, dy=14, ha="center", va="bottom", size=s.VALUE_SIZE)
s.direct_label(right, last, val_last, f"{val_last:.2f}", dx=0, dy=14, ha="right", va="bottom", size=s.VALUE_SIZE)
s.direct_label(right, (kept + last) / 2, 17.4, f"+{val_last - val_kept:.2f} pp", dx=0, dy=0, ha="center", va="center",
               size=s.VALUE_SIZE, weight="medium")
right.set_ylim(14.6, 19.2)
right.set_yticks([15, 16, 17, 18, 19], ["15", "16", "17", "18", "19"])
right.set_title("Validation share error (pp)", loc="left")

# the shaded epochs named once, at the top of each band
for ax, top in ((left, 1.3), (right, 19.2)):
    s.direct_label(ax, (kept + last + 0.5) / 2, top, "after the kept epoch", dx=0, dy=-5, ha="center", va="top", size=s.NOTE_SIZE,
                   color=s.INK_2)
first_steps = train["loss"].iloc[:5].mean()  # above the left panel's range; said in the note

dominant = parts["dominant"]
s.title(fig, f"Past epoch {kept}: training loss falls, validation error creeps up",
        f"One of the four final networks (seed 42). Shaded: the epochs after the kept epoch {kept} (dot), which training "
        f"runs on to confirm that the validation error no longer improves.")
s.note(fig, f"Loss per stand: composition (CE + Brier + 0.25 Huber) + 0.25 main species + 0.1 purity, logged every 50 steps "
            f"(bold: smoothed); values written are epoch means. After epoch {kept} the main-species part falls most "
            f"({dominant[0]:.2f} to {dominant[1]:.2f}, {100 * (dominant[1] / dominant[0] - 1):+.0f} %). "
            f"The first logged steps (loss {first_steps:.1f}) are above the left panel. "
            f"Training loss of the raw weights; validation error of the averaged weights, the copy that is kept, "
            f"on {s.thousands(validation_stands)} stands.")
s.save(fig, "training_loss_terms")
