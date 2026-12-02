"""Validation share error against network width, for the original depth and with one extra layer per stage."""
import json

import numpy as np

import style as s

# batches 7 and 8: compact inputs and cell coverage, seed 42 unless a second seed is named
# (docs/experiments.md, table "Batches 7 and 8, deeper networks and width"; numbers from batch78_result.json)
batch = json.loads((s.DATA / "experiments/batch78_result.json").read_text())
models = batch["models"]
print("validation stands", batch["stands"])

original = {192: [models["w192 000 s42"]["raw"], models["w192 000 s137"]["raw"]],
            512: [models["w512 000 s42"]["raw"]]}
deeper = {192: [models["w192 111 s42"]["raw"], models["w192 111 s137"]["raw"]],
          256: [models["w256 111 s42"]["raw"]],
          384: [models["w384 111 s42"]["raw"]],
          512: [models["w512 111 s42"]["raw"]]}
# parameters of the deeper network at each width (same table, column "Parameters")
parameters = {192: "267 k", 256: "470 k", 384: "1.05 M", 512: "1.86 M"}

# check against the table in docs/experiments.md (rounded to two decimals there)
documented = {("000", 192): (15.52, 15.46), ("000", 512): (15.35,), ("111", 192): (15.20, 15.20),
              ("111", 256): (15.12,), ("111", 384): (15.04,), ("111", 512): (15.05,)}
for (depth, width), values in documented.items():
    series = original if depth == "000" else deeper
    assert np.allclose(np.round(series[width], 2), values), (depth, width, series[width], values)

fig, ax = s.figure("wide")
x = np.log2  # widths on a log scale: each step is a factor
hero, other = s.MODEL_COLORS["network"], s.INK_3

for series, color, z, width, style in ((original, other, 2, 1.4, (0, (4, 3))), (deeper, hero, 3, 2.2, "-")):
    widths = sorted(series)
    means = [np.mean(series[w]) for w in widths]
    # the original depth was measured at 192 and 512 only: dashed between them
    ax.plot(x(widths), means, color=color, linewidth=width, linestyle=style, zorder=z)
    for w in widths:
        for value in series[w]:  # every seed as its own dot
            ax.plot(x(w), value, "o", color=color, markersize=9, markeredgecolor=s.BACKGROUND, markeredgewidth=2, zorder=z + 1)

# the chosen setting
chosen = deeper[384][0]
ax.plot(x(384), chosen, "o", markersize=20, markerfacecolor="none", markeredgecolor=hero, markeredgewidth=1.6, zorder=5)
s.direct_label(ax, x(384), chosen, f"chosen, {s.pp(chosen, 2)}", dx=0, dy=-16, ha="center", va="top", size=s.VALUE_SIZE,
               weight="medium")

# series names at the lines' right ends, values at the measured points
s.direct_label(ax, x(512), original[512][0], f"Original depth  {s.pp(original[512][0], 2)}", dx=14, color=s.INK_2)
s.direct_label(ax, x(512), deeper[512][0], f"One extra layer per stage  {s.pp(deeper[512][0], 2)}", dx=14)
for series in (original, deeper):
    s.direct_label(ax, x(192), np.mean(series[192]), s.pp(np.mean(series[192]), 2), dx=-14, ha="right")
s.direct_label(ax, x(256), deeper[256][0], s.pp(deeper[256][0], 2), dx=-8, dy=-10, ha="right", va="top")

# parameter counts of the deeper network under the axis ticks
widths = [192, 256, 384, 512]
ax.set_xticks(x(widths), [f"{w}\n{parameters[w]}" for w in widths])
ax.set_xlim(x(118), x(1100))
ax.set_ylim(14.93, 15.57)
ax.set_yticks([15.0, 15.1, 15.2, 15.3, 15.4, 15.5], [f"{v:.1f}" for v in [15.0, 15.1, 15.2, 15.3, 15.4, 15.5]])
ax.set_xlabel("Width (units per layer) and parameters")
ax.set_ylabel("Validation share error (pp)")
s.axes_style(ax, grid="y", spines=("bottom",))

gain = np.mean(original[192]) - np.mean(deeper[192])
s.title(fig, "Depth helps more than width, and width stops helping at 384",
        f"Validation share error of single networks ({s.thousands(batch['stands'])} stands). One extra layer per stage "
        f"gains {gain:.2f} pp at width 192; widening from 384 to 512 gains nothing.")
s.note(fig, "One seed per point, two at width 192 (dots); eight seeds of one setting differ by up to 0.05\u00a0pp. "
            "Parameter counts under the widths are those of the deeper network. All with compact inputs and cell coverage; the dashed line joins the two measured widths of the original depth.")
s.save(fig, "width_and_depth")
