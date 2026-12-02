"""Share error against the number of networks averaged: the ensemble study (validation) and the final ensemble (test)."""
import itertools
import json

import numpy as np

import style as s

# the ensemble study: width 192 with the inside-cell flag, eight seeds, validation
# (docs/experiments.md, table "The ensemble study"; numbers from study_result.json, mean over subsets)
study = json.loads((s.DATA / "experiments/study_result.json").read_text())
sizes = [1, 2, 4, 8]
study_raw = [study["A_size_raw"][str(k)]["mean"] for k in sizes]
study_corrected = [study["A_size_corrected"][str(k)]["mean"] for k in sizes]
assert np.allclose(np.round(study_raw, 2), [15.61, 15.38, 15.26, 15.20])        # documented, column "Uncorrected"
assert np.allclose(np.round(study_corrected, 2), [15.26, 14.96, 14.82, 14.74])  # documented 14.97 for two (rounding of a sampled mean)

# the final ensemble on the test stands: every subset of the four members, before the correction;
# after the correction only one network (the first, with its own correction) and all four exist
df = s.load_scored("test")
register, members = s.stack(df, "register"), s.stack(df, "members")
final_sizes = [1, 2, 3, 4]
final_raw = [np.mean([s.share_error(members[:, list(c)].mean(axis=1), register).mean()
                      for c in itertools.combinations(range(4), k)]) for k in final_sizes]
final_corrected = {1: s.share_error(s.one_network(df), register).mean(), 4: df["error_pp"].mean()}

metrics = s.load_metrics()["sets"]["test"]
assert abs(final_raw[-1] - metrics["uncorrected"]["share_error_pp"]) < 1e-6
assert abs(final_raw[0] - np.mean(metrics["members_uncorrected_pp"])) < 1e-6
assert abs(final_corrected[1] - metrics["first_member"]["corrected"]["share_error_pp"]) < 1e-6
assert abs(final_corrected[4] - metrics["corrected"]["1"]["share_error_pp"]) < 1e-6
print("study raw", np.round(study_raw, 3), "corrected", np.round(study_corrected, 3))
print("final raw", np.round(final_raw, 3), "corrected", {k: round(v, 3) for k, v in final_corrected.items()})

fig, (left, right) = s.figure("wide", ncols=2, sharey=True, gridspec_kw={"width_ratios": [1, 0.8]})
raw_color, corrected_color = s.INK_3, s.MODEL_COLORS["network"]


def series(ax, xs, ys, color, linestyle="-"):
    ax.plot(np.log2(xs), ys, color=color, linewidth=2.2, linestyle=linestyle, zorder=2)
    ax.plot(np.log2(xs), ys, "o", color=color, markersize=9, markeredgecolor=s.BACKGROUND, markeredgewidth=2, zorder=3)


series(left, sizes, study_raw, raw_color)
series(left, sizes, study_corrected, corrected_color)
series(right, final_sizes, final_raw, raw_color)
# after the correction only one network and all four were scored: dashed between them
series(right, [1, 4], [final_corrected[1], final_corrected[4]], corrected_color, linestyle=(0, (4, 3)))

# values on the corrected line only (the one that matters); the uncorrected line reads off the axis
for k, v in zip(sizes, study_corrected):
    s.direct_label(left, np.log2(k), v, f"{v:.2f}", dx=0, dy=-12 if k != 4 else -20, ha="center", va="top", size=s.VALUE_SIZE)
for k in (1, 4):
    s.direct_label(right, np.log2(k), final_corrected[k], f"{final_corrected[k]:.2f}", dx=0, dy=-12 if k != 4 else -20,
                   ha="center", va="top", size=s.VALUE_SIZE, weight="medium" if k == 4 else "normal")
s.legend(right, [("Before the correction", raw_color, "o"), ("After the correction", corrected_color, "o")],
         loc="upper right", anchor=(1, 1), ncols=1)

# the chosen four
for ax, value in ((left, study_corrected[2]), (right, final_corrected[4])):
    ax.plot(2, value, "o", markersize=20, markerfacecolor="none", markeredgecolor=corrected_color, markeredgewidth=1.6, zorder=4)

left.set_title("Study: validation, width 192", loc="left")
right.set_title("Final ensemble: test, width 384", loc="left")
left.set_xticks(np.log2(sizes), [str(k) for k in sizes])
right.set_xticks(np.log2(final_sizes), [str(k) for k in final_sizes])
left.set_xlim(-0.35, 3.35)
right.set_xlim(-0.3, 2.3)
left.set_ylim(14.3, 15.75)
left.set_ylabel("Share error (pp)")
left.set_yticks([14.5, 15.0, 15.5], [f"{v:.1f}" for v in [14.5, 15.0, 15.5]])
for ax in (left, right):
    ax.set_xlabel("Networks averaged")
    s.axes_style(ax, grid="y", spines=("bottom",))

gain_four = study_corrected[0] - study_corrected[2]
gain_eight = study_corrected[2] - study_corrected[3]
s.title(fig, "Four networks give most of the gain from averaging",
        f"Share error against the number of networks averaged (mean over all subsets of that size): the study on "
        f"{s.thousands(study['stands'])} validation stands, the final ensemble on {s.thousands(len(df))} test stands. "
        f"Going from four to eight gains only {gain_eight:.2f} pp more.")
s.note(fig, "Correction with penalty 1. After it the final ensemble was scored only as one network (with its own correction) and as all four, "
            "so that line is dashed. "
            "The panels differ in network and stands: compare their shapes, not their levels.")
s.save(fig, "ensemble_size")
