"""The network against XGBoost (our features) on the test and the three harder held-out sets: a dumbbell per set."""
import numpy as np

import style as s

metrics = s.load_metrics()["sets"]


def interval(values, clusters, resamples=1000, seed=20261201):
    """95 % bootstrap interval of the mean over whole 5 km squares, as rocket/final_eval.py computes it."""
    rng = np.random.default_rng(seed)
    names, index = np.unique(clusters, return_inverse=True)
    sums, counts = np.bincount(index, weights=values), np.bincount(index)
    draws = rng.integers(0, len(names), (resamples, len(names)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return np.percentile(means, [2.5, 97.5])


# the four settings; the benchmark's primary figure is on its later-stage stands (docs/final_evaluation.md)
test = s.load_scored("test")
blocks = s.load_scored("blocks")
benchmark = s.load_scored("benchmark")
benchmark = benchmark[benchmark["stage"] != "N"]
young = s.load_scored("young")
rows = [
    ("test", test, "Test stands", f"test {s.thousands(len(test))} stands",
     metrics["test"]["corrected"]["1"]),
    ("blocks", blocks, "Whole 5 km squares held out",
     f"held-out squares {s.thousands(len(blocks))} stands in {blocks['block'].nunique()} squares",
     metrics["blocks"]["corrected"]["1"]),
    ("benchmark", benchmark, "Benchmark stands",
     f"benchmark {s.thousands(len(benchmark))} later-stage stands of the earlier comparison",
     metrics["benchmark"]["later_stage_with_usable_label"]["corrected"]),
    ("young", young, "Young stands", f"young {s.thousands(len(young))} stands",
     metrics["young"]["corrected"]["1"]),
]

results = []
for key, df, name, detail, reported in rows:
    net, own = df["error_pp"].mean(), df["error_own_pp"].mean()
    net_interval = interval(df["error_pp"].to_numpy(), df["block"].to_numpy())
    own_interval = interval(df["error_own_pp"].to_numpy(), df["block"].to_numpy())
    # check against the final report: the mean, and the interval where the report has one
    assert abs(net - reported["share_error_pp"]) < 1e-6, (key, net, reported["share_error_pp"])
    assert np.allclose(net_interval, reported["share_error_interval_squares_5km"]), key
    if key != "benchmark":
        own_reported = metrics[key]["baselines"]["own"]["corrected"]
        assert abs(own - own_reported["share_error_pp"]) < 1e-6, key
        assert np.allclose(own_interval, own_reported["share_error_interval_squares_5km"]), key
    results.append((name, detail, net, own, net_interval, own_interval))
    print(key, len(df), round(net, 2), round(own, 2), round(own - net, 2), net_interval.round(2), own_interval.round(2))

fig, ax = s.figure("wide")
fig.set_size_inches(9.6, 4.6)  # four rows need less height than a full slide
positions = np.arange(len(results))[::-1].astype(float)
net_color, own_color = s.MODEL_COLORS["network"], s.MODEL_COLORS["xgb_own"]

for y, (name, detail, net, own, net_interval, own_interval) in zip(positions, results):
    # the gap as a hairline connector
    ax.plot([net, own], [y, y], color=s.BASELINE, linewidth=2.2, zorder=1)
    # interval over squares: a soft capsule behind each dot (narrower than the dot on the large sets)
    for (low, high), color in ((net_interval, net_color), (own_interval, own_color)):
        ax.plot([low, high], [y, y], color=color, alpha=0.22, linewidth=11, solid_capstyle="round", zorder=2)
    ax.scatter([net], [y], s=150, color=net_color, edgecolor=s.BACKGROUND, linewidth=2, zorder=3)
    ax.scatter([own], [y], s=150, color=own_color, edgecolor=s.BACKGROUND, linewidth=2, zorder=3)
    s.direct_label(ax, min(net, net_interval[0]), y, f"{net:.1f}", dx=-12, ha="right", size=s.VALUE_SIZE, weight="bold")
    s.direct_label(ax, max(own, own_interval[1]), y, f"{own:.1f}", dx=12, size=s.VALUE_SIZE)

ax.set_xlim(0, 40)
ax.set_xticks([0, 10, 20, 30, 40])
ax.set_xlabel("Share error (pp)")
ax.set_ylim(-0.5, len(results) - 0.5)
ax.set_yticks(positions, [name for name, *_ in results])
ax.tick_params(axis="y", labelsize=s.TEXT_SIZE + 1, labelcolor=s.INK, pad=14)
s.axes_style(ax, grid="x", spines=())
s.legend(ax, [(s.MODEL_SHORT["network"], net_color, "o"), (s.MODEL_NAMES["xgb_own"], own_color, "o")],
         anchor=(0, 1.02))

gaps = [own - net for _, _, net, own, _, _ in results]
sizes = "; ".join(detail for _, detail, *_ in results)
s.title(fig, f"The network leads by {min(gaps):.0f}-{max(gaps):.0f} pp on every held-out set",
        "Mean share error against the forest register; lower is better. The error rises about 1 pp on whole "
        "held-out squares and doubles on young stands, a stage the models never trained on.")
s.note(fig, f"Sets: {sizes}. Lead of the network: " + ", ".join(f"{g:.1f}" for g in gaps) + " pp. "
            "Soft bands behind the dots: 95 % bootstrap interval over 5 km squares (the benchmark stands lie in only 94 squares). "
            "About a quarter of the held-out-square stands appeared in prediction files of earlier work.")
s.save(fig, "held_out_sets")
