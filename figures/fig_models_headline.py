"""Test share error of the five models, bars from zero with the value at the end."""
import numpy as np

import style as s

df = s.load_scored("test")
metrics = s.load_metrics()["sets"]["test"]
register = s.stack(df, "register")

# per-stand errors from the store; the average composition is not stored per stand, so it comes from the report
errors = {
    "network": df["error_pp"].mean(),
    "one_network": s.share_error(s.one_network(df), register).mean(),
    "xgb_own": df["error_own_pp"].mean(),
    "xgb_thesis": df["error_liis_pp"].mean(),
    "average": metrics["fit_set_average_for_every_stand"]["share_error_pp"],
}

# the report's entries: the check and the intervals over 5 km squares
reported = {
    "network": metrics["corrected"]["1"],
    "one_network": metrics["first_member"]["corrected"],
    "xgb_own": metrics["baselines"]["own"]["corrected"],
    "xgb_thesis": metrics["baselines"]["liis"]["corrected"],
    "average": metrics["fit_set_average_for_every_stand"],
}
for key, entry in reported.items():
    assert abs(errors[key] - entry["share_error_pp"]) < 1e-6, (key, errors[key], entry["share_error_pp"])
intervals = {key: entry["share_error_interval_squares_5km"] for key, entry in reported.items()}
gain = metrics["baselines"]["own"]["ensemble_minus_baseline_corrected"]
print({k: round(v, 2) for k, v in errors.items()}, gain["difference_pp"], gain["interval_squares_5km"])

order = s.MODELS
positions = np.arange(len(order))[::-1]
values = [errors[k] for k in order]

fig, ax = s.figure("wide")
s.bars(ax, positions, values, [s.MODEL_COLORS[k] for k in order], thickness=0.6)
labels = s.value_labels(ax, positions, values, texts=[s.pp(v) for v in values], offset=9)
labels[0].set_fontweight("bold")

ax.set_yticks(positions, [s.MODEL_NAMES[k] for k in order])
ax.get_yticklabels()[0].set_color(s.INK)
ax.set_xlim(0, 64)
ax.set_ylim(-0.6, len(order) - 0.4)
ax.set_xticks([])
s.axes_style(ax, grid=None, spines=("left",))

network, xgb = errors["network"], errors["xgb_own"]
low, high = sorted(-v for v in gain["interval_squares_5km"])
ranges = "; ".join(f"{s.MODEL_SHORT[k]} {intervals[k][0]:.1f}-{intervals[k][1]:.1f}" for k in order)
s.title(fig, f"The network's share error is {xgb - network:.1f} pp lower than the best XGBoost",
        f"Mean share error against the forest register on {s.thousands(len(df))} test stands; lower is better.")
s.note(fig, f"Share error: half the summed absolute difference between predicted and register shares. "
            f"Lead over XGBoost (our features) {xgb - network:.1f} pp ({low:.1f}-{high:.1f}), "
            f"{100 * (xgb - network) / xgb:.0f} % less error. 95 % bootstrap intervals over {s.thousands(df['block'].nunique())} 5 km squares: {ranges}. "
            "The thesis recipe also used lidar height and soil, which we did not have.")
s.save(fig, "models_headline")
