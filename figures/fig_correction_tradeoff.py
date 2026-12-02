"""The correction's penalty: share error against the false-pure rate on the test stands, for each setting."""
import style as s

test = s.load_metrics()["sets"]["test"]
points = {"none": test["uncorrected"]}
penalties = ["0", "0.5", "1", "2"]
for p in penalties:
    points[p] = test["corrected"][p]
mixed = test["corrected"]["1"]["strict_mixed_stands"]

for name, entry in points.items():
    count = round(entry["false_pure_percent"] * mixed / 100)
    print(f"{name:>5}: {entry['share_error_pp']:.3f} pp, false-pure {entry['false_pure_percent']:.3f} % ({count} of {mixed})")

# check: the store's per-stand errors give the headline (penalty 1) and the uncorrected entry
df = s.load_scored("test")
assert abs(df["error_pp"].mean() - points["1"]["share_error_pp"]) < 1e-6
assert abs(df["error_uncorrected_pp"].mean() - points["none"]["share_error_pp"]) < 1e-6

fig, ax = s.figure("wide")
hero = s.MODEL_COLORS["network"]
xs = [points[p]["false_pure_percent"] for p in penalties]
ys = [points[p]["share_error_pp"] for p in penalties]
ax.plot(xs, ys, color=hero, linewidth=2.2, zorder=2)
ax.plot(xs, ys, "o", color=hero, markersize=11, markeredgecolor=s.BACKGROUND, markeredgewidth=2, zorder=3)
none = points["none"]
ax.plot(none["false_pure_percent"], none["share_error_pp"], "o", color=s.INK_3, markersize=11,
        markeredgecolor=s.BACKGROUND, markeredgewidth=2, zorder=3)
chosen = points["1"]
ax.plot(chosen["false_pure_percent"], chosen["share_error_pp"], "o", markersize=24, markerfacecolor="none",
        markeredgecolor=hero, markeredgewidth=1.6, zorder=4)


def label(entry, name, dx, dy, ha, va, weight="normal", color=s.INK):
    s.direct_label(ax, entry["false_pure_percent"], entry["share_error_pp"], name, dx=dx, dy=dy, ha=ha, va=va, weight=weight,
                   color=color)


# each point named by its penalty; the chosen one also carries its value
label(points["0"], "penalty 0", 0, -14, "center", "top")
label(points["0.5"], "penalty 0.5", 0, -14, "center", "top")
label(chosen, f"penalty 1, chosen: {s.pp(chosen["share_error_pp"], 2)}", -16, -14, "right", "top", weight="medium")
label(points["2"], "penalty 2", 0, 14, "center", "bottom")
label(none, f"no correction: {s.pp(none['share_error_pp'], 2)}", 0, 14, "center", "bottom", color=s.INK_2)

ax.set_xlim(1.2, 3.15)
ax.set_ylim(14.3, 15.02)
ax.set_xticks([1.5, 2.0, 2.5, 3.0], ["1.5 %", "2.0 %", "2.5 %", "3.0 %"])
ax.set_yticks([14.4, 14.6, 14.8, 15.0], [f"{v:.1f}" for v in [14.4, 14.6, 14.8, 15.0]])
ax.set_xlabel("Mixed stands called pure (false-pure rate)")
ax.set_ylabel("Share error (pp)")
s.axes_style(ax, grid="both", spines=())

gain = none["share_error_pp"] - chosen["share_error_pp"]
extra = round((chosen["false_pure_percent"] - none["false_pure_percent"]) * mixed / 100)
s.title(fig, f"The correction cuts the error by {gain:.2f} pp at almost no cost",
        f"Share error against the share of mixed stands wrongly called pure, on {s.thousands(len(df))} test stands, "
        f"for each penalty of the correction. Down and left is better.")
counts = {p: round(points[p]["false_pure_percent"] * mixed / 100) for p in ["none"] + penalties}
s.note(fig, f"Mixed: largest register share below 0.6 ({s.thousands(mixed)} test stands). Called pure: one named species predicted at 0.8 or more; "
            f"{counts['none']} stands without the correction, {counts['0']} / {counts['0.5']} / {counts['1']} / {counts['2']} with penalty 0 / 0.5 / 1 / 2. "
            "The correction (per-species thresholds and a power) was fitted on the calibration stands for each penalty; "
            "penalty 1 was chosen before the test stands were scored.")
s.save(fig, "correction_tradeoff")
