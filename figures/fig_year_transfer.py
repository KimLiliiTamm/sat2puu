"""The 17-stand test with other years' imagery: per stand the share error with 2025 imagery and with 2023, 2024, 2026."""
import json

import numpy as np

import style as s

folder = s.DATA / "year_transfer"
first = json.loads((folder / "result.json").read_text())             # holds the 2025 run on the dataset's own scene list
demo = json.loads((folder / "result_second_clearest.json").read_text())  # the demo's scene rule, other years
stands = list(first)

columns = [("2023", "2023"), ("2024", "2024"), ("2025", "2025\ntraining year"), ("2026", "2026"),
           ("2025 chosen", "2025, scenes\npicked by the demo")]
errors = {"2025": np.array([first[k]["runs"]["2025 list"]["share_error_pp"] for k in stands])}
for key in ("2023", "2024", "2026", "2025 chosen"):
    errors[key] = np.array([demo[k]["runs"][key]["share_error_pp"] for k in stands])
# the model's own expected error for the same runs (2025 list: from the store, below)
expected = {key: np.mean([demo[k]["runs"][key]["expected_error_pp"] for k in stands]) for key in ("2023", "2024", "2026", "2025 chosen")}

# check: the 2025 run on the dataset's scene list reproduces the stored test errors of these stands
df = s.load_scored("test").set_index("stand_id")
stored = df.loc[[int(k) for k in stands], "error_pp"].to_numpy()
assert np.allclose(stored, errors["2025"], atol=1e-6)
expected["2025"] = df.loc[[int(k) for k in stands], "expected_error_pp"].mean()
print("mean expected error", {k: round(v, 1) for k, v in expected.items()})

# paired difference to 2025 with a bootstrap interval over the 17 stands
rng = np.random.default_rng(20261202)
draws = rng.integers(0, len(stands), size=(10000, len(stands)))
differences = {}
for key in ("2023", "2024", "2026", "2025 chosen"):
    d = errors[key] - errors["2025"]
    low, high = np.percentile(d[draws].mean(axis=1), [2.5, 97.5])
    differences[key] = (d.mean(), low, high)
for key, values in errors.items():
    extra = differences.get(key)
    print(f"{key:>12}: mean {values.mean():.1f} pp" + (f", vs 2025 {extra[0]:+.1f} [{extra[1]:+.1f}, {extra[2]:+.1f}]" if extra else ""))



def swarm(values, dot_pp=3.2, dot_x=0.075):
    """x offsets so that dots of one column do not overlap (dot size in data units of each axis)"""
    offsets = np.zeros(len(values))
    placed = []
    for i in np.argsort(values):
        for step in range(40):
            dx = (step + 1) // 2 * dot_x * (1 if step % 2 else -1)
            if all(((dx - ox) / dot_x) ** 2 + ((values[i] - oy) / dot_pp) ** 2 >= 1 for ox, oy in placed):
                break
        offsets[i] = dx
        placed.append((dx, values[i]))
    return offsets


fig, ax = s.figure("wide")
positions = {key: i for i, (key, _) in enumerate(columns)}
positions["2025 chosen"] = 4.35  # the control stands a little apart
own_year, other_year = s.MODEL_COLORS["network"], s.DIFF_COLORS[5]
x = {key: positions[key] + swarm(errors[key]) for key, _ in columns}

# one faint line per stand through the four years
years = ["2023", "2024", "2025", "2026"]
for i in range(len(stands)):
    ax.plot([x[y][i] for y in years], [errors[y][i] for y in years], color=s.BASELINE, linewidth=0.7, alpha=0.6, zorder=1)

for key, _ in columns:
    color = own_year if key.startswith("2025") else other_year
    ax.scatter(x[key], errors[key], s=60, color=color, edgecolor=s.BACKGROUND, linewidth=1.2, zorder=3)
    mean = errors[key].mean()
    ax.plot([positions[key] - 0.3, positions[key] + 0.3], [mean, mean], color=s.INK, linewidth=3, solid_capstyle="butt", zorder=4)
    # the model's own expected error, a dashed bar beside the mean
    ax.plot([positions[key] - 0.3, positions[key] + 0.3], [expected[key]] * 2, color=s.INK, linewidth=1.6, linestyle=(0, (2, 2)),
            zorder=4)
    # the mean written above each column
    ax.annotate(s.pp(mean), (positions[key], 1), xycoords=ax.get_xaxis_transform(), xytext=(0, 6), textcoords="offset points",
                ha="center", va="bottom", fontsize=s.VALUE_SIZE, color=s.INK, fontweight="medium")

# the two bars named once, right of the 2026 column
s.direct_label(ax, positions["2026"] + 0.3, errors["2026"].mean(), "mean", dx=8, dy=6, ha="left", va="center", size=s.NOTE_SIZE + 1.5,
               color=s.INK_2)
s.direct_label(ax, positions["2026"] + 0.3, expected["2026"], "expected", dx=8, dy=-6, ha="left", va="center",
               size=s.NOTE_SIZE + 1.5, color=s.INK_2)

ax.set_xticks([positions[k] for k, _ in columns], [label for _, label in columns])
ax.get_xticklabels()[2].set_color(s.INK)
ax.set_xlim(-0.4, 5.05)
ax.set_ylim(-2, 68)
ax.set_yticks([0, 20, 40, 60], ["0", "20", "40", "60"])
ax.set_ylabel("Share error of a stand (pp)")
s.axes_style(ax, grid="y", spines=("bottom",))

low_mean = min(errors[y].mean() for y in ("2023", "2024", "2026"))
high_mean = max(errors[y].mean() for y in ("2023", "2024", "2026"))
s.title(fig, f"With other years' imagery the error rises from {errors['2025'].mean():.0f} to {low_mean:.0f}-{high_mean:.0f} pp",
        f"The 2025-trained model on the same {len(stands)} random test stands with each year's imagery. Solid bar: mean; "
        f"dashed: the model's own expected error, which hardly moves.")
changes = "; ".join(f"{k.replace(' chosen', ', demo scenes')} {d:+.1f} ({low:+.1f} to {high:+.1f})" for k, (d, low, high) in differences.items())
s.note(fig, f"Only {len(stands)} stands: the size of the effect, not a precise number. Change against 2025 in pp, "
            f"paired by stand, with a 95\u00a0% bootstrap interval over the stands: {changes}. Not separated: weather and phenology of the year, which dates were clear, "
            f"the imagery processing version, stands cut after their inventory (2026).")
s.save(fig, "year_transfer")
