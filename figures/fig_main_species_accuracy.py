"""How often the largest predicted species is the register's largest: five models, and the network by main species."""
import numpy as np

import style as s  # first: it puts the repo root on sys.path
from sat2puu import calibration

df = s.load_scored("test")
metrics = s.load_metrics()["sets"]["test"]
register = s.stack(df, "register")

# stands with one largest register share (ties are left out, as in the report)
unique = (register == register.max(axis=1, keepdims=True)).sum(axis=1) == 1
accuracy = {
    "network": calibration.dominant_accuracy(s.stack(df, "corrected"), register),
    "one_network": calibration.dominant_accuracy(s.one_network(df), register),
    "xgb_own": calibration.dominant_accuracy(s.stack(df, "baseline_own_corrected"), register),
    "xgb_thesis": calibration.dominant_accuracy(s.stack(df, "baseline_liis_corrected"), register),
    # the average composition is the same for every stand, so it is not stored per stand: from the report
    "average": metrics["fit_set_average_for_every_stand"]["dominant_accuracy_percent"],
}
reported = {"network": metrics["corrected"]["1"], "one_network": metrics["first_member"]["corrected"],
            "xgb_own": metrics["baselines"]["own"]["corrected"], "xgb_thesis": metrics["baselines"]["liis"]["corrected"]}
for key, entry in reported.items():
    assert abs(accuracy[key] - entry["dominant_accuracy_percent"]) < 1e-9, key
print({k: round(v, 2) for k, v in accuracy.items()})

# the network by the register's main species
main = register[unique].argmax(axis=1)
predicted = s.stack(df, "corrected")[unique].argmax(axis=1)
by_species = [100 * (predicted[main == k] == k).mean() for k in range(len(s.SPECIES))]
counts = [(main == k).sum() for k in range(len(s.SPECIES))]
# the average composition names birch for every stand: its accuracy is the share of birch stands
assert abs(accuracy["average"] - 100 * (main == s.SPECIES.index("KS")).mean()) < 1e-9
print(dict(zip(s.SPECIES, np.round(by_species, 1))), counts)

fig, (left, right) = s.figure("wide", 1, 2, gridspec_kw={"width_ratios": [1, 1]})

# left: five models
rows = np.arange(len(s.MODELS))[::-1]
values = [accuracy[k] for k in s.MODELS]
s.bars(left, rows, values, [s.MODEL_COLORS[k] for k in s.MODELS], thickness=0.46)
labels = s.value_labels(left, rows, values, texts=[f"{v:.1f} %" for v in values])
labels[0].set_fontweight("bold")
left.set_xlim(0, 115)  # the same scale in both panels
left.set_ylim(-0.6, len(s.MODELS) - 0.4)
left.set_yticks(rows, [s.MODEL_SHORT[k] for k in s.MODELS])
left.get_yticklabels()[0].set_color(s.INK)
left.set_xticks([])
left.set_title("All test stands, by model", fontsize=s.TEXT_SIZE + 1, color=s.INK, pad=10)
s.axes_style(left, grid=None, spines=("left",))

# right: the network by the register's main species, a swatch before each name
rows = np.arange(len(s.SPECIES))[::-1]
s.bars(right, rows, by_species, s.MODEL_COLORS["network"], thickness=0.58)
s.value_labels(right, rows, by_species, texts=[f"{v:.0f} %" for v in by_species])
right.set_xlim(0, 115)
right.set_ylim(-0.6, len(s.SPECIES) - 0.4)
right.set_yticks(rows, [s.SPECIES_NAMES[k] for k in s.SPECIES])
right.tick_params(axis="y", pad=24)
for y, species in zip(rows, s.SPECIES):
    right.scatter([-0.045], [y], s=80, marker="s", color=s.SPECIES_COLORS[species], clip_on=False, zorder=3,
                  transform=right.get_yaxis_transform())
right.set_xticks([])
right.set_title("Neural network, by main species", fontsize=s.TEXT_SIZE + 1, color=s.INK, pad=10)
s.axes_style(right, grid=None, spines=("left",))

s.title(fig, f"The network names the register's main species for {accuracy['network']:.1f} % of stands",
        f"Share of test stands whose largest predicted species is the register's largest; "
        f"{s.thousands(unique.sum())} stands with one largest register share.")
stands = ", ".join(f"{s.SPECIES_NAMES[k].lower()} {s.thousands(n)}" for k, n in zip(s.SPECIES, counts))
s.note(fig, f"Main species: the species with the largest register share. Stands by main species: {stands}. "
            "The average composition always names birch, the most common main species, so its figure is the share of birch stands.")
# names centred on their bars (the default baseline centring sits a little low)
for label in left.get_yticklabels() + right.get_yticklabels():
    label.set_verticalalignment("center")
s.save(fig, "main_species_accuracy")
