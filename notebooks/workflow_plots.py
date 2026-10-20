"""Small plotting helpers for the visible data-to-model learning notebook.

All data are passed by the caller. This module does not read files, request
network data, fit models, or choose features/splits/examples. The notebook keeps
those steps visible. Figures are shown inline and then closed; returned tables
make the plotted counts and values inspectable.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle


SPECIES_NAMES = {
    "MA": "Scots pine", "KS": "Birch", "KU": "Norway spruce",
    "LV": "Grey alder", "LM": "Black alder", "HB": "Aspen",
    "OTHER": "Other species",
}
SPECIES_TICK_LABELS = {
    "MA": "Scots\npine", "KS": "Birch", "KU": "Norway\nspruce",
    "LV": "Grey\nalder", "LM": "Black\nalder", "HB": "Aspen",
    "OTHER": "Other\nspecies",
}
SPECIES_COLORS = {
    "MA": "#315b92", "KS": "#bb7a22", "KU": "#727c32",
    "LV": "#7f8c8d", "LM": "#338477", "HB": "#8a659c",
    "OTHER": "#956550",
}
TRAIN_COLOR = "#315b92"
VALIDATION_COLOR = "#bb7a22"
PURGED_COLOR = "#a7a7a7"
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def _style(axes):
    for ax in np.asarray(axes, dtype=object).ravel():
        ax.set_facecolor("white")
        ax.tick_params(colors="#303030")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#b8b8b8")
        ax.set_axisbelow(True)


def _finish(fig):
    fig.set_facecolor("white")
    plt.show()
    plt.close(fig)


def _names(species):
    return [SPECIES_NAMES.get(code, code) for code in species]


def show_targets(stands, species):
    """Plot composition-argmax counts, including species with zero support.

    ``stands`` has one row per stand and ``share_CODE`` columns. Ties follow
    the caller's species order, matching NumPy argmax. This summarizes stand
    targets; the counts are not pixel labels or a pure-stand classification.
    Returns the seven-row count table (or the caller's bounded species list).
    """
    species = list(species)
    shares = stands[["share_" + code for code in species]]
    if shares.empty:
        raise ValueError("Pass at least one stand")
    dominant = np.asarray(species)[shares.to_numpy().argmax(axis=1)]
    counts = pd.Series(dominant).value_counts().reindex(species, fill_value=0)
    table = pd.DataFrame({"species": species, "name": _names(species),
                          "stands": counts.to_numpy()})
    fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
    bars = ax.bar([SPECIES_TICK_LABELS.get(code, code) for code in species], table.stands,
                  color=[SPECIES_COLORS.get(code, "#777777") for code in species])
    ax.bar_label(bars, padding=3, fontsize=10)
    ax.set(ylabel="Stands", title=f"Recorded composition: largest species share · {len(stands):,} stands")
    ax.tick_params(axis="x", labelrotation=0, labelsize=11)
    ax.margins(y=.14)
    ax.grid(axis="y", color="#e7e7e7", linewidth=.6)
    _style([ax])
    _finish(fig)
    return table


def show_quality(observations, year):
    """Compare monthly stand support from passed scene-summary rows.

    Required columns: id, year, month, valid_cells. Each bar counts unique
    stands, not scenes. No-scene months are left missing rather than plotted
    as measured zero. A stand with any valid scene has >=1 valid cell in that
    month; this count is not a cloud-free fraction or full model support rule.
    Returns twelve rows; absent months have nullable counts.
    """
    rows = observations.loc[observations.year.eq(year)]
    any_scene = rows.groupby("month").id.nunique()
    valid_scene = rows.loc[rows.valid_cells.ge(1)].groupby("month").id.nunique()
    table = pd.DataFrame(index=pd.Index(range(1, 13), name="month"))
    table["scene_stands"] = any_scene.reindex(table.index).astype("Int64")
    table["valid_stands"] = valid_scene.reindex(table.index).astype("Int64")
    measured = table.scene_stands.notna()
    table.loc[measured & table.valid_stands.isna(), "valid_stands"] = 0
    table["status"] = np.where(measured, "retained scenes", "no retained scenes")
    fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
    x = table.index.to_numpy()[measured]
    ax.bar(x - .19, table.loc[measured, "scene_stands"].to_numpy(dtype=float),
           width=.38, color="#becbdc", label="Any retained scene")
    ax.bar(x + .19, table.loc[measured, "valid_stands"].to_numpy(dtype=float),
           width=.38, color=TRAIN_COLOR, label="At least one valid cell")
    for month in table.index[~measured]:
        ax.text(month, .03, "No scenes", rotation=90, ha="center", va="bottom",
                transform=ax.get_xaxis_transform(), color="#777777", fontsize=9)
    ax.set(xticks=range(1, 13), xticklabels=MONTHS, xlim=(.4, 12.6),
           ylabel="Unique stands", title=f"Monthly observation support · {year}")
    ax.margins(y=.22)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", color="#e7e7e7", linewidth=.6)
    _style([ax])
    _finish(fig)
    return table.reset_index()


def show_split(stands, train_ids, validation_ids, purged_ids, validation_bbox):
    """Show the caller's frozen split on EPSG:3301 coordinates.

    ``stands`` is indexed by stand id with x/y in metres. ``validation_bbox``
    is xmin,ymin,xmax,ymax in metres. The rounded outline shows its 5 km
    buffer for orientation; this function does not calculate membership.
    Returns the three plotted support counts.
    """
    groups = [("Training", list(train_ids), TRAIN_COLOR),
              ("Validation", list(validation_ids), VALIDATION_COLOR),
              ("Purged", list(purged_ids), PURGED_COLOR)]
    fig, ax = plt.subplots(figsize=(7.8, 6), layout="constrained")
    for label, ids, color in groups:
        selected = stands.loc[ids]
        ax.scatter(selected.x / 1000, selected.y / 1000, s=15, alpha=.7,
                   color=color, edgecolors="none", label=f"{label}: {len(selected):,}")
    xmin, ymin, xmax, ymax = np.asarray(validation_bbox, dtype=float) / 1000
    ax.add_patch(Rectangle((xmin, ymin), xmax - xmin, ymax - ymin,
                           facecolor="none", edgecolor=VALIDATION_COLOR,
                           linewidth=1.4, label="Validation region bbox"))
    ax.add_patch(FancyBboxPatch((xmin - 5, ymin - 5), xmax - xmin + 10,
                               ymax - ymin + 10,
                               boxstyle="round,pad=0,rounding_size=5",
                               facecolor="none", edgecolor="#666666",
                               linestyle="--", linewidth=1, label="5 km buffer"))
    ax.set(xlabel="Easting (km) · EPSG:3301", ylabel="Northing (km) · EPSG:3301",
           title="Geographic development split")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(color="#ededed", linewidth=.6)
    _style([ax])
    _finish(fig)
    return pd.DataFrame({"partition": [g[0] for g in groups],
                         "stands": [len(g[1]) for g in groups]})


def show_examples(stands, predictions, example_ids, species):
    """Plot up to four caller-chosen recorded/predicted compositions.

    Both frames are indexed by stand id. Recorded columns are share_CODE;
    prediction columns are CODE, with proportions on a 0..1 scale. Examples
    are selected visibly by the caller, not by prediction quality. Bars are
    point predictions and recorded stand targets, with no confidence meaning.
    Returns at most 28 rows of exactly the plotted percentage values.
    """
    example_ids, species = list(example_ids), list(species)
    if not 1 <= len(example_ids) <= 4:
        raise ValueError("Pass one to four fixed example IDs")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    colors = [SPECIES_COLORS.get(code, "#777777") for code in species]
    records = []
    x = np.arange(len(species))
    for ax, stand_id in zip(axes.ravel(), example_ids):
        stand = stands.loc[stand_id]
        recorded = stand[["share_" + code for code in species]].to_numpy(dtype=float)
        predicted = predictions.loc[stand_id, species].to_numpy(dtype=float)
        ax.bar(x - .2, recorded * 100, width=.38, color=colors, alpha=.85)
        ax.bar(x + .2, predicted * 100, width=.38, facecolor="white",
               edgecolor=colors, linewidth=1.6)
        dominant = int(recorded.argmax())
        ax.set(xticks=x, xticklabels=[SPECIES_TICK_LABELS.get(code, code) for code in species], ylim=(0, 100),
               yticks=[0, 25, 50, 75, 100], ylabel="Stand composition (%)",
               title=f"{stand_id} · {stand.region}\nRecorded main share: "
                     f"{SPECIES_NAMES.get(species[dominant], species[dominant])} {recorded[dominant]:.0%}")
        ax.tick_params(axis="x", labelrotation=0, labelsize=10)
        ax.grid(axis="y", color="#e7e7e7", linewidth=.6)
        records.extend({"id": stand_id, "species": code,
                        "recorded_percent": float(actual * 100),
                        "predicted_percent": float(estimate * 100)}
                       for code, actual, estimate in zip(species, recorded, predicted))
    for ax in axes.ravel()[len(example_ids):]:
        ax.set_visible(False)
    fig.legend(handles=[Patch(facecolor="#777777", label="Recorded"),
                        Patch(facecolor="white", edgecolor="#777777", label="Predicted")],
               loc="outside upper center", ncol=2, frameon=False)
    _style(axes)
    _finish(fig)
    return pd.DataFrame(records)
