#!/usr/bin/env python3
"""Per-stand feature tables for the gradient-boosting baselines, from the same inputs the network reads.

For every stand and each of the 24 ten-day windows (15 March to 9 November) the table holds the
mean over the stand's valid cells of the 10 bands and of NDVI, NDRE, NDMI and NBR (computed per
cell and date on reflectance clamped at zero), averaged over the dates of the window. That is the
Sentinel-2 part of Liis's EXP076 recipe on our data: her windows were 26 fixed dates and her
indices were computed per 10 m pixel; her lidar-height and soil features are not available here.
Her seasonal signature features follow, mapped to the nearest of our windows.

The further columns belong to our own baseline: per measurement the mean, spread and quantiles
over the stand's dates, the spread between the stand's cells, the within-cell 10 m spread, and a
few numbers about the stand's support (cells, coverage, valid dates).

    .venv/bin/python rocket/stand_features.py --set training --roster ROSTER --cache-root CACHE --cells-dir COVERAGE --out FOLDER

--set training gives the eligible fit and validation stands (with their role); the other sets are
the stand sets of rocket/final_eval.py and are built only in the final run.
Writes FOLDER/<set>.npz: stand_id, role, y, features (float32, NaN where a window has no valid date), names.
"""
from __future__ import annotations

import argparse
import datetime
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rocket"))
import final_eval  # noqa: E402
import train  # noqa: E402

BANDS = ("B02", "B03", "B04", "B08", "B05", "B06", "B07", "B8A", "B11", "B12")  # the first ten channels of the cache
INDICES = {"NDVI": ("B08", "B04"), "NDRE": ("B8A", "B05"), "NDMI": ("B08", "B11"), "NBR": ("B08", "B12")}
MEASUREMENTS = BANDS + tuple(INDICES)
WINDOWS = 24
# change this whenever a feature's definition changes: a model is applied only to tables of the version it was fitted on
FEATURES_VERSION = "2026-12-01.2"
FIRST_DAY = 74  # 15 March; window = (day of year - 74) // 10, as in train.py


def window_of(month, day):
    """Our window that holds this calendar day of 2025."""
    return (datetime.date(2025, month, day).timetuple().tm_yday - FIRST_DAY) // 10


# Liis's signature features (EXP076), Sentinel-2 part: means over (measurement, date) pairs and differences
# between two dates. KU_winter_index needs 20 February, before our first window, and is left out.
SIGNATURE_MEANS = {
    "HB_spring_index": [("NDVI", 5, 1), ("NDMI", 5, 1), ("NBR", 5, 1)],
    "HB_autumn_ndre": [("NDRE", 9, 28), ("NDRE", 10, 8), ("NDRE", 10, 18)],
    "KS_moisture_index": [("NDMI", 9, 28), ("NDRE", 9, 28), ("B11", 9, 28)],
    "KU_autumn_index": [("NDRE", 9, 28), ("NDVI", 10, 18), ("NDMI", 9, 28)],
    "LM_autumn_index": [("NDRE", 9, 28), ("NDVI", 9, 28), ("B08", 9, 28), ("B07", 9, 28)],
    "LV_july_index": [("B06", 7, 20), ("B07", 7, 20), ("B08", 7, 20), ("B8A", 7, 20)],
    "LV_july_swir_index": [("B11", 7, 20), ("B12", 7, 20)],
    "MA_spring_nir": [("B08", 5, 1), ("B8A", 5, 1), ("B06", 5, 1), ("NDVI", 5, 1)],
}
SIGNATURE_CHANGES = {
    "NDVI_change_spring": ("NDVI", (5, 21), (4, 11)), "NDVI_change_summer": ("NDVI", (7, 20), (5, 21)),
    "NDVI_change_autumn": ("NDVI", (10, 18), (9, 8)), "NDRE_change_autumn": ("NDRE", (10, 18), (9, 8)),
    "NDMI_change_autumn": ("NDMI", (10, 18), (9, 8)), "NBR_change_autumn": ("NBR", (10, 18), (9, 8)),
}


def feature_names():
    windows = [f"{m}_w{w:02d}" for m in MEASUREMENTS for w in range(WINDOWS)]
    liis = windows + list(SIGNATURE_MEANS) + list(SIGNATURE_CHANGES)
    own = ([f"{m}_{s}" for m in MEASUREMENTS for s in ("mean", "std", "min", "q10", "q50", "q90", "max")]
           + [f"{m}_between_cells" for m in MEASUREMENTS] + [f"{b}_within_cell_10m" for b in BANDS[:4]]
           + ["log_cells", "coverage_mean", "coverage_min", "valid_dates", "valid_cell_date_share"])
    return liis, own


def nanmean(values, dim):
    present = ~torch.isnan(values)
    total = torch.where(present, values, torch.zeros_like(values)).sum(dim)
    count = present.sum(dim)
    return torch.where(count > 0, total / count.clamp_min(1), torch.full_like(total, float("nan")))


def stand_features(data, index):
    """Feature rows of the stands `index` (one batch)."""
    x, mask, dates, _, inside = data.batch(index)        # x: [B, cells, dates, 14] reflectance (identity scaler), 0 where invalid
    valid = mask[..., None]
    bands = x[..., :10].clamp_min(0)
    band = {name: bands[..., i] for i, name in enumerate(BANDS)}
    indices = [(band[a] - band[b]) / (band[a] + band[b] + 1e-6) for a, b in INDICES.values()]
    values = torch.cat((bands, torch.stack(indices, -1)), -1)                       # [B, P, T, 14]
    cells_valid = mask.sum(1)                                                          # [B, T]
    date_valid = cells_valid > 0
    daily = (values * valid).sum(1) / cells_valid.clamp_min(1)[..., None]              # mean over the stand's valid cells
    daily = torch.where(date_valid[..., None], daily, torch.full_like(daily, float("nan")))
    window = torch.div(dates - FIRST_DAY, 10, rounding_mode="floor")                   # NaN for padded dates
    per_window = []
    for w in range(WINDOWS):
        chosen = (window == w) & date_valid
        per_window.append(nanmean(torch.where(chosen[..., None], daily, torch.full_like(daily, float("nan"))), 1))
    windows = torch.stack(per_window, 2)                                               # [B, 14, 24]: measurement, then window
    at = {(m, w): windows[:, i, w] for i, m in enumerate(MEASUREMENTS) for w in range(WINDOWS)}
    # a signature is missing when any of its parts is missing, so that it never changes meaning from stand to stand
    signatures = [torch.stack([at[(m, window_of(month, day))] for m, month, day in parts], 1).mean(1) for parts in SIGNATURE_MEANS.values()]
    changes = [at[(m, window_of(*late))] - at[(m, window_of(*early))] for m, late, early in SIGNATURE_CHANGES.values()]
    liis = torch.cat((windows.reshape(len(index), -1), torch.stack(signatures + changes, 1)), 1)

    quantiles = torch.nanquantile(daily, torch.tensor([0.1, 0.5, 0.9], device=daily.device, dtype=daily.dtype), dim=1)   # [3, B, 14]
    mean = nanmean(daily, 1)
    spread = nanmean((daily - mean[:, None]) ** 2, 1).sqrt()
    low = torch.where(date_valid[..., None], daily, torch.full_like(daily, float("inf"))).amin(1)
    high = torch.where(date_valid[..., None], daily, torch.full_like(daily, float("-inf"))).amax(1)
    over_dates = torch.stack((mean, spread, low, quantiles[0], quantiles[1], quantiles[2], high), 2).reshape(len(index), -1)
    # spread between the stand's cells on a date, averaged over the dates with at least two valid cells
    centred = (values - daily.nan_to_num()[:, None]) * valid
    between = ((centred ** 2).sum(1) / (cells_valid - 1).clamp_min(1)[..., None]).sqrt()
    between = nanmean(torch.where((cells_valid > 1)[..., None], between, torch.full_like(between, float("nan"))), 1)
    observations = mask.sum((1, 2)).clamp_min(1)
    within = (x[..., 10:14] * valid).sum((1, 2)) / observations[:, None]              # the 10 m spread inside a cell
    present = mask.any(2)
    cells = present.sum(1).clamp_min(1)
    if inside is None:
        coverage_mean = coverage_min = torch.full((len(index),), float("nan"), device=x.device)
    else:
        coverage_mean = (inside * present).sum(1) / cells
        coverage_min = torch.where(present, inside, torch.ones_like(inside)).amin(1)
    support = torch.stack((torch.log(cells.float()), coverage_mean, coverage_min, date_valid.sum(1).float(),
                           observations.float() / (cells * date_valid.sum(1).clamp_min(1))), 1)
    own = torch.cat((over_dates, between, within, support), 1)
    return torch.cat((liis, own), 1).float().cpu().numpy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", required=True, choices=("training",) + final_eval.SETS)
    parser.add_argument("--roster", required=True)
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--cells-dir", required=True, help="folder with the coverage tables cells_<tile>.parquet")
    parser.add_argument("--benchmark-ids")
    parser.add_argument("--held-out-ids")
    parser.add_argument("--rehearsal", action="store_true", help="as in final_eval.py: halves of validation stand in for the reserved sets")
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch", type=int, default=256)
    own = parser.parse_args(argv)
    target = Path(own.out) / f"{own.set}.npz"
    if target.exists():
        raise SystemExit(f"{target} exists; a feature table is built once")
    # the same order as rocket/final_eval.py: the table holds the stands' labels. --out is <ensemble>/final/features there.
    evaluation = Path(own.out).parent
    if own.set == "calibration" and not own.rehearsal and not final_eval.gate_passed(evaluation):
        raise SystemExit(f"The calibration stands are read only after the validation gate has passed ({evaluation / 'gate.json'})")
    if own.set not in ("training", "validation", "calibration") and not (evaluation / "calibration.json").exists():
        raise SystemExit(f"The {own.set} stands are read only after the correction is frozen ({evaluation / 'calibration.json'})")
    args = train.parse_args(["--roster", own.roster, "--cache-root", own.cache_root, "--run-dir", own.out])
    roster, sources, _ = train.load_roster(args)
    if own.set == "training":
        selected, _ = train.select_stands(roster, args)
    else:
        selected = final_eval.stand_set(roster, own.set, args, own)
    folder = train.cache_folder(args, selected, sources)
    if not (folder / "cache.json").exists():
        train.log(f"{own.set}: building the cache of {len(selected):,} stands in {folder}")
        train.build_cache(selected, folder)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = train.StandData(folder, selected, device, compact=True)
    data.load_inside(own.cells_dir, "coverage")
    data.use_scaler({"mean": [0.0] * 14, "scale": [1.0] * 14, "clip": 1e9})          # raw reflectance
    order = np.argsort(data.count_numpy, kind="stable")
    rows = np.zeros((len(data), sum(len(n) for n in feature_names())), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(order), own.batch):
            index = order[start:start + own.batch]
            rows[index] = stand_features(data, index)
    liis, more = feature_names()
    out = Path(own.out)
    out.mkdir(parents=True, exist_ok=True)
    final_eval.save_npz(target, stand_id=data.ids, role=np.asarray(data.kept["role"].astype(str).to_numpy(), dtype=str),
                        y=data.y_numpy, cells=data.count_numpy, features=rows, names=np.array(liis + more), liis_columns=len(liis),
                        features_version=np.array(FEATURES_VERSION))
    train.log(f"{own.set}: {len(data):,} stands x {rows.shape[1]} features ({len(liis)} of the Liis recipe); "
              f"{100 * np.isnan(rows[:, :len(liis)]).mean():.1f} % of its values missing; written to {out / (own.set + '.npz')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
