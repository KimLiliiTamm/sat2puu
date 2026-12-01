#!/usr/bin/env python3
"""Write small synthetic tile folders in the same layout as the packed Rocket shards.

Used to test check_tiles.py and train.py without real data (locally, or on Rocket before
the real tiles are ready). The spectra carry a weak species signal so a working training
loop beats the prior. Never mix these folders with real data.

    .venv/bin/python rocket/fake_tiles.py --out /tmp/fake_tiles --tiles 2 --stands 300
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SPECIES = ("MA", "KS", "KU", "LV", "LM", "HB", "OTHER")


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_tile(folder, tile_index, stands, max_cells, slots, shard_size, rng):
    (folder / "data").mkdir(parents=True)
    signature = np.random.default_rng(99).normal(0, 0.03, size=(7, 18)).astype(np.float32)
    signature[:, 14:] = 0  # finite-fraction channels carry no signal
    doy = np.sort(rng.choice(np.arange(75, 314), size=slots, replace=False)).astype(np.float32)
    calendar = pd.DataFrame({"scene_id": [f"FAKE_{tile_index}_{k:02d}" for k in range(slots)],
                             "datetime": pd.to_datetime("2025-01-01") + pd.to_timedelta(doy - 1, unit="D"),
                             "doy": doy, "window": np.minimum((doy - 74) // 10, 23).astype(int),
                             "rank": np.where(np.arange(slots) % 3 == 0, 2, 1), "path": "", "sha256": ""})
    calendar.to_csv(folder / "scene_calendar.csv", index=False)

    shares = rng.dirichlet(np.full(7, 0.4), size=stands)
    shares[: stands // 10] = np.eye(7)[rng.integers(0, 7, stands // 10)]  # some pure stands
    shares = np.round(shares, 2)
    shares[:, -1] = 1 - shares[:, :-1].sum(axis=1)
    shares = np.clip(shares, 0, None)
    shares /= shares.sum(axis=1, keepdims=True)
    cells = np.sort(rng.integers(1, max_cells + 1, stands))  # sorted by cell count like the real tiles
    stage = rng.choice(["L", "K", "V", "Y", "N", "A"], p=[.3, .25, .2, .07, .15, .03], size=stands)
    holdout_blocked = rng.random(stands) < 0.05
    exp038 = rng.random(stands) < 0.01
    in_test_cells = rng.random(stands) < 0.10

    rows = []
    inside_flags, coverage = {}, {}
    for shard_number, start in enumerate(range(0, stands, shard_size)):
        members = np.arange(start, min(start + shard_size, stands))
        p = int(cells[members].max())
        x = np.full((len(members), p, slots, 18), np.nan, dtype=np.float32)
        mask = np.zeros((len(members), p, slots), dtype=bool)
        for row, stand in enumerate(members):
            c = int(cells[stand])
            clear = rng.random((c, slots)) < 0.6
            if stand % 97 == 5:
                clear[:] = False  # a few stands without any valid observation
            spectrum = 0.08 + shares[stand] @ signature
            # cells not wholly inside the polygon (edge cells) are partly the neighbouring stand
            inside_flags[stand] = rng.random(c) < 0.5
            coverage[stand] = np.where(inside_flags[stand], 1.0, rng.uniform(0.3, 0.95, c))
            neighbour = 0.08 + shares[(stand + 1) % stands] @ signature
            cell_spectrum = coverage[stand][:, None] * spectrum + (1 - coverage[stand][:, None]) * neighbour
            values = cell_spectrum[:, None, :] + rng.normal(0, 0.02, size=(c, slots, 18)).astype(np.float32)
            values[..., 10:14] = np.abs(values[..., 10:14]) * 0.2
            values[..., 14:] = 1.0
            x[row, :c][clear] = values[clear]
            mask[row, :c] = clear
        name = f"shard_{shard_number:03d}"
        np.save(folder / "data" / f"{name}_x.npy", x)
        np.save(folder / "data" / f"{name}_mask.npy", mask)
        np.save(folder / "data" / f"{name}_dates.npy", np.broadcast_to(doy, (len(members), slots)).astype(np.float32))
        for row, stand in enumerate(members):
            # Column names and kinds mirror the packed rosters: string stand_id, a `role` that is
            # still `unassigned`, empty group_id, Liis-protection flags and in_test_cells.
            rows.append({"stand_id": str(1_000_000 * (tile_index + 1) + stand), "tile": folder.name,
                         "optical_shard": name, "optical_row": row,
                         "optical_cell_count": int(cells[stand]), "growth_stage": stage[stand],
                         "role": "unassigned", "group_id": None,
                         "liis_holdout_blocked": bool(holdout_blocked[stand]),
                         "liis_EXP038_test_id": bool(exp038[stand]), "in_test_cells": bool(in_test_cells[stand])})
    roster = pd.DataFrame(rows)
    roster["stand_id"] = roster["stand_id"].astype("string")
    roster["growth_stage"] = roster["growth_stage"].astype("string")
    for k, species in enumerate(SPECIES):
        roster[f"share_{species}"] = shares[:, k]
    roster.to_parquet(folder / "pilot_roster.parquet", index=False)
    # cell table like data/reference/cells_<tile>.parquet: a stand's rows are in its packed cell order
    order = list(range(stands))[::-1]
    reference = folder.parent / "reference"
    reference.mkdir(exist_ok=True)
    pd.DataFrame({"stand_id": np.concatenate([np.full(int(cells[s]), 1_000_000 * (tile_index + 1) + s) for s in order]),
                  "full_inside": np.concatenate([inside_flags[s] for s in order]),
                  "coverage": np.concatenate([coverage[s] for s in order])}).to_parquet(
        reference / f"cells_{folder.name}.parquet", index=False)
    (folder / "pilot_info.json").write_text(json.dumps({"synthetic": True, "stands": stands}), encoding="utf-8")
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.name != "checksums.json")
    checksums = {str(p.relative_to(folder)).replace("\\", "/"): sha256_file(p) for p in files}
    (folder / "checksums.json").write_text(json.dumps(checksums, indent=2), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="new folder to create")
    parser.add_argument("--tiles", type=int, default=2)
    parser.add_argument("--stands", type=int, default=300, help="stands per tile")
    parser.add_argument("--max-cells", type=int, default=24)
    parser.add_argument("--shard-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; give a new folder")
    rng = np.random.default_rng(args.seed)
    for t in range(args.tiles):
        slots = 20 + 6 * t  # different number of date slots per tile, like the real data
        write_tile(out / f"FAKE{t:02d}", t, args.stands, args.max_cells, slots, args.shard_size, rng)
    write_national_roster(out, rng)
    print(f"Wrote {args.tiles} synthetic tile(s) and training_roster.parquet to {out}")
    return 0


def write_national_roster(out, rng):
    """A synthetic training_roster.parquet shaped like the national split's (roles by whole group)."""
    roster = pd.concat([pd.read_parquet(p) for p in sorted(out.glob("FAKE*/pilot_roster.parquet"))], ignore_index=True)
    roster = roster.drop(columns=["role", "group_id"])
    number = roster["stand_id"].astype(int)
    roster["group_id"] = ("splitgroup_" + (number // 2).astype(str)).astype("string")
    quarantined = rng.random(len(roster)) < 0.02
    roster.loc[quarantined, [f"share_{s}" for s in SPECIES]] = np.nan
    roster["label_quarantined"] = quarantined
    roster["target_status"] = np.where(quarantined, "quarantined", "usable")
    roster["fit_validation_blocked"] = roster["liis_holdout_blocked"] | roster["liis_EXP038_test_id"]
    roster["eligible"] = (roster["growth_stage"].isin(list("LKVY")).astype(bool) & ~quarantined
                          & ~roster["fit_validation_blocked"])
    has_eligible = roster.groupby("group_id")["eligible"].transform("any")
    blocked_group = roster.groupby("group_id")["fit_validation_blocked"].transform("any")
    digest = roster["group_id"].map(lambda g: int(hashlib.sha256(f"42|{g}".encode()).hexdigest()[:8], 16) % 10)
    roles = np.select([digest == 0, digest == 1, digest == 2], ["test", "calibration", "validation"], "fit")
    roster["role"] = np.where(has_eligible & ~blocked_group, roles, "unassigned")
    roster["eligible"] = roster["eligible"] & roster["role"].ne("unassigned")
    for column, suffix in (("x_path", "x"), ("mask_path", "mask"), ("dates_path", "dates")):
        roster[column] = [str((out / t / "data" / f"{s}_{suffix}.npy").resolve())
                          for t, s in zip(roster["tile"], roster["optical_shard"])]
    roster.to_parquet(out / "training_roster.parquet", index=False)


if __name__ == "__main__":
    sys.exit(main())
