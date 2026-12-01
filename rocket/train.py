#!/usr/bin/env python3
"""Train one mean48-style component on Rocket from the packed optical shards.

Shards (written by the packing job):

    <shard>_x.npy      float32 [N, P, T, 18], reflectance, NaN where invalid/padded
    <shard>_mask.npy   bool    [N, P, T]
    <shard>_dates.npy  float32 [N, T], day of year

The national training roster (--roster) has one row per stand with stand_id, group_id, tile,
role (fit/validation/calibration/test/unassigned), eligible, share_MA ... share_OTHER (0-1),
optical_row, optical_cell_count and x_path/mask_path/dates_path. Always eligible AND role:
  * a normal run uses eligible fit rows for fitting and eligible validation rows for selection;
  * a technical run (--technical-split) uses only eligible fit rows, split 90/10 by group into
    technical fit/validation; it is marked technical_only and is not a result.
Calibration, test and unassigned rows are never loaded, and a group spanning two roles stops the
run. Per-tile pilot rosters (--tiles-root without --roster) have no roles and are accepted only
with --allow-pilot-roster, for synthetic test data.

Recipe (Osvald, 30 Nov 2026): AdamW lr 1e-3 constant, weight decay 1e-3, grad clip 1.0, batch
128 stands, float32. Loss per stand = composition + 0.25*class_balance*dominant + 0.1*purity,
class_balance = sqrt(median/count) of the fit-set (tie-split) dominant classes, clipped to
[0.5, 3], then scaled so its mean over the fit stands is 1 (as in the archived trainer).
Validation every epoch; objective = half-L1 (fraction) + 0.1*(1 - fixed-7 macro-F1 of the
dominant head); best-validation checkpoint kept, early stopping with patience.

The scaler is fitted here: per-channel mean/std over mask=True observations of the fit stands,
each valid cell-date observation weighted equally, scale 1 for constant channels; scaled values
are clipped to +-8 (archive). It is saved in every checkpoint together with the channel order.

Data path: the first run on a set of stands reads their cells from the shards once and writes a
training cache (flat float16 arrays per tile; --cache-root, or --prepare-only on a CPU job).
Every run then loads the cache onto the GPU and cuts batches there by one gather. Optional,
all off by default: --bucket-batches (stands of similar size share a batch, about 3.5x less
padding), --lr-schedule cosine, --ema-decay (a running average of the weights, validated
alongside the trained weights).

Run from the repository root, e.g.

    .venv/bin/python rocket/train.py --roster /path/to/training_roster.parquet --tiles 34VEL \
        --technical-split --run-dir /path/to/runs/2026-12-01_test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS; set before torch

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sat2puu.model import (FEATURE_NAMES, LIVE_FEATURES, SPECIES, OpticalCompositionModel,  # noqa: E402
                           multitask_loss, targets_from_composition, validate_inputs)

SHARE_COLUMNS = [f"share_{s}" for s in SPECIES]
TRAIN_ROLES = ("fit", "validation")
HELD_ROLES = ("calibration", "test")
CHECKPOINT_FORMAT = "sat2puu-rocket-train-v2"


# ----------------------------------------------------------------------------- small helpers

def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(message):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def append_jsonl(path, value):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, default=str) + "\n")


def sha256_file(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            hasher.update(chunk)
    return hasher.hexdigest()


def stable_bucket(stand_id, buckets=10):
    """Same bucket for the same ID on every machine and every run."""
    return int.from_bytes(hashlib.sha256(str(stand_id).encode()).digest()[:8], "big") % buckets


def code_version():
    version_file = ROOT / "VERSION"
    if version_file.exists():
        return version_file.read_text(encoding="utf-8").strip()
    try:
        import subprocess
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001 - version is informative only
        return "unknown"


def peak_rss_gib():
    try:
        import resource
    except ImportError:  # Windows
        return None
    kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return kib / 2 ** 20


# ----------------------------------------------------------------------------- roster selection

PATH_COLUMNS = ("x_path", "mask_path", "dates_path")
OPTICAL_COLUMNS = ["tile", "optical_shard", "optical_row", "optical_cell_count"]


def tile_folders(root, tiles):
    """Per-tile mode only: the tile folders under --tiles-root."""
    root = Path(root)
    if tiles == "all":
        found = sorted(p.name for p in root.iterdir() if (p / "checksums.json").exists())
    else:
        found = [t.strip() for t in tiles.split(",") if t.strip()]
    if not found:
        raise SystemExit(f"No tiles selected under {root}")
    for tile in found:
        if not (root / tile / "data").is_dir():
            raise SystemExit(f"Tile folder without data/: {root / tile}")
    return found


def load_roster(args):
    """Return (roster, sources, tiles). Every row gets absolute x/mask/dates paths."""
    if args.roster:
        roster_path = Path(args.roster)
        roster = pd.read_parquet(roster_path)
        sources = {"roster": str(roster_path), "roster_sha256": sha256_file(roster_path)}
        if "tile" not in roster.columns:
            raise SystemExit("--roster needs a `tile` column")
        roster["tile"] = roster["tile"].astype(str)
        if args.tiles != "all":
            wanted = [t.strip() for t in args.tiles.split(",") if t.strip()]
            unknown = sorted(set(wanted) - set(roster["tile"]))
            if unknown:
                raise SystemExit(f"Tiles not in the roster: {unknown}")
            roster = roster[roster["tile"].isin(wanted)].copy()
        if all(c in roster.columns for c in PATH_COLUMNS):
            # Relative paths are read against --data-root, else the folder above the roster's folder
            # (a package keeps its roster in provenance/ next to optical/).
            base = Path(args.data_root) if args.data_root else roster_path.resolve().parent.parent
            for column in PATH_COLUMNS:
                roster[column] = [p if Path(p).is_absolute() else str(base / p) for p in roster[column].astype(str)]
            sources["paths"] = "from roster columns x_path/mask_path/dates_path"
        elif args.tiles_root:
            for column, suffix in zip(PATH_COLUMNS, ("x", "mask", "dates")):
                roster[column] = [str(Path(args.tiles_root) / t / "data" / f"{s}_{suffix}.npy")
                                  for t, s in zip(roster["tile"], roster["optical_shard"].astype(str))]
            sources["paths"] = f"built from --tiles-root {args.tiles_root}"
        else:
            raise SystemExit("The roster has no x_path/mask_path/dates_path columns; pass --tiles-root")
    else:
        if not args.tiles_root:
            raise SystemExit("Pass --roster (the national training roster), or --tiles-root for per-tile rosters")
        parts, sources = [], {"per_tile_rosters": {}}
        for tile in tile_folders(args.tiles_root, args.tiles):
            path = Path(args.tiles_root) / tile / "pilot_roster.parquet"
            part = pd.read_parquet(path)
            part["tile"] = tile
            parts.append(part)
            sources["per_tile_rosters"][tile] = sha256_file(path)
        roster = pd.concat(parts, ignore_index=True)
        for column, suffix in zip(PATH_COLUMNS, ("x", "mask", "dates")):
            roster[column] = [str(Path(args.tiles_root) / t / "data" / f"{s}_{suffix}.npy")
                              for t, s in zip(roster["tile"], roster["optical_shard"].astype(str))]
    required = ["stand_id", *OPTICAL_COLUMNS, *SHARE_COLUMNS]
    missing = [c for c in required if c not in roster.columns]
    if missing:
        raise SystemExit(f"Roster lacks columns {missing}. Columns present: {list(roster.columns)}")
    tiles = sorted(roster["tile"].astype(str).unique())
    if not tiles:
        raise SystemExit("No roster rows for the selected tiles")
    return roster.reset_index(drop=True), sources, tiles


def flag_series(column):
    """Boolean flags; a missing value counts as set."""
    if column.dtype == bool or str(column.dtype) == "boolean":
        return column.astype("boolean").fillna(True)
    text = column.astype(str).str.strip().str.lower()
    return ~text.isin(["", "0", "false", "none", "nan", "<na>"])


def select_stands(roster, args):
    """Return the rows to load (role fit or validation) and a ledger of what each rule removed.

    With assigned roles: only eligible rows are used, calibration/test/unassigned rows are never
    loaded. A technical run (--technical-split) uses only the eligible `fit` rows and splits them
    90/10 by group into technical fit/validation, so the real validation set stays unused too.
    """
    ledger = {"roster_rows": int(len(roster))}
    keep = pd.Series(True, index=roster.index)

    def drop(rule, condition):
        condition = condition.fillna(True) & keep
        ledger[rule] = int(condition.sum())
        return keep & ~condition

    roles = roster["role"].astype(str) if "role" in roster.columns else None
    has_role = roles is not None and roles.ne("unassigned").any()
    ledger["roles_in_roster"] = "assigned" if has_role else ("all_unassigned" if roles is not None else "absent")
    eligible_column = args.eligible_column
    if eligible_column == "auto":
        eligible_column = next((c for c in ("eligible", "primary_eligible") if c in roster.columns), None)
    elif eligible_column.lower() == "none":
        eligible_column = None
    elif eligible_column not in roster.columns:
        raise SystemExit(f"Eligibility column `{eligible_column}` not found. Columns: {list(roster.columns)}")
    ledger["eligible_column"] = eligible_column

    if has_role:
        unknown = sorted(set(roles) - {*TRAIN_ROLES, *HELD_ROLES, "unassigned"})
        if unknown:
            raise SystemExit(f"Unknown roles in roster: {unknown}")
        if eligible_column is None:
            raise SystemExit("A roster with roles needs an eligibility column (e.g. `eligible`); role alone is not "
                             "a training filter")
        if "group_id" in roster.columns:
            # Checked on the whole roster: a physical group must never span two roles.
            assigned = roster[roles.ne("unassigned") & roster["group_id"].notna()]
            spanning = assigned.groupby("group_id")["role"].nunique()
            if (spanning > 1).any():
                raise SystemExit(f"{int((spanning > 1).sum())} group(s) have stands in more than one role, "
                                 f"e.g. group {spanning[spanning > 1].index[0]!r}; refusing to train")
        keep = drop("role_calibration_or_test_never_loaded", roles.isin(HELD_ROLES))
        keep = drop("role_unassigned_never_loaded", roles.eq("unassigned"))
        if args.technical_split:
            keep = drop("role_validation_unused_in_technical_run", roles.eq("validation"))
    else:
        if not args.technical_split:
            raise SystemExit("The roster has no assigned roles (no `role` column, or every role is `unassigned`). "
                             "Pass the national training roster with --roster.")
        if not args.allow_pilot_roster:
            raise SystemExit("Technical runs on rosters without roles could use stands that the national split "
                             "reserves for calibration/test. Use --roster with the national training roster "
                             "(eligible fit rows), or --allow-pilot-roster for synthetic test data only.")
    if eligible_column is not None:
        keep = drop(f"not_{eligible_column}", ~flag_series(roster[eligible_column]).astype(bool))
    if "fit_validation_blocked" in roster.columns:
        keep = drop("fit_validation_blocked", flag_series(roster["fit_validation_blocked"]))
    if "target_status" in roster.columns:
        status = roster["target_status"].astype(str).str.lower()
        keep = drop("target_status_missing_quarantined_or_out_of_scope",
                    status.isin(["missing", "quarantined", "out_of_scope"]))
    if args.stage_column.lower() != "none":
        if args.stage_column in roster.columns:
            allowed = [s.strip() for s in args.allowed_stages.split(",") if s.strip()]
            keep = drop("stage_not_allowed", ~roster[args.stage_column].astype(str).isin(allowed))
        elif eligible_column is None:
            raise SystemExit(f"Stage column `{args.stage_column}` not found and no eligibility column. "
                             f"Columns: {list(roster.columns)}")
        else:
            ledger["stage_check"] = f"`{args.stage_column}` absent; covered by `{eligible_column}`"
    if args.protected_column and args.protected_column.lower() != "none":
        names = [c.strip() for c in args.protected_column.split(",") if c.strip()]
        absent = [c for c in names if c not in roster.columns]
        if absent:
            raise SystemExit(f"Protected column(s) {absent} not found. Columns: {list(roster.columns)}")
        for name in names:  # a stand is left out if any flag is set
            keep = drop(f"protected:{name}", flag_series(roster[name]))
    elif not has_role:
        raise SystemExit("A technical run on a roster without roles must leave protected stands out: pass "
                         "--protected-column with one or more comma-separated flag columns (or `none` for "
                         "synthetic data without protected stands).")
    if args.exclude_ids:
        excluded = {line.strip() for line in Path(args.exclude_ids).read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.startswith("#")}
        keep = drop("in_exclude_ids_file", roster["stand_id"].astype(str).isin(excluded))

    shares = roster[SHARE_COLUMNS].to_numpy(dtype=np.float64)
    total = shares.sum(axis=1)
    bad = ~np.isfinite(shares).all(axis=1) | (shares < 0).any(axis=1) | (np.abs(total - 1) > 1e-3)
    if has_role and (bad & keep.to_numpy()).any():
        raise SystemExit(f"{int((bad & keep.to_numpy()).sum())} eligible selected rows have invalid or NaN shares; "
                         "they should not be eligible")
    keep = drop("invalid_shares", pd.Series(bad, index=roster.index))

    selected = roster[keep].copy()
    if selected["stand_id"].duplicated().any():
        raise SystemExit("A stand_id appears twice among the selected rows")
    if args.technical_split:
        # Split by group where a group_id exists, otherwise by stand, so a group never spans both.
        key = "stand:" + selected["stand_id"].astype(str)
        if "group_id" in selected.columns:
            group = selected["group_id"]
            key = pd.Series(np.where(group.notna(), "group:" + group.astype(str), key), index=selected.index)
        bucket = key.map(stable_bucket)
        if has_role:
            assert set(selected["role"].astype(str)) <= {"fit"}, "technical runs use only fit rows"
            selected["source_role"] = selected["role"].astype(str)
        selected["role"] = np.where(bucket < round(10 * args.technical_validation_fraction), "validation", "fit")
    if "group_id" in selected.columns:
        roles_per_group = selected[selected["group_id"].notna()].groupby("group_id")["role"].nunique()
        if (roles_per_group > 1).any():
            raise SystemExit(f"{int((roles_per_group > 1).sum())} groups have stands in both fit and validation")
    if args.max_stands:
        selected = selected.sample(n=min(args.max_stands, len(selected)), random_state=args.seed)
    assert set(selected["role"]) <= set(TRAIN_ROLES), "only fit/validation rows may be loaded"
    ledger["selected_before_optical_check"] = int(len(selected))
    return selected.reset_index(drop=True), ledger


# ----------------------------------------------------------------------------- training cache

CACHE_FORMAT = "sat2puu-train-cache-v1"


def cache_folder(args, selected, sources):
    """One cache per roster file, stand list and shard rows read, under --cache-root (default: next to the run folder)."""
    root = Path(args.cache_root) if args.cache_root else Path(args.run_dir).resolve().parent / "cache"
    source = sources.get("roster_sha256") or json.dumps(sources, sort_keys=True)
    rows = selected.assign(stand_id=selected["stand_id"].astype(str)).sort_values("stand_id")
    files = [rows[column].map(os.path.abspath) for column in PATH_COLUMNS]  # no file system access
    stands = "\n".join(f"{s}\t{x}\t{m}\t{d}\t{int(r)}\t{int(c)}" for s, x, m, d, r, c in zip(
        rows["stand_id"], *files, rows["optical_row"], rows["optical_cell_count"]))
    return root / hashlib.sha256(f"{CACHE_FORMAT}\n{source}\n{stands}".encode()).hexdigest()[:16]


def build_cache(selected, folder):
    """Read each selected stand's own cells once from the shards and write them as flat per-tile arrays.

    x_<tile>.npy float16 [cells, T, 18] (0 where invalid), mask_<tile>.npy bool [cells, T], and
    stands.npz with one row per stand in the same order. float16 rounds reflectance by at most
    0.024 % of its value (about 1 raw digital number at reflectance 0.4); later runs read these
    files instead of 300k slices of the shards.
    """
    rows = selected.loc[selected.sort_values(["tile", "x_path", "optical_row"]).index]
    temporary = folder.with_name(f"{folder.name}.tmp-{socket.gethostname()}-{os.getpid()}")
    temporary.mkdir(parents=True)
    try:
        write_cache_files(rows, temporary)
    except BaseException:  # leave no half-written cache behind
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    try:
        os.rename(temporary, folder)
    except OSError:  # another job finished the same cache first
        shutil.rmtree(temporary)


def write_cache_files(rows, temporary):
    ids, tiles, counts, slots, dates_list, tile_cells = [], [], [], [], [], {}
    no_observation = 0
    for tile, tile_rows in rows.groupby("tile", sort=False):
        first = np.load(tile_rows["x_path"].iloc[0], mmap_mode="r")
        tile_slots = first.shape[2]
        total = int(tile_rows["optical_cell_count"].sum())
        x_out = np.lib.format.open_memmap(temporary / f"x_{tile}.npy", mode="w+", dtype=np.float16, shape=(total, tile_slots, 18))
        mask_out = np.lib.format.open_memmap(temporary / f"mask_{tile}.npy", mode="w+", dtype=np.bool_, shape=(total, tile_slots))
        position = 0
        for x_path, part in tile_rows.groupby("x_path", sort=False):
            mask_path, dates_path = part["mask_path"].iloc[0], part["dates_path"].iloc[0]
            if part["mask_path"].nunique() != 1 or part["dates_path"].nunique() != 1:
                raise SystemExit(f"Inconsistent mask/dates paths for {x_path}")
            x = np.load(x_path, mmap_mode="r")
            mask = np.load(mask_path, mmap_mode="r")
            dates = np.load(dates_path, mmap_mode="r")
            if x.dtype != np.float32 or mask.dtype != np.bool_ or x.shape[:3] != mask.shape or x.shape[-1] != 18 \
                    or dates.shape != x.shape[:1] + x.shape[2:3] or x.shape[2] != tile_slots:
                raise SystemExit(f"Unexpected array layout in {x_path}")
            for r, cells, stand_id in zip(part["optical_row"].to_numpy(), part["optical_cell_count"].to_numpy(),
                                          part["stand_id"].to_numpy()):
                r, cells = int(r), int(cells)
                if not 0 <= r < len(x) or not 1 <= cells <= x.shape[1]:
                    raise SystemExit(f"Bad optical reference for stand {stand_id} in {x_path}")
                if mask[r, cells:].any():
                    raise SystemExit(f"Stand {stand_id}: valid observations beyond optical_cell_count")
                stand_x = np.array(x[r, :cells], dtype=np.float32)
                stand_mask = np.array(mask[r, :cells], dtype=bool)
                stand_dates = np.array(dates[r], dtype=np.float32)
                if not stand_mask.any():
                    no_observation += 1
                    continue
                validate_inputs(stand_x[None], stand_mask[None], stand_dates[None])
                x_out[position:position + cells] = np.where(stand_mask[..., None], stand_x, 0)
                mask_out[position:position + cells] = stand_mask
                position += cells
                ids.append(str(stand_id))
                tiles.append(str(tile))
                counts.append(cells)
                slots.append(tile_slots)
                dates_list.append(stand_dates)
        x_out.flush()
        mask_out.flush()
        del x_out, mask_out
        if position:
            tile_cells[str(tile)] = position  # rows beyond this stay unused (stands without any valid observation)
        else:
            (temporary / f"x_{tile}.npy").unlink()
            (temporary / f"mask_{tile}.npy").unlink()
    if not ids:
        raise SystemExit(f"None of the {len(rows):,} selected stands has a valid observation; no cache written")
    most = max(slots)
    dates_out = np.full((len(ids), most), np.nan, dtype=np.float32)
    for i, stand_dates in enumerate(dates_list):
        dates_out[i, :len(stand_dates)] = stand_dates
    np.savez(temporary / "stands.npz", stand_id=np.array(ids), tile=np.array(tiles), count=np.array(counts, dtype=np.int64),
             slots=np.array(slots, dtype=np.int64), dates=dates_out)
    write_json(temporary / "cache.json", {"format": CACHE_FORMAT, "created": now(), "stands": len(ids), "cells": int(sum(counts)),
                                           "date_slots": int(most), "tile_cells": tile_cells, "no_valid_observation": no_observation,
                                           "feature_names": list(FEATURE_NAMES), "storage": "float16, 0 where invalid"})


class StandData:
    """Every selected stand on one device: flat cell arrays, per-stand offsets, and batches by one gather."""

    def __init__(self, folder, selected, device, compact=False):
        """compact: keep only the 14 live channels (the four finite fractions are always 1)."""
        info = json.loads((folder / "cache.json").read_text(encoding="utf-8"))
        if info["format"] != CACHE_FORMAT or tuple(info["feature_names"]) != tuple(FEATURE_NAMES):
            raise SystemExit(f"Unexpected cache in {folder}")
        table = np.load(folder / "stands.npz")
        self.ids, self.tiles = table["stand_id"], table["tile"]
        self.kept = selected.assign(stand_id=selected["stand_id"].astype(str)).set_index("stand_id").loc[self.ids].reset_index()
        self.no_observation = info["no_valid_observation"]
        if len(self.kept) + self.no_observation != len(selected):
            raise SystemExit(f"Cache {folder} does not match the selected stands")
        y = self.kept[SHARE_COLUMNS].to_numpy(dtype=np.float64)
        self.y_numpy = (y / y.sum(axis=1, keepdims=True)).astype(np.float32)
        self.count_numpy = table["count"]
        cells, most = info["cells"], info["date_slots"]
        self.device = device
        # One extra, empty cell at the end: padded positions of a batch point to it.
        self.features = list(LIVE_FEATURES if compact else FEATURE_NAMES)
        channels = len(self.features)
        self.x = torch.zeros((cells + 1, most, channels), dtype=torch.float16, device=device)
        self.mask = torch.zeros((cells + 1, most), dtype=torch.bool, device=device)
        position = 0
        for tile, tile_cells in info["tile_cells"].items():
            tile_x = np.load(folder / f"x_{tile}.npy", mmap_mode="r")
            tile_mask = np.load(folder / f"mask_{tile}.npy", mmap_mode="r")
            self.x[position:position + tile_cells, :tile_x.shape[1]] = torch.from_numpy(np.array(tile_x[:tile_cells, :, :channels])).to(device)
            self.mask[position:position + tile_cells, :tile_x.shape[1]] = torch.from_numpy(np.array(tile_mask[:tile_cells])).to(device)
            position += tile_cells
        if position != cells:
            raise SystemExit(f"Cache {folder} holds {position} cells, expected {cells}")
        self.empty = cells
        self.count = torch.from_numpy(self.count_numpy).to(device)
        self.offset = torch.cumsum(self.count, 0) - self.count
        self.slots_numpy = table["slots"]  # date slots per stand; kept on the CPU, read by every batch
        self.dates = torch.from_numpy(table["dates"]).to(device)
        self.y = torch.from_numpy(self.y_numpy).to(device)
        self.mean = self.scale = self.clip = None  # set by use_scaler
        self.inside = None  # set by load_inside
        self.folder = folder

    def __len__(self):
        return len(self.ids)

    def load_inside(self, cells_dir, column="full_inside"):
        """Per-cell input from cells_<tile>.parquet: `full_inside` (the cell lies wholly inside the
        polygon) or `coverage` (the share of the cell's area inside the polygon).

        A stand's cells are packed in the order of its rows in that table. Returns the mean value
        and a checksum of the values for the run record.
        """
        values = np.zeros(self.empty, dtype=np.float32)
        offset = pd.Series((np.cumsum(self.count_numpy) - self.count_numpy), index=self.ids)
        expected = pd.Series(self.count_numpy, index=self.ids)
        for tile in pd.unique(self.tiles):
            cells = pd.read_parquet(Path(cells_dir) / f"cells_{tile}.parquet", columns=["stand_id", column])
            cells["stand_id"] = cells["stand_id"].astype(str)
            cells = cells[cells["stand_id"].isin(set(self.ids[self.tiles == tile]))]
            found = cells["stand_id"].value_counts()
            wanted = expected[self.ids[self.tiles == tile]]
            if len(found) != len(wanted) or not found.reindex(wanted.index).eq(wanted).all():
                raise SystemExit(f"cells_{tile}.parquet does not match the packed cell counts")
            position = cells["stand_id"].map(offset).to_numpy() + cells.groupby("stand_id", sort=False).cumcount().to_numpy()
            values[position] = cells[column].to_numpy(dtype=np.float32)
        if not (np.isfinite(values).all() and values.min() >= 0 and values.max() <= 1):
            raise SystemExit(f"`{column}` in {cells_dir} must lie between 0 and 1")
        self.inside = torch.zeros(self.empty + 1, dtype=torch.float32, device=self.device)
        self.inside[:-1] = torch.from_numpy(values).to(self.device)
        digest = hashlib.sha256((values.astype(bool) if column == "full_inside" else values).tobytes()).hexdigest()
        return float(values.mean()), digest

    def keep_one_date_per_window(self):
        """Keep, for every stand, one date per ten-day window: the one with the most valid cells.

        Windows are those of the scene choice: (day of year - 74) // 10, 24 from 15 March. Ties go
        to the earlier date. The choice uses only the stand's own cells, so it is the same whichever
        other stands are loaded. Every stand ends with 24 date slots; a window without a valid
        cell stays empty.
        """
        windows = 24
        stand_of_cell = torch.repeat_interleave(torch.arange(len(self), device=self.device), self.count)
        valid = torch.zeros(self.dates.shape, dtype=torch.float32, device=self.device)
        valid.index_add_(0, stand_of_cell, self.mask[:-1].float())            # valid cells per stand and date
        # counts are whole numbers up to 128, so this is exact: most valid cells first, then the earlier slot
        score = valid * 64 - torch.arange(valid.shape[1], device=self.device)
        window = torch.where(torch.isnan(self.dates), -1, ((self.dates - 74) // 10).clamp(0, windows - 1)).long()
        chosen = torch.zeros((len(self), windows), dtype=torch.long, device=self.device)
        seen = torch.zeros((len(self), windows), dtype=torch.bool, device=self.device)
        for w in range(windows):
            in_window = window == w
            best = torch.where(in_window, score, -1e9).argmax(1)
            chosen[:, w] = best
            seen[:, w] = in_window.any(1) & (valid.gather(1, best[:, None])[:, 0] > 0)
        channels = self.x.shape[2]
        x = torch.zeros((self.empty + 1, windows, channels), dtype=torch.float16, device=self.device)
        mask = torch.zeros((self.empty + 1, windows), dtype=torch.bool, device=self.device)
        for start in range(0, self.empty, 500_000):
            stop = min(start + 500_000, self.empty)
            slot = chosen[stand_of_cell[start:stop]]
            x[start:stop] = self.x[start:stop].gather(1, slot[..., None].expand(-1, -1, channels))
            mask[start:stop] = self.mask[start:stop].gather(1, slot) & seen[stand_of_cell[start:stop]]
        self.x, self.mask = x, mask
        self.dates = torch.where(seen, self.dates.gather(1, chosen), float("nan"))
        self.slots_numpy = np.full_like(self.slots_numpy, windows)
        return float(seen.float().sum(1).mean())

    def fit_scaler(self, fit_index):
        """Moments over observed fit cell-dates only (equal weight per observation)."""
        is_fit = torch.zeros(len(self), dtype=torch.bool, device=self.device)
        is_fit[torch.as_tensor(fit_index, device=self.device)] = True
        cell_is_fit = torch.repeat_interleave(is_fit, self.count)
        total = torch.zeros(len(self.features), dtype=torch.float64, device=self.device)
        squares = torch.zeros(len(self.features), dtype=torch.float64, device=self.device)
        count = 0
        for start in range(0, self.empty, 100_000):
            stop = min(start + 100_000, self.empty)
            observed = self.mask[start:stop] & cell_is_fit[start:stop, None]
            values = self.x[start:stop].double() * observed[..., None]
            total += values.sum((0, 1))
            squares += (values * values).sum((0, 1))
            count += int(observed.sum())
        if count == 0:
            raise SystemExit("No valid observations among the fit stands")
        mean = (total / count).cpu().numpy()
        std = np.sqrt(np.maximum((squares / count).cpu().numpy() - mean ** 2, 0))
        scale = np.where(std < 1e-6, 1.0, std)
        return {"feature_names": self.features, "mean": mean.tolist(), "std": std.tolist(),
                "scale": scale.tolist(), "observations": int(count), "clip": 8.0, "input_storage": "float16",
                "constant_channels_scale_1": [self.features[k] for k in np.flatnonzero(std < 1e-6)]}

    def use_scaler(self, scaler):
        self.mean = torch.tensor(scaler["mean"], dtype=torch.float32, device=self.device)
        self.scale = torch.tensor(scaler["scale"], dtype=torch.float32, device=self.device)
        self.clip = scaler["clip"]  # archive recipe: scaled values clipped to +-8

    def batch(self, index, on_device=None):
        """Scaled x, mask, dates, shares and (if loaded) inside flags for these stands, padded to the largest stand.

        index: numpy array of stand rows. on_device: the same rows already on the device (a slice of
        an order uploaded once), so the step does not wait for copying the index.
        """
        # padding sizes from the CPU copies: reading them back from the GPU would wait for it
        cells, slots = int(self.count_numpy[index].max()), int(self.slots_numpy[index].max())
        index = torch.as_tensor(index, device=self.device) if on_device is None else on_device
        count = self.count[index]
        position = torch.arange(cells, device=self.device)
        cell = torch.where(position[None] < count[:, None], self.offset[index][:, None] + position[None], self.empty)
        mask = self.mask[cell, :slots]
        scaled = ((self.x[cell, :slots].float() - self.mean) / self.scale).clamp(-self.clip, self.clip)
        inside = None if self.inside is None else self.inside[cell]
        return torch.where(mask[..., None], scaled, 0), mask, self.dates[index, :slots], self.y[index], inside


def epoch_batches(fit_index, count, seed, epoch, batch_size, bucket_batches):
    """The batches of one epoch, the same on every run and after a resume.

    bucket_batches = 0: a random permutation cut into batches (the archived recipe). Otherwise the
    permutation is cut into chunks of that many batches, each chunk is sorted by cell count and cut
    into batches, and the batches are shuffled: stands of similar size share a batch, so little of
    it is padding, while every batch is still a random draw within its chunk.
    """
    rng = np.random.default_rng([seed, epoch])
    order = rng.permutation(fit_index)
    if not bucket_batches:
        return [order[start:start + batch_size] for start in range(0, len(order), batch_size)]
    batches = []
    for start in range(0, len(order), batch_size * bucket_batches):
        chunk = order[start:start + batch_size * bucket_batches]
        chunk = chunk[np.argsort(count[chunk], kind="stable")]
        batches.extend(chunk[i:i + batch_size] for i in range(0, len(chunk), batch_size))
    return [batches[i] for i in rng.permutation(len(batches))]


# ----------------------------------------------------------------------------- recipe pieces

def priors_and_class_weights(y_fit):
    y = torch.from_numpy(y_fit).double()
    dominant, purity = targets_from_composition(y)
    composition_prior = y.mean(0)
    counts = dominant.sum(0)  # tie-split dominant mass per class
    median = counts.median()
    weights = torch.sqrt(median / counts.clamp_min(1e-12)).clamp(0.5, 3.0)
    # as in the archive: per-stand balance has mean 1 over the fit stands, so 0.25 stays the dominant weight
    weights = weights / (dominant @ weights).mean()
    dominant_prior = (dominant * (dominant @ weights)[:, None]).mean(0)  # archive: balance-weighted prior
    return {"composition_prior": (composition_prior / composition_prior.sum()).float().tolist(),
            "dominant_prior": (dominant_prior / dominant_prior.sum()).float().tolist(),
            "purity_prior": float(purity.mean()),
            "dominant_class_counts": counts.tolist(),
            "class_balance_weights": weights.float().tolist()}


def recipe_loss(prediction, aux, y, dominant, purity, class_weights, dominant_weight, purity_weight):
    """dominant, purity: the batch's rows of targets_from_composition (checked once after loading).
    The terms come back as detached tensors; converting them waits for the GPU, so only at a log."""
    _, terms = multitask_loss(prediction, aux, y, dominant, purity, validate_targets=False)
    class_balance = dominant @ class_weights
    per_stand = terms["composition"] + dominant_weight * class_balance * terms["dominant"] \
        + purity_weight * terms["purity"]
    return per_stand.mean(), {name: value.detach().mean() for name, value in terms.items()}


def macro_f1_and_accuracy(true_main, guess):
    width = len(SPECIES)
    confusion = np.bincount(true_main * width + guess, minlength=width ** 2).reshape(width, width)
    denominators = confusion.sum(axis=0) + confusion.sum(axis=1)
    f1 = np.divide(2 * confusion.diagonal(), denominators, out=np.zeros(width), where=denominators > 0)
    return float(f1.mean()), float((guess == true_main).mean())


def validation_metrics(y, composition, dominant, purity):
    error = composition - y
    half_l1 = float(0.5 * np.abs(error).sum(axis=1).mean())
    unique = (y == y.max(axis=1, keepdims=True)).sum(axis=1) == 1
    true_main = y[unique].argmax(axis=1)
    dominant_f1, dominant_accuracy = macro_f1_and_accuracy(true_main, dominant[unique].argmax(axis=1))
    argmax_f1, argmax_accuracy = macro_f1_and_accuracy(true_main, composition[unique].argmax(axis=1))
    named_max = y[:, :-1].max(axis=1)
    pure_target = (named_max >= 0.8).astype(np.float64)
    p = np.clip(purity.astype(np.float64), 1e-7, 1 - 1e-7)
    mixed = named_max < 0.8
    # the old tables' "false-pure in mixed stands": largest of all seven shares < 0.6, and the
    # composition head puts >= 0.8 on one named species
    strict_mixed = y.max(axis=1) < 0.6
    false_concentration = composition[strict_mixed, :-1].max(axis=1) >= 0.8
    return {"half_l1": half_l1, "half_l1_pp": 100 * half_l1,
            "mae_pp": float(100 * np.abs(error).mean()),
            "dominant_macro_f1": dominant_f1, "dominant_accuracy": dominant_accuracy,
            "composition_argmax_macro_f1": argmax_f1, "composition_argmax_accuracy": argmax_accuracy,
            "purity_bce": float(-(pure_target * np.log(p) + (1 - pure_target) * np.log(1 - p)).mean()),
            "false_pure_rate_mixed": float((purity[mixed] > 0.5).mean()) if mixed.any() else None,
            "strict_mixed_false_pure_rate": float(false_concentration.mean()) if strict_mixed.any() else None,
            "objective": half_l1 + 0.1 * (1 - dominant_f1),
            "validation_stands": int(len(y)), "non_tied_stands": int(unique.sum()), "mixed_stands": int(mixed.sum()),
            "strict_mixed_stands": int(strict_mixed.sum())}


def evaluate(model, data, batches):
    """Validation metrics; `batches` is a fixed list of index arrays (sorted by size, so little padding)."""
    model.eval()
    order = np.concatenate(batches)
    order_on_device = torch.as_tensor(order, device=data.device)  # one copy per pass
    outputs = {"composition": [], "dominant": [], "purity": []}
    start = 0
    with torch.inference_mode():
        for index in batches:
            x, mask, dates, _, inside = data.batch(index, order_on_device[start:start + len(index)])
            start += len(index)
            composition, aux = model(x, mask, dates, return_aux=True, inside=inside)
            outputs["composition"].append(composition.float())
            outputs["dominant"].append(aux["dominant"].float())
            outputs["purity"].append(aux["purity"].float())
        # one copy to the CPU per head and pass
        outputs = {k: torch.cat(v).cpu().numpy() for k, v in outputs.items()}
    model.train()
    return validation_metrics(data.y_numpy[order], *(outputs[k] for k in ("composition", "dominant", "purity")))


def learning_rate(args, global_step, total_steps):
    """Constant (the archived recipe), or one cosine from --lr to zero over the whole run."""
    if args.lr_schedule == "constant":
        return args.lr
    return 0.5 * args.lr * (1 + float(np.cos(np.pi * global_step / total_steps)))


# ----------------------------------------------------------------------------- checkpoints

def rng_state():
    state = {"torch": torch.get_rng_state(), "numpy": np.random.get_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state):
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path, model, average, optimizer, progress, setup):
    payload = {"format": CHECKPOINT_FORMAT, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
               "progress": progress, "rng": rng_state(), **setup}
    if average is not None:
        payload["average"] = average.state_dict()  # running average of the weights (--ema-decay)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def write_final(run_dir, average, progress, setup):
    """The one file to predict with. With --ema-decay: the averaged weights of the last epoch (no
    choice made on validation), or of their best validation epoch with --stop-on-average.
    Without --ema-decay: the best-validation trained weights."""
    if average is not None and setup["config"]["stop_on_average"]:
        final = {"model": torch.load(run_dir / "best_average.pt", map_location="cpu", weights_only=False)["model"],
                 "weights": f"running average of the weights at its best validation epoch {progress['best_average_epoch']}"}
    elif average is not None:
        final = {"model": average.state_dict(), "weights": f"running average of the weights after epoch {progress['epoch'] - 1}"}
    else:
        final = {"model": torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)["model"],
                 "weights": f"trained weights of the best validation epoch {progress['best_epoch']}"}
    path = run_dir / "model_final.pt"
    temporary = path.with_name(path.name + ".tmp")
    torch.save({"format": CHECKPOINT_FORMAT, **final, **{k: setup[k] for k in ("scaler", "priors", "config", "model_spec", "data")}}, temporary)
    os.replace(temporary, path)


# ----------------------------------------------------------------------------- main

def layer_counts(text):
    """--extra-layers: three counts >= 0 (observation, cell, stand), returned in one spelling."""
    try:
        counts = [int(n) for n in text.split(",")]
    except ValueError:
        counts = []
    if len(counts) != 3 or min(counts) < 0:
        raise argparse.ArgumentTypeError("three counts >= 0, e.g. 1,1,1")
    return ",".join(map(str, counts))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    data = parser.add_argument_group("data")
    data.add_argument("--roster", help="national training roster (role, eligible, x_path/mask_path/dates_path); "
                      "without it the per-tile pilot rosters under --tiles-root are read (synthetic tests only)")
    data.add_argument("--tiles-root", help="folder with one subfolder per tile; needed only without roster paths")
    data.add_argument("--data-root", help="base for relative x/mask/dates paths in --roster (default: the folder "
                      "above the roster's folder, i.e. the package root)")
    data.add_argument("--tiles", default="all", help="comma-separated tile names, or `all`")
    data.add_argument("--eligible-column", default="auto", help="eligibility flag that must be true "
                      "(default: `eligible`, else `primary_eligible`); `none` only for synthetic data")
    data.add_argument("--stage-column", default="growth_stage")
    data.add_argument("--allowed-stages", default="L,K,V,Y")
    data.add_argument("--protected-column", help="extra comma-separated flag columns; a stand is left out if any is "
                      "set. Required for technical runs on rosters without roles")
    data.add_argument("--allow-pilot-roster", action="store_true",
                      help="allow technical runs on per-tile rosters without roles (synthetic test data only)")
    data.add_argument("--exclude-ids", help="text file with one stand_id per line to leave out")
    data.add_argument("--fit-exclude-ids", help="text file with stand_ids that stay loaded but are left out of fitting "
                      "(scaler, priors and batches), e.g. the fit stands of one county; the training cache stays the same")
    data.add_argument("--technical-split", action="store_true",
                      help="technical test: only eligible `fit` rows, split 90/10 by group into technical "
                           "fit/validation; the roster's validation/calibration/test rows are never loaded")
    data.add_argument("--technical-validation-fraction", type=float, default=0.1)
    data.add_argument("--max-stands", type=int, help="random subset after selection (tests only)")
    data.add_argument("--cache-root", help="folder for the training cache of the selected stands "
                      "(default: `cache` next to the run folder); built on first use, then reused")
    data.add_argument("--prepare-only", action="store_true", help="build the training cache (a CPU job) and stop")
    data.add_argument("--cells-dir", help="folder with cells_<tile>.parquet; gives every cell the flag `wholly inside the "
                      "polygon` as a model input and lets the model weight edge cells lower (changes the model's inputs)")
    data.add_argument("--cell-coverage", action="store_true",
                      help="with --cells-dir: use the column `coverage` (share of the cell's area inside the polygon) "
                           "instead of the yes/no `full_inside`")
    data.add_argument("--compact-inputs", action="store_true",
                      help="leave out the inputs that never vary: the four finite-fraction channels and the 18 "
                           "visibility flags. The first layer then takes 14 optical values and 5 date features")
    data.add_argument("--one-date-per-window", action="store_true",
                      help="per stand keep one date per ten-day window, the one with the most valid cells (at most 24 "
                           "dates instead of every chosen scene; changes the model's inputs)")
    run = parser.add_argument_group("run")
    run.add_argument("--run-dir", required=True)
    run.add_argument("--resume", action="store_true", help="continue from <run-dir>/last.pt")
    run.add_argument("--device", default="auto", help="auto, cuda or cpu")
    run.add_argument("--threads", type=int, help="CPU threads for torch")
    run.add_argument("--checkpoint-every", type=int, default=500, help="steps between mid-epoch checkpoints")
    run.add_argument("--log-every", type=int, default=50)
    run.add_argument("--stop-after-steps", type=int, help="exit after this many total steps (restart tests)")
    model = parser.add_argument_group("model and recipe")
    model.add_argument("--hidden", type=int, default=48)
    model.add_argument("--extra-layers", type=layer_counts, default="0,0,0", help="more hidden layers (Linear + GELU) in the observation, "
                       "cell and stand stage, e.g. 1,1,1; 0,0,0 is the original network")
    model.add_argument("--seed", type=int, default=42)
    model.add_argument("--batch-size", type=int, default=128)
    model.add_argument("--bucket-batches", type=int, default=0,
                       help="0: random batches (archived recipe). N: sort by cell count within shuffled chunks of N "
                            "batches, so batches hold stands of similar size and little padding (50 is a good value)")
    model.add_argument("--eval-batch-size", type=int, default=128)
    model.add_argument("--lr", type=float, default=1e-3)
    model.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant",
                       help="cosine decays --lr to zero over --max-epochs; it needs --patience >= --max-epochs")
    model.add_argument("--ema-decay", type=float, default=0.0,
                       help="0: off. Otherwise also keep a running average of the weights with this decay per step, "
                            "validate it every epoch (logged as validation_average) and keep its best as best_average.pt. "
                            "Training, early stopping and best.pt are unaffected")
    model.add_argument("--stop-on-average", action="store_true",
                       help="with --ema-decay: --patience counts epochs in which the averaged weights did not improve, and "
                            "model_final.pt holds the averaged weights of their best epoch (instead of the last epoch)")
    model.add_argument("--weight-decay", type=float, default=1e-3)
    model.add_argument("--grad-clip", type=float, default=1.0)
    model.add_argument("--dominant-weight", type=float, default=0.25)
    model.add_argument("--purity-weight", type=float, default=0.1)
    model.add_argument("--max-epochs", type=int, default=40)
    model.add_argument("--patience", type=int, default=10)
    model.add_argument("--min-delta", type=float, default=1e-5)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    os.umask(0o002)
    started = time.perf_counter()
    if args.lr_schedule == "cosine" and args.patience < args.max_epochs:
        raise SystemExit("--lr-schedule cosine runs the whole schedule: pass --patience equal to --max-epochs")
    if args.stop_on_average and not args.ema_decay:
        raise SystemExit("--stop-on-average needs --ema-decay")
    if args.cell_coverage and not args.cells_dir:
        raise SystemExit("--cell-coverage needs --cells-dir")
    if args.prepare_only:
        roster, sources, _ = load_roster(args)
        selected, _ = select_stands(roster, args)
        folder = cache_folder(args, selected, sources)
        if (folder / "cache.json").exists():
            log(f"Training cache already exists: {folder}")
        else:
            log(f"Building the training cache for {len(selected):,} stands in {folder}")
            build_cache(selected, folder)
            log(f"Cache written in {time.perf_counter() - started:.0f} s")
        return 0

    run_dir = Path(args.run_dir)
    last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"
    if args.resume:
        if not last_path.exists():
            raise SystemExit(f"--resume given but {last_path} does not exist")
        saved_config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        # options that are not in the config of older runs, with the value that means "as before"
        absent = {"one_date_per_window": False, "stop_on_average": False, "cell_coverage": False, "compact_inputs": False,
                  "extra_layers": "0,0,0"}
        for key in ("tiles_root", "data_root", "tiles", "roster", "seed", "hidden", "batch_size", "bucket_batches", "lr",
                    "lr_schedule", "ema_decay", "max_epochs", "weight_decay", "grad_clip", "dominant_weight", "purity_weight",
                    "cells_dir", "one_date_per_window", "fit_exclude_ids", "stop_on_average", "patience",
                    "cell_coverage", "compact_inputs", "extra_layers",
                    "technical_split", "max_stands",
                    "eligible_column", "stage_column", "allowed_stages", "protected_column", "allow_pilot_roster",
                    "exclude_ids"):
            saved = saved_config.get(key, absent.get(key))  # absent in older runs
            if saved != getattr(args, key):
                raise SystemExit(f"--resume with a different {key}: {getattr(args, key)!r} vs saved {saved!r}")
    else:
        if run_dir.exists() and any(run_dir.iterdir()):
            raise SystemExit(f"{run_dir} already exists and is not empty; choose a new --run-dir or use --resume")
        run_dir.mkdir(parents=True, exist_ok=True)
        write_json(run_dir / "config.json", vars(args))

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    log(f"Run folder {run_dir} | device {device} | resume {args.resume}")

    # Data: select rows, build the training cache on first use, load it onto the device.
    roster, sources, tiles = load_roster(args)
    selected, ledger = select_stands(roster, args)
    folder = cache_folder(args, selected, sources)
    load_started = time.perf_counter()
    if not (folder / "cache.json").exists():
        log(f"Selected {len(selected):,} of {len(roster):,} roster rows from {len(tiles)} tile(s); building the cache {folder}")
        build_cache(selected, folder)
        ledger["cache_build_seconds"] = round(time.perf_counter() - load_started, 1)
        load_started = time.perf_counter()
    log(f"Selected {len(selected):,} of {len(roster):,} roster rows from {len(tiles)} tile(s); loading the cache {folder}")
    data = StandData(folder, selected, device, compact=args.compact_inputs)
    kept = data.kept
    if args.one_date_per_window:
        ledger["mean_dates_kept_per_stand"] = round(data.keep_one_date_per_window(), 2)
    if args.cells_dir:
        share, digest = data.load_inside(args.cells_dir, "coverage" if args.cell_coverage else "full_inside")
        names = ("cell_coverage_sha256", "cell_coverage_mean") if args.cell_coverage else ("inside_flags_sha256", "inside_cell_share")
        ledger[names[0]], ledger[names[1]] = digest, round(share, 4)
    ledger["load_seconds"] = round(time.perf_counter() - load_started, 1)
    ledger["no_valid_observation"] = data.no_observation
    roles = kept["role"].to_numpy()
    if args.fit_exclude_ids:
        left_out = {line.strip() for line in Path(args.fit_exclude_ids).read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.startswith("#")}
        held = np.isin(data.ids, list(left_out)) & (roles == "fit")
        roles = np.where(held, "fit_left_out", roles)
        kept["role"] = roles
        ledger["fit_left_out"] = int(held.sum())
        ledger["fit_exclude_ids_sha256"] = sha256_file(Path(args.fit_exclude_ids))
    fit_index = np.flatnonzero(roles == "fit")
    validation_index = np.flatnonzero(roles == "validation")
    ledger.update({"fit_stands": int(len(fit_index)), "validation_stands": int(len(validation_index))})
    if not len(fit_index) or not len(validation_index):
        raise SystemExit(f"Need fit and validation stands, got {ledger}")
    log(f"Loaded {len(data):,} stands: {len(fit_index):,} fit, {len(validation_index):,} validation "
        f"({data.no_observation:,} without any valid observation left out)")

    def ids_sha256(index):
        return hashlib.sha256("\n".join(sorted(map(str, data.ids[index]))).encode()).hexdigest()

    checkpoint = torch.load(last_path, map_location="cpu", weights_only=False) if args.resume else None
    if checkpoint is not None:
        if checkpoint.get("format") != CHECKPOINT_FORMAT:
            raise SystemExit("Checkpoint format not recognised")
        scaler, priors = checkpoint["scaler"], checkpoint["priors"]
        if checkpoint["data"]["fit_stand_ids_sha256"] != ids_sha256(fit_index):
            raise SystemExit("The fit stands differ from the checkpoint; refusing to resume")
    else:
        scaler = data.fit_scaler(fit_index)
        priors = priors_and_class_weights(data.y_numpy[fit_index])
    data.use_scaler(scaler)

    data_record = {"tiles": tiles, "sources": sources, "selection": ledger, "cache": str(folder),
                   "fit_stand_ids_sha256": ids_sha256(fit_index),
                   "validation_stand_ids_sha256": ids_sha256(validation_index),
                   "shard_folder_checksums_json_sha256": {
                       shards: sha256_file(Path(shards) / ".." / "checksums.json")
                       for shards in sorted({str(Path(p).parent) for p in kept["x_path"]})
                       if (Path(shards) / ".." / "checksums.json").exists()}}
    if not args.resume:
        write_json(run_dir / "scaler.json", scaler)
        write_json(run_dir / "selection.json", {"ledger": ledger, "technical_only": args.technical_split})
        columns = [c for c in ("stand_id", "group_id", "tile", "source_role", "role") if c in kept.columns]
        kept[columns].to_csv(run_dir / "stands_used.csv", index=False)

    # Model and optimizer.
    cell_input = "coverage" if args.cell_coverage else bool(args.cells_dir)
    extra_layers = tuple(int(n) for n in args.extra_layers.split(","))

    def new_model():
        return OpticalCompositionModel("optical_mean", priors["composition_prior"], priors["dominant_prior"],
                                       priors["purity_prior"], hidden=args.hidden, cell_inside=cell_input,
                                       compact=args.compact_inputs, extra_layers=extra_layers).to(device)

    torch.manual_seed(args.seed)
    model = new_model()
    average = None
    if args.ema_decay:
        average = new_model()
        average.load_state_dict(model.state_dict())
        average.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    class_weights = torch.tensor(priors["class_balance_weights"], dtype=torch.float32, device=device)
    # the targets never change: check them and derive the dominant and purity targets once (row by
    # row, so a batch gathers exactly the rows it would have computed)
    dominant_target, purity_target = targets_from_composition(data.y)
    setup = {"scaler": scaler, "priors": priors, "config": vars(args), "data": data_record,
             "model_spec": {"arm": "optical_mean", "hidden": args.hidden, "coverage_cell_scale": "log(50)",
                            "cell_inside": cell_input, "compact_inputs": args.compact_inputs, "extra_layers": list(extra_layers),
                            "one_date_per_window": args.one_date_per_window,
                            "stop_on_average": args.stop_on_average,
                            "parameters": model.parameter_counts()}}
    progress = {"epoch": 0, "step_in_epoch": 0, "global_step": 0, "best_objective": None, "best_epoch": None,
                "epochs_without_improvement": 0, "finished": False,
                "best_average_objective": None, "best_average_epoch": None, "average_epochs_without_improvement": 0}
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        if average is not None:
            average.load_state_dict(checkpoint["average"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        progress = checkpoint["progress"]
        set_rng_state(checkpoint["rng"])
        log(f"Resumed at epoch {progress['epoch']}, step {progress['step_in_epoch']} (global step {progress['global_step']})")
        if progress["finished"]:
            if not (run_dir / "model_final.pt").exists():
                write_final(run_dir, average, progress, setup)
            log("This run had already finished; nothing to do")
            return 0

    run_record = {"technical_only": args.technical_split, "code_version": code_version(), "host": socket.gethostname(),
                  "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "python": platform.python_version(),
                  "torch": torch.__version__, "torch_cuda": torch.version.cuda, "device": str(device),
                  "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                  "data": data_record, "model": setup["model_spec"], "started": now(),
                  "recipe_checked_against_archive": [
                      "class balance: tie-split fit-set dominant counts, sqrt(median/count) clipped 0.5-3, then "
                      "scaled so the per-stand weight has mean 1 over the fit stands",
                      "half-L1 in the objective is a fraction (0-1)",
                      f"patience {args.patience} with epoch cap {args.max_epochs} (archive: 20 and 128 at about 240 steps per epoch)",
                      "scaled inputs clipped to +-8",
                      "strict_mixed_false_pure_rate is the old tables' metric; false_pure_rate_mixed is a "
                      "purity-head diagnostic and not comparable"],
                  "differs_from_archived_recipe": [name for name, differs in (
                      ("inputs stored as float16 in the training cache", True),
                      (f"batches bucketed by cell count in chunks of {args.bucket_batches}", bool(args.bucket_batches)),
                      ("cosine learning-rate decay", args.lr_schedule == "cosine"),
                      (f"averaged weights: growing-window average, decay capped at {args.ema_decay}", bool(args.ema_decay)),
                      ("stops on the averaged weights and keeps their best epoch", args.stop_on_average),
                      (f"hidden width {args.hidden}", args.hidden != 48),
                      (f"extra hidden layers {args.extra_layers} (observation, cell, stand)", args.extra_layers != "0,0,0"),
                      ("inside-cell flag as a model input with learned edge-cell weight", cell_input is True),
                      ("cell coverage as a model input with a learned weight for partly covered cells", cell_input == "coverage"),
                      ("compact inputs: 14 optical values and 5 date features, no constant inputs", args.compact_inputs),
                      ("one date per ten-day window per stand", args.one_date_per_window)) if differs]}
    history_path = run_dir / "run_history.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
    history.append(run_record)
    write_json(history_path, history)

    metrics_path = run_dir / "metrics.jsonl"
    steps_per_epoch = int(np.ceil(len(fit_index) / args.batch_size))
    total_steps = args.max_epochs * steps_per_epoch
    by_size = validation_index[np.argsort(data.count_numpy[validation_index], kind="stable")]
    validation_batches = [by_size[start:start + args.eval_batch_size] for start in range(0, len(by_size), args.eval_batch_size)]
    log(f"{model.parameter_counts()['supervised']:,} supervised parameters | {steps_per_epoch:,} steps per epoch "
        f"| max {args.max_epochs} epochs, patience {args.patience}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # --stop-after-steps fires only when this session crosses that step, so a resumed run that
    # repeats the same flags continues instead of stopping again at once.
    session_start_step = progress["global_step"]

    # Reading a value back from the GPU waits for all queued work, so a step does not: the loss is
    # summed on the device and checked only where the run writes something (a log, a checkpoint,
    # the end of an epoch). A float64 sum of float32 losses is finite exactly when every loss was.
    # After a non-finite loss the next step may instead stop in the purity loss (NaN weights fail
    # its range check); either way nothing is written after the bad step.
    def new_window():
        # float64, adding the float32 losses in step order: the same number as summing Python floats
        return torch.zeros((), dtype=torch.float64, device=device), 0, time.perf_counter(), progress["step_in_epoch"]

    def check_window(window_loss, first_step):
        if not torch.isfinite(window_loss):
            raise SystemExit(f"Non-finite loss in epoch {progress['epoch']}, steps {first_step}-{progress['step_in_epoch'] - 1}")

    model.train()
    while progress["epoch"] < args.max_epochs:
        epoch = progress["epoch"]
        batches = epoch_batches(fit_index, data.count_numpy, args.seed, epoch, args.batch_size, args.bucket_batches)
        # the epoch's batch order goes to the device in one copy
        order_on_device = torch.as_tensor(np.concatenate(batches), device=device)
        batch_ends = np.cumsum([len(index) for index in batches])
        epoch_started = time.perf_counter()
        window_loss, window_steps, window_started, window_first = new_window()
        while progress["step_in_epoch"] < steps_per_epoch:
            index = batches[progress["step_in_epoch"]]
            end = int(batch_ends[progress["step_in_epoch"]])
            index_on_device = order_on_device[end - len(index):end]
            x, mask, dates, y, inside = data.batch(index, index_on_device)
            rate = learning_rate(args, progress["global_step"], total_steps)
            for group in optimizer.param_groups:
                group["lr"] = rate
            optimizer.zero_grad(set_to_none=True)
            prediction, aux = model(x, mask, dates, return_aux=True, inside=inside)
            loss, terms = recipe_loss(prediction, aux, y, dominant_target[index_on_device], purity_target[index_on_device],
                                      class_weights, args.dominant_weight, args.purity_weight)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            progress["step_in_epoch"] += 1
            progress["global_step"] += 1
            if average is not None:
                # early steps average over fewer steps, so the average is not stuck near the initial weights
                decay = min(args.ema_decay, progress["global_step"] / (progress["global_step"] + 10))
                with torch.no_grad():
                    for kept_weight, weight in zip(average.parameters(), model.parameters()):
                        kept_weight.lerp_(weight, 1 - decay)
            window_loss += loss.detach().double()
            window_steps += 1
            if progress["global_step"] % args.log_every == 0:
                check_window(window_loss, window_first)
                elapsed = time.perf_counter() - window_started
                append_jsonl(metrics_path, {"type": "train", "epoch": epoch, "step_in_epoch": progress["step_in_epoch"],
                                            "global_step": progress["global_step"], "loss": float(window_loss) / window_steps,
                                            "last_terms": {name: float(value) for name, value in terms.items()},
                                            "grad_norm": float(grad_norm), "lr": rate,
                                            "steps_per_second": window_steps / max(elapsed, 1e-9)})
                window_loss, window_steps, window_started, window_first = new_window()
            if progress["step_in_epoch"] < steps_per_epoch and progress["global_step"] % args.checkpoint_every == 0:
                check_window(window_loss, window_first)
                save_checkpoint(last_path, model, average, optimizer, progress, setup)
            if args.stop_after_steps and session_start_step < args.stop_after_steps <= progress["global_step"]:
                check_window(window_loss, window_first)
                save_checkpoint(last_path, model, average, optimizer, progress, setup)
                log(f"Stopping after {progress['global_step']} steps as requested (--stop-after-steps)")
                return 0

        check_window(window_loss, window_first)
        train_seconds = time.perf_counter() - epoch_started
        metrics = evaluate(model, data, validation_batches)
        improved = progress["best_objective"] is None or metrics["objective"] < progress["best_objective"] - args.min_delta
        progress.update({"epoch": epoch + 1, "step_in_epoch": 0})
        if improved:
            progress.update({"best_objective": metrics["objective"], "best_epoch": epoch, "epochs_without_improvement": 0})
        else:
            progress["epochs_without_improvement"] += 1
        record = {"type": "epoch", "epoch": epoch, "train_seconds": train_seconds, "improved": improved,
                  "best_epoch": progress["best_epoch"], "best_objective": progress["best_objective"], "validation": metrics}
        average_note = ""
        average_improved = False
        if average is not None:
            average_metrics = evaluate(average, data, validation_batches)
            average_improved = progress["best_average_objective"] is None \
                or average_metrics["objective"] < progress["best_average_objective"] - args.min_delta
            if average_improved:
                progress.update({"best_average_objective": average_metrics["objective"], "best_average_epoch": epoch,
                                 "average_epochs_without_improvement": 0})
            else:
                progress["average_epochs_without_improvement"] = progress.get("average_epochs_without_improvement", 0) + 1
            record.update({"validation_average": average_metrics, "best_average_epoch": progress["best_average_epoch"],
                           "best_average_objective": progress["best_average_objective"]})
            average_note = f" | averaged weights {average_metrics['half_l1_pp']:.2f} pp"
        waited = progress.get("average_epochs_without_improvement", 0) if args.stop_on_average else progress["epochs_without_improvement"]
        stop = waited >= args.patience or progress["epoch"] >= args.max_epochs
        progress["finished"] = bool(stop)
        record.update({"epoch_seconds": time.perf_counter() - epoch_started, "peak_rss_gib": peak_rss_gib(),
                       "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == "cuda" else None})
        append_jsonl(metrics_path, record)
        if improved:
            save_checkpoint(best_path, model, average, optimizer, progress, setup)
        if average_improved:
            save_checkpoint(run_dir / "best_average.pt", average, None, optimizer, progress, setup)  # "model" = averaged weights
        save_checkpoint(last_path, model, average, optimizer, progress, setup)
        log(f"Epoch {epoch}: half-L1 {metrics['half_l1_pp']:.2f} pp | dominant F1 {metrics['dominant_macro_f1']:.3f} "
            f"| objective {metrics['objective']:.5f}{' (best)' if improved else ''}{average_note} | {train_seconds:.0f}s training")
        if stop:
            break

    history[-1].update({"finished": now(), "best_epoch": progress["best_epoch"], "best_objective": progress["best_objective"],
                        "best_average_epoch": progress["best_average_epoch"],
                        "best_average_objective": progress["best_average_objective"],
                        "epochs_done": progress["epoch"], "wall_seconds_this_session": time.perf_counter() - started,
                        "peak_rss_gib": peak_rss_gib(),
                        "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == "cuda" else None})
    write_json(history_path, history)
    write_final(run_dir, average, progress, setup)
    log(f"Done. Best epoch {progress['best_epoch']} with objective {progress['best_objective']:.5f}"
        + (f" (averaged weights: epoch {progress['best_average_epoch']}, {progress['best_average_objective']:.5f})" if average is not None else "")
        + f"; checkpoints in {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
