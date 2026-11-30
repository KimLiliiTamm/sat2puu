#!/usr/bin/env python3
"""Read-only check of packed tile folders before training on them.

For every tile it checks the file checksums, array shapes and types, that the date axis
matches scene_calendar.csv, that every roster row points at exactly one shard row (and every
shard row is used), that NaN appears exactly where the mask is False, that cells beyond a
stand's optical_cell_count are padding only, the model's own input validation, and that the
seven shares sum to one. It prints the roster columns and counts of the small categorical
columns (stage, protection, status) so the selection flags of train.py can be chosen.

Nothing is written next to the data. A JSON report goes to --out if given.

    .venv/bin/python rocket/check_tiles.py --tiles-root /path/to/optical_sorted_X --tiles all
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sat2puu.model import SPECIES, validate_inputs  # noqa: E402

SHARE_COLUMNS = [f"share_{s}" for s in SPECIES]
REQUIRED_COLUMNS = ["stand_id", "optical_shard", "optical_row", "optical_cell_count", *SHARE_COLUMNS]


def sha256_file(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            hasher.update(chunk)
    return hasher.hexdigest()


def checksum_entries(document):
    """Accept {path: sha}, {path: {sha256: ...}}, {"files": ...} or [{path, sha256}]."""
    if isinstance(document, dict) and "files" in document:
        document = document["files"]
    if isinstance(document, dict):
        for path, value in document.items():
            yield path, value if isinstance(value, str) else (value or {}).get("sha256")
    elif isinstance(document, list):
        for item in document:
            yield item.get("path") or item.get("file"), item.get("sha256")
    else:
        raise ValueError("unrecognised checksums.json layout")


def check_tile(folder, verify_checksums):
    errors, warnings, info = [], [], {"tile": folder.name}

    def error(message):
        errors.append(message)

    for name in ("data", "pilot_roster.parquet", "scene_calendar.csv", "checksums.json"):
        if not (folder / name).exists():
            error(f"missing {name}")
    if errors:
        return {**info, "errors": errors, "warnings": warnings}

    if verify_checksums:
        checked = mismatched = 0
        try:
            entries = list(checksum_entries(json.loads((folder / "checksums.json").read_text(encoding="utf-8"))))
            for relative, expected in entries:
                path = folder / relative
                if not relative or not expected:
                    warnings.append(f"checksum entry without path or sha256: {relative!r}")
                elif not path.exists():
                    error(f"checksums.json lists a missing file: {relative}")
                elif sha256_file(path) != expected:
                    mismatched += 1
                    error(f"checksum mismatch: {relative}")
                checked += 1
        except ValueError as problem:
            warnings.append(f"checksums.json not checked: {problem}")
        info["checksums_checked"] = checked
        info["checksums_mismatched"] = mismatched

    calendar = pd.read_csv(folder / "scene_calendar.csv")
    info["calendar_scenes"] = len(calendar)
    calendar_doy = calendar["doy"].to_numpy(dtype=np.float32) if "doy" in calendar.columns else None
    if calendar_doy is None:
        warnings.append(f"scene_calendar.csv has no doy column: {list(calendar.columns)}")
    if {"window", "rank"} <= set(calendar.columns):
        info["calendar_rank_counts"] = {str(k): int(v) for k, v in calendar["rank"].value_counts().sort_index().items()}

    roster = pd.read_parquet(folder / "pilot_roster.parquet")
    info["roster_rows"] = len(roster)
    info["roster_columns"] = {c: str(t) for c, t in roster.dtypes.items()}
    missing = [c for c in REQUIRED_COLUMNS if c not in roster.columns]
    if missing:
        error(f"roster lacks columns {missing}")
        return {**info, "errors": errors, "warnings": warnings}
    info["small_categorical_columns"] = {
        c: {str(k): int(v) for k, v in roster[c].value_counts(dropna=False).head(15).items()}
        for c in roster.columns
        if c not in REQUIRED_COLUMNS and roster[c].nunique(dropna=False) <= 15}
    if roster["stand_id"].duplicated().any():
        error(f"{int(roster['stand_id'].duplicated().sum())} duplicated stand_id values in the roster")
    if roster.duplicated(["optical_shard", "optical_row"]).any():
        error("two roster rows point at the same shard row")

    shares = roster[SHARE_COLUMNS].to_numpy(dtype=np.float64)
    finite = np.isfinite(shares).all(axis=1)
    info["rows_without_finite_shares"] = int((~finite).sum())
    off = finite & (np.abs(shares.sum(axis=1) - 1) > 1e-4)
    info["rows_shares_not_summing_to_1"] = int(off.sum())
    if off.any():
        warnings.append(f"{int(off.sum())} rows with finite shares not summing to 1 (max deviation "
                        f"{np.abs(shares[off].sum(axis=1) - 1).max():.4g})")
    if (shares[finite] < 0).any():
        error("negative shares")

    shard_files = sorted(p.name[:-len("_x.npy")] for p in (folder / "data").glob("*_x.npy"))
    info["shards"] = len(shard_files)
    roster_shards = set(roster["optical_shard"].astype(str))
    if roster_shards - set(shard_files):
        error(f"roster refers to missing shards: {sorted(roster_shards - set(shard_files))[:5]}")
    stands_total = 0
    valid_dates_per_stand, no_observation, slot_counts = [], 0, set()
    nan_mismatch = padding_problems = 0
    for shard in shard_files:
        base = folder / "data" / shard
        try:
            x = np.load(f"{base}_x.npy", mmap_mode="r")
            mask = np.load(f"{base}_mask.npy", mmap_mode="r")
            dates = np.load(f"{base}_dates.npy", mmap_mode="r")
        except FileNotFoundError as problem:
            error(f"{shard}: {problem}")
            continue
        if x.dtype != np.float32 or mask.dtype != np.bool_ or dates.dtype != np.float32:
            error(f"{shard}: dtypes {x.dtype}/{mask.dtype}/{dates.dtype}, expected float32/bool/float32")
        if x.ndim != 4 or x.shape[-1] != 18 or mask.shape != x.shape[:3] or dates.shape != (x.shape[0], x.shape[2]):
            error(f"{shard}: shapes x{x.shape} mask{mask.shape} dates{dates.shape}")
            continue
        n, p, t, _ = x.shape
        slot_counts.add(t)
        stands_total += n
        if p > 128:
            error(f"{shard}: {p} cells exceeds the cap of 128")
        if t != len(calendar):
            error(f"{shard}: {t} date slots but {len(calendar)} calendar scenes")
        elif calendar_doy is not None and not np.array_equal(np.asarray(dates), np.broadcast_to(calendar_doy, dates.shape)):
            error(f"{shard}: dates differ from scene_calendar.csv doy")
        x_now, mask_now = np.asarray(x), np.asarray(mask)
        nan_mismatch += int((np.isnan(x_now).any(axis=-1) != ~mask_now).sum())
        try:
            validate_inputs(x_now, mask_now, np.asarray(dates))
        except ValueError as problem:
            error(f"{shard}: validate_inputs: {problem}")
        rows = roster[roster["optical_shard"].astype(str) == shard]
        used = np.sort(rows["optical_row"].to_numpy())
        if not np.array_equal(used, np.arange(n)):
            error(f"{shard}: roster rows do not cover rows 0..{n - 1} exactly once ({len(used)} referenced)")
        for r, cells in zip(rows["optical_row"].to_numpy(), rows["optical_cell_count"].to_numpy()):
            if not 0 <= r < n or not 1 <= cells <= p:
                padding_problems += 1
                continue
            if mask_now[r, cells:].any() or not np.isnan(x_now[r, cells:]).all():
                padding_problems += 1
            observed_dates = mask_now[r, :cells].any(axis=0).sum()
            valid_dates_per_stand.append(int(observed_dates))
            no_observation += int(observed_dates == 0)
    if nan_mismatch:
        error(f"{nan_mismatch:,} cell-date entries where NaN does not match mask=False")
    if padding_problems:
        error(f"{padding_problems:,} stands with bad optical_cell_count or non-padding beyond it")
    if stands_total != len(roster):
        error(f"shards hold {stands_total:,} stands but the roster has {len(roster):,} rows")
    info.update({"stands_in_shards": stands_total, "date_slots": sorted(slot_counts),
                 "stands_without_valid_observation": no_observation,
                 "valid_dates_per_stand_median": float(np.median(valid_dates_per_stand)) if valid_dates_per_stand else None,
                 "valid_dates_per_stand_min": int(min(valid_dates_per_stand)) if valid_dates_per_stand else None,
                 "cells_per_stand_median": float(roster["optical_cell_count"].median())})
    return {**info, "errors": errors, "warnings": warnings}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tiles-root", required=True)
    parser.add_argument("--tiles", default="all", help="comma-separated tile names, or `all`")
    parser.add_argument("--skip-checksums", action="store_true")
    parser.add_argument("--out", help="write the JSON report here (a new file)")
    args = parser.parse_args(argv)
    root = Path(args.tiles_root)
    tiles = (sorted(p.name for p in root.iterdir() if (p / "data").is_dir()) if args.tiles == "all"
             else [t.strip() for t in args.tiles.split(",") if t.strip()])
    reports = []
    for tile in tiles:
        print(f"Checking {tile} ...", flush=True)
        report = check_tile(root / tile, not args.skip_checksums)
        reports.append(report)
        status = "OK" if not report["errors"] else f"{len(report['errors'])} ERROR(S)"
        print(f"  {status}: {report.get('roster_rows', '?')} roster rows, {report.get('shards', '?')} shards, "
              f"date slots {report.get('date_slots')}, median valid dates {report.get('valid_dates_per_stand_median')}, "
              f"{report.get('stands_without_valid_observation')} stands without valid observation", flush=True)
        for message in report["errors"][:20]:
            print(f"  ERROR   {message}")
        for message in report["warnings"][:20]:
            print(f"  warning {message}")
    if reports and "roster_columns" in reports[0]:
        print("\nRoster columns (first tile):")
        for column, dtype in reports[0]["roster_columns"].items():
            print(f"  {column}: {dtype}")
        print("\nSmall categorical columns (first tile):")
        for column, counts in reports[0].get("small_categorical_columns", {}).items():
            print(f"  {column}: {counts}")
    if args.out:
        out = Path(args.out)
        with out.open("x", encoding="utf-8") as stream:
            json.dump(reports, stream, indent=2, default=str)
        print(f"\nReport written to {out}")
    failed = [r["tile"] for r in reports if r["errors"]]
    print(f"\n{len(reports) - len(failed)} of {len(reports)} tile(s) passed" + (f"; failed: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
