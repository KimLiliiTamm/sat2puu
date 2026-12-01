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
from sat2puu.model import (FEATURE_NAMES, SPECIES, OpticalCompositionModel,  # noqa: E402
                           multitask_loss, targets_from_composition, validate_inputs)

SHARE_COLUMNS = [f"share_{s}" for s in SPECIES]
TRAIN_ROLES = ("fit", "validation")
HELD_ROLES = ("calibration", "test")
CHECKPOINT_FORMAT = "sat2puu-rocket-train-v1"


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


# ----------------------------------------------------------------------------- data in memory

class StandStore:
    """Per-stand arrays trimmed to the stand's own cells; scaled in place after the scaler fit."""

    def __init__(self, x, mask, dates, y, ids, tiles):
        self.x, self.mask, self.dates = x, mask, dates
        self.y = y
        self.ids, self.tiles = ids, tiles

    def __len__(self):
        return len(self.x)


def load_store(selected):
    """Read each selected stand's own cells from its shard files (memory-mapped, read-only)."""
    xs, masks, dates_list, keep_rows = [], [], [], []
    no_observation = 0
    order = selected.sort_values(["x_path", "optical_row"]).index
    for x_path, rows in selected.loc[order].groupby("x_path", sort=False):
        mask_path, dates_path = rows["mask_path"].iloc[0], rows["dates_path"].iloc[0]
        if rows["mask_path"].nunique() != 1 or rows["dates_path"].nunique() != 1:
            raise SystemExit(f"Inconsistent mask/dates paths for {x_path}")
        x = np.load(x_path, mmap_mode="r")
        mask = np.load(mask_path, mmap_mode="r")
        dates = np.load(dates_path, mmap_mode="r")
        if x.dtype != np.float32 or mask.dtype != np.bool_ or x.shape[:3] != mask.shape or x.shape[-1] != 18 \
                or dates.shape != x.shape[:1] + x.shape[2:3]:
            raise SystemExit(f"Unexpected array layout in {x_path}")
        for index, r, cells, stand_id in zip(rows.index, rows["optical_row"].to_numpy(),
                                             rows["optical_cell_count"].to_numpy(), rows["stand_id"].to_numpy()):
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
            xs.append(stand_x)
            masks.append(stand_mask)
            dates_list.append(stand_dates)
            keep_rows.append(index)
    kept = selected.loc[keep_rows].reset_index(drop=True)
    y = kept[SHARE_COLUMNS].to_numpy(dtype=np.float64)
    y = (y / y.sum(axis=1, keepdims=True)).astype(np.float32)
    store = StandStore(xs, masks, dates_list, y, kept["stand_id"].to_numpy(), kept["tile"].to_numpy())
    return store, kept, no_observation


def fit_scaler(store, fit_index):
    """Moments over observed fit cell-dates only (equal weight per observation)."""
    total, squares, count = np.zeros(18), np.zeros(18), 0
    for i in fit_index:
        observed = store.x[i][store.mask[i]].astype(np.float64)
        total += observed.sum(axis=0)
        squares += (observed * observed).sum(axis=0)
        count += len(observed)
    if count == 0:
        raise SystemExit("No valid observations among the fit stands")
    mean = total / count
    std = np.sqrt(np.maximum(squares / count - mean ** 2, 0))
    scale = np.where(std < 1e-6, 1.0, std)
    return {"feature_names": list(FEATURE_NAMES), "mean": mean.tolist(), "std": std.tolist(),
            "scale": scale.tolist(), "observations": int(count), "clip": 8.0,
            "constant_channels_scale_1": [FEATURE_NAMES[k] for k in np.flatnonzero(std < 1e-6)]}


def apply_scaler(store, scaler):
    mean = np.asarray(scaler["mean"], dtype=np.float32)
    scale = np.asarray(scaler["scale"], dtype=np.float32)
    clip = scaler["clip"]  # archive recipe: scaled values clipped to +-8
    for i in range(len(store)):
        scaled = np.clip((store.x[i] - mean) / scale, -clip, clip)
        store.x[i] = np.where(store.mask[i][..., None], scaled, 0).astype(np.float32)


def collate(store, indices):
    """Pad cells and dates to the batch maximum: mask False, x 0, dates NaN."""
    cells = max(store.x[i].shape[0] for i in indices)
    slots = max(store.x[i].shape[1] for i in indices)
    x = np.zeros((len(indices), cells, slots, 18), dtype=np.float32)
    mask = np.zeros((len(indices), cells, slots), dtype=bool)
    dates = np.full((len(indices), slots), np.nan, dtype=np.float32)
    for b, i in enumerate(indices):
        p, t = store.x[i].shape[:2]
        x[b, :p, :t] = store.x[i]
        mask[b, :p, :t] = store.mask[i]
        dates[b, :t] = store.dates[i]
    return (torch.from_numpy(x), torch.from_numpy(mask), torch.from_numpy(dates),
            torch.from_numpy(store.y[indices]))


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


def recipe_loss(prediction, aux, y, class_weights, dominant_weight, purity_weight):
    dominant, purity = targets_from_composition(y)
    _, terms = multitask_loss(prediction, aux, y, dominant, purity)
    class_balance = dominant @ class_weights
    per_stand = terms["composition"] + dominant_weight * class_balance * terms["dominant"] \
        + purity_weight * terms["purity"]
    return per_stand.mean(), {name: float(value.detach().mean()) for name, value in terms.items()}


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


def evaluate(model, store, indices, batch_size, device):
    model.eval()
    outputs = {"composition": [], "dominant": [], "purity": []}
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            x, mask, dates, _ = collate(store, indices[start:start + batch_size])
            composition, aux = model(x.to(device), mask.to(device), dates.to(device), return_aux=True)
            outputs["composition"].append(composition.float().cpu().numpy())
            outputs["dominant"].append(aux["dominant"].float().cpu().numpy())
            outputs["purity"].append(aux["purity"].float().cpu().numpy())
    model.train()
    return validation_metrics(store.y[indices], *(np.concatenate(outputs[k]) for k in ("composition", "dominant", "purity")))


def epoch_order(fit_index, seed, epoch):
    return np.random.default_rng([seed, epoch]).permutation(fit_index)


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


def save_checkpoint(path, model, optimizer, progress, setup):
    payload = {"format": CHECKPOINT_FORMAT, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
               "progress": progress, "rng": rng_state(), **setup}
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


# ----------------------------------------------------------------------------- main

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
    data.add_argument("--technical-split", action="store_true",
                      help="technical test: only eligible `fit` rows, split 90/10 by group into technical "
                           "fit/validation; the roster's validation/calibration/test rows are never loaded")
    data.add_argument("--technical-validation-fraction", type=float, default=0.1)
    data.add_argument("--max-stands", type=int, help="random subset after selection (tests only)")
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
    model.add_argument("--seed", type=int, default=42)
    model.add_argument("--batch-size", type=int, default=128)
    model.add_argument("--eval-batch-size", type=int, default=128)
    model.add_argument("--lr", type=float, default=1e-3)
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
    run_dir = Path(args.run_dir)
    last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"
    if args.resume:
        if not last_path.exists():
            raise SystemExit(f"--resume given but {last_path} does not exist")
        saved_config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        for key in ("tiles_root", "data_root", "tiles", "roster", "seed", "hidden", "batch_size", "lr", "weight_decay",
                    "technical_split", "max_stands", "eligible_column", "stage_column", "allowed_stages",
                    "protected_column", "allow_pilot_roster", "exclude_ids"):
            if saved_config.get(key) != getattr(args, key):
                raise SystemExit(f"--resume with a different {key}: {getattr(args, key)!r} vs saved {saved_config.get(key)!r}")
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

    # Data: select rows, load arrays, fit or restore the scaler.
    roster, sources, tiles = load_roster(args)
    selected, ledger = select_stands(roster, args)
    log(f"Selected {len(selected):,} of {len(roster):,} roster rows from {len(tiles)} tile(s); loading arrays")
    load_started = time.perf_counter()
    store, kept, no_observation = load_store(selected)
    ledger["load_seconds"] = round(time.perf_counter() - load_started, 1)
    ledger["no_valid_observation"] = no_observation
    roles = kept["role"].to_numpy()
    fit_index = np.flatnonzero(roles == "fit")
    validation_index = np.flatnonzero(roles == "validation")
    ledger.update({"fit_stands": int(len(fit_index)), "validation_stands": int(len(validation_index))})
    if not len(fit_index) or not len(validation_index):
        raise SystemExit(f"Need fit and validation stands, got {ledger}")
    log(f"Loaded {len(store):,} stands: {len(fit_index):,} fit, {len(validation_index):,} validation "
        f"({no_observation:,} without any valid observation left out)")

    checkpoint = torch.load(last_path, map_location="cpu", weights_only=False) if args.resume else None
    if checkpoint is not None:
        if checkpoint.get("format") != CHECKPOINT_FORMAT:
            raise SystemExit("Checkpoint format not recognised")
        scaler, priors = checkpoint["scaler"], checkpoint["priors"]
        if checkpoint["data"]["fit_stand_ids_sha256"] != hashlib.sha256(
                "\n".join(map(str, sorted(store.ids[fit_index]))).encode()).hexdigest():
            raise SystemExit("The fit stands differ from the checkpoint; refusing to resume")
    else:
        scaler = fit_scaler(store, fit_index)
        priors = priors_and_class_weights(store.y[fit_index])
    apply_scaler(store, scaler)

    data_record = {"tiles": tiles, "sources": sources, "selection": ledger,
                   "fit_stand_ids_sha256": hashlib.sha256("\n".join(map(str, sorted(store.ids[fit_index]))).encode()).hexdigest(),
                   "validation_stand_ids_sha256": hashlib.sha256("\n".join(map(str, sorted(store.ids[validation_index]))).encode()).hexdigest(),
                   "shard_folder_checksums_json_sha256": {
                       folder: sha256_file(Path(folder) / ".." / "checksums.json")
                       for folder in sorted({str(Path(p).parent) for p in kept["x_path"]})
                       if (Path(folder) / ".." / "checksums.json").exists()}}
    if not args.resume:
        write_json(run_dir / "scaler.json", scaler)
        write_json(run_dir / "selection.json", {"ledger": ledger, "technical_only": args.technical_split})
        columns = [c for c in ("stand_id", "group_id", "tile", "source_role", "role") if c in kept.columns]
        kept[columns].to_csv(run_dir / "stands_used.csv", index=False)

    # Model and optimizer.
    torch.manual_seed(args.seed)
    model = OpticalCompositionModel("optical_mean", priors["composition_prior"], priors["dominant_prior"],
                                    priors["purity_prior"], hidden=args.hidden).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    class_weights = torch.tensor(priors["class_balance_weights"], dtype=torch.float32, device=device)
    setup = {"scaler": scaler, "priors": priors, "config": vars(args), "data": data_record,
             "model_spec": {"arm": "optical_mean", "hidden": args.hidden, "coverage_cell_scale": "log(50)",
                            "parameters": model.parameter_counts()}}
    progress = {"epoch": 0, "step_in_epoch": 0, "global_step": 0, "best_objective": None, "best_epoch": None,
                "epochs_without_improvement": 0, "finished": False}
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        progress = checkpoint["progress"]
        set_rng_state(checkpoint["rng"])
        log(f"Resumed at epoch {progress['epoch']}, step {progress['step_in_epoch']} (global step {progress['global_step']})")
        if progress["finished"]:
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
                      "patience 10 with epoch cap 40 (archive: 20 and 128 at about 240 steps per epoch)",
                      "scaled inputs clipped to +-8",
                      "strict_mixed_false_pure_rate is the old tables' metric; false_pure_rate_mixed is a "
                      "purity-head diagnostic and not comparable"]}
    history_path = run_dir / "run_history.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
    history.append(run_record)
    write_json(history_path, history)

    metrics_path = run_dir / "metrics.jsonl"
    steps_per_epoch = int(np.ceil(len(fit_index) / args.batch_size))
    log(f"{model.parameter_counts()['supervised']:,} supervised parameters | {steps_per_epoch:,} steps per epoch "
        f"| max {args.max_epochs} epochs, patience {args.patience}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # --stop-after-steps fires only when this session crosses that step, so a resumed run that
    # repeats the same flags continues instead of stopping again at once.
    session_start_step = progress["global_step"]
    model.train()
    while progress["epoch"] < args.max_epochs:
        epoch = progress["epoch"]
        order = epoch_order(fit_index, args.seed, epoch)
        epoch_started = time.perf_counter()
        window_loss, window_steps, window_started = 0.0, 0, time.perf_counter()
        while progress["step_in_epoch"] < steps_per_epoch:
            start = progress["step_in_epoch"] * args.batch_size
            indices = order[start:start + args.batch_size]
            x, mask, dates, y = (t.to(device, non_blocking=True) for t in collate(store, indices))
            optimizer.zero_grad(set_to_none=True)
            prediction, aux = model(x, mask, dates, return_aux=True)
            loss, terms = recipe_loss(prediction, aux, y, class_weights, args.dominant_weight, args.purity_weight)
            if not torch.isfinite(loss):
                raise SystemExit(f"Non-finite loss at epoch {epoch}, step {progress['step_in_epoch']}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            progress["step_in_epoch"] += 1
            progress["global_step"] += 1
            window_loss += float(loss.detach())
            window_steps += 1
            if progress["global_step"] % args.log_every == 0:
                elapsed = time.perf_counter() - window_started
                append_jsonl(metrics_path, {"type": "train", "epoch": epoch, "step_in_epoch": progress["step_in_epoch"],
                                            "global_step": progress["global_step"], "loss": window_loss / window_steps,
                                            "last_terms": terms, "grad_norm": float(grad_norm),
                                            "steps_per_second": window_steps / max(elapsed, 1e-9)})
                window_loss, window_steps, window_started = 0.0, 0, time.perf_counter()
            if progress["step_in_epoch"] < steps_per_epoch and progress["global_step"] % args.checkpoint_every == 0:
                save_checkpoint(last_path, model, optimizer, progress, setup)
            if args.stop_after_steps and session_start_step < args.stop_after_steps <= progress["global_step"]:
                save_checkpoint(last_path, model, optimizer, progress, setup)
                log(f"Stopping after {progress['global_step']} steps as requested (--stop-after-steps)")
                return 0

        train_seconds = time.perf_counter() - epoch_started
        metrics = evaluate(model, store, validation_index, args.eval_batch_size, device)
        improved = progress["best_objective"] is None or metrics["objective"] < progress["best_objective"] - args.min_delta
        progress.update({"epoch": epoch + 1, "step_in_epoch": 0})
        if improved:
            progress.update({"best_objective": metrics["objective"], "best_epoch": epoch, "epochs_without_improvement": 0})
            save_checkpoint(best_path, model, optimizer, progress, setup)
        else:
            progress["epochs_without_improvement"] += 1
        stop = progress["epochs_without_improvement"] >= args.patience or progress["epoch"] >= args.max_epochs
        progress["finished"] = bool(stop)
        record = {"type": "epoch", "epoch": epoch, "train_seconds": train_seconds,
                  "epoch_seconds": time.perf_counter() - epoch_started, "improved": improved,
                  "best_epoch": progress["best_epoch"], "best_objective": progress["best_objective"],
                  "validation": metrics, "peak_rss_gib": peak_rss_gib(),
                  "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == "cuda" else None}
        append_jsonl(metrics_path, record)
        save_checkpoint(last_path, model, optimizer, progress, setup)
        log(f"Epoch {epoch}: half-L1 {metrics['half_l1_pp']:.2f} pp | dominant F1 {metrics['dominant_macro_f1']:.3f} "
            f"| objective {metrics['objective']:.5f}{' (best)' if improved else ''} | {train_seconds:.0f}s training")
        if stop:
            break

    history[-1].update({"finished": now(), "best_epoch": progress["best_epoch"], "best_objective": progress["best_objective"],
                        "epochs_done": progress["epoch"], "wall_seconds_this_session": time.perf_counter() - started,
                        "peak_rss_gib": peak_rss_gib(),
                        "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == "cuda" else None})
    write_json(history_path, history)
    log(f"Done. Best epoch {progress['best_epoch']} with objective {progress['best_objective']:.5f}; checkpoints in {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
