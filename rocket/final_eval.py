#!/usr/bin/env python3
"""The final evaluation of a trained ensemble: calibration, the one test scoring and the held-out sets.

Subcommands, run in this order by rocket/jobs/final_eval.sbatch (protocol: docs/final_evaluation.md):

    sets       select every stand set and print its size; nothing is read beyond the roster
    prepare    build the input caches of the stand sets (a CPU job; no model, no metric)
    predict    the ensemble's predictions for one stand set
    gate       stop unless the validation result is in the range set beforehand
    calibrate  fit the correction and the expected-error estimate on the calibration stands
    report     apply the frozen correction to every scored set and write final_metrics.json

Stand sets:
    validation, calibration, test   the eligible rows of that role, selected with the same rules as training
    used        the stands of --held-out-ids: stands that earlier work had used, taken out of the final members'
                training (train.py --fit-exclude-ids) so that the test can include them. Calibration and test hold
                none of them; test and used together have the mix of all eligible stands ("all_eligible" in the report)
    benchmark   the stand IDs of --benchmark-ids (the held stands of the comparison with Liis's models)
    blocks      every later-stage stand with a usable label in the protected pool: whole 5 km squares
                that no model was fitted on (the benchmark stands are among them)
    young       a fixed sample of young stands (stage N), which the models never train on
Benchmark and blocks stands must be in the protected pool (fit_validation_blocked and without a
role), that is, never used for fitting, validation, calibration or test.

Order is enforced in this code, not only by the job script: the calibration stands are read only
after the gate has passed, every further set only after calibration.json exists, calibration.json
is written once, and a set is scored once (TEST_OPENED.json records every opening of the test
stands). "Dominant species correct" in the outputs is the largest predicted share against the
largest register share, not the model's separate dominant-species output.

--rehearsal runs the same steps without reading a reserved stand: "calibration" and "test" are
two halves of the validation stands that earlier work never used (the population calibration and
test were drawn from), "used" and "benchmark" are two halves of the validation stands that earlier
work did use, and everything is written to <ensemble>/rehearsal instead of <ensemble>/final.

    .venv/bin/python rocket/final_eval.py predict --set calibration --ensemble DIR --members 4 --roster ROSTER --cache-root CACHE
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rocket"))
import predict  # noqa: E402
import train  # noqa: E402
from sat2puu import calibration  # noqa: E402

SETS = ("validation", "calibration", "test", "used", "benchmark", "blocks", "young")
REHEARSAL_SETS = ("validation", "calibration", "test", "used", "benchmark")
YOUNG_SAMPLE = 15000
# stand attributes kept next to the predictions, for the subgroup tables of the report
ATTRIBUTES = ("county", "growth_stage", "area_ha", "inventory_date", "target_status", "usable_dates", "fresh_holdout_blocked", "tile")
CELL_CLASSES = ((1, 5), (6, 10), (11, 25), (26, 60), (61, 127), (128, 128))
LATER_STAGES = ("L", "K", "V", "Y")


def member_runs(ensemble, members):
    """The run folders member_00_seed*, member_01_seed*, ... of an ensemble folder."""
    runs = []
    for i in range(members):
        found = sorted(q for q in Path(ensemble).glob(f"member_{i:02d}_seed*") if re.fullmatch(rf"member_{i:02d}_seed\d+", q.name))
        if len(found) != 1:
            raise SystemExit(f"Expected one folder member_{i:02d}_seed<number> in {ensemble}, found {len(found)}")
        runs.append(found[0])
    return runs


def read_ids(path):
    return {line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")}


def valid_shares(rows):
    shares = rows[train.SHARE_COLUMNS].to_numpy(dtype=np.float64)
    return np.isfinite(shares).all(axis=1) & (shares >= 0).all(axis=1) & (np.abs(shares.sum(axis=1) - 1) <= 1e-3)


def flag(rows, column):
    return train.flag_series(rows[column]).astype(bool)


def stand_set(roster, name, args, own):
    """The roster rows of one stand set, in the form StandData reads."""
    if own.rehearsal or name == "validation":
        selected, _ = train.select_stands(roster, args)  # eligible fit and validation rows, as in training
        validation = selected[selected["role"].astype(str) == "validation"].copy()
        if name == "validation":
            return validation
        if name not in REHEARSAL_SETS:
            raise SystemExit(f"The rehearsal has no {name} set")
        if name in ("used", "benchmark"):
            # rehearsal: the validation stands that earlier work used, in two halves, stand in for these two sets
            if "fresh_holdout_blocked" in validation.columns:
                rows = validation[flag(validation, "fresh_holdout_blocked")]
            else:
                rows = validation[validation["stand_id"].astype(str).isin(read_ids(own.benchmark_ids))]
            half = np.array([train.stable_bucket(s, 2) for s in rows["stand_id"].astype(str)], dtype=int)
            rows = rows[half == (0 if name == "used" else 1)].copy()
            if not len(rows):
                raise SystemExit(f"The rehearsal {name} set is empty")
            return rows
        # rehearsal: two halves of the validation stands that no earlier work used stand in for
        # calibration and test (both were drawn from that population); a physical group stays in one half
        if "fresh_holdout_blocked" in validation.columns:
            validation = validation[~flag(validation, "fresh_holdout_blocked")]
        key = np.where(validation["group_id"].notna(), "group:" + validation["group_id"].astype(str), "stand:" + validation["stand_id"].astype(str))
        half = np.array([train.stable_bucket(k, 2) for k in key])
        return validation[half == (0 if name == "calibration" else 1)].copy()
    if name in ("calibration", "test"):
        # the same rules as training, applied to the rows of that role: relabel them so that
        # select_stands keeps exactly them and drops the fit and validation rows
        roles = roster["role"].astype(str)
        relabelled = roster.copy()
        relabelled["role"] = np.where(roles == name, "validation", np.where(roles.isin(train.TRAIN_ROLES), "unassigned", roles))
        selected, _ = train.select_stands(relabelled, args)
        if not len(selected) or set(roster.loc[roster["stand_id"].isin(selected["stand_id"]), "role"].astype(str)) != {name}:
            raise SystemExit(f"The {name} selection is empty or holds rows of another role")
        eligible = int((flag(roster, "eligible") & roles.eq(name)).sum()) if "eligible" in roster.columns else len(selected)
        if len(selected) != eligible:
            raise SystemExit(f"The {name} selection has {len(selected):,} stands but the roster has {eligible:,} eligible {name} rows")
        return selected
    if name == "used":
        # fit stands that the final members left out of fitting; selected with the trainer's own rules
        ids = read_ids(own.held_out_ids)
        selected, _ = train.select_stands(roster, args)
        rows = selected[selected["stand_id"].astype(str).isin(ids)].copy()
        if len(rows) != len(ids) or set(rows["role"].astype(str)) != {"fit"}:
            raise SystemExit(f"{len(ids):,} stands are listed in {own.held_out_ids}, but {len(rows):,} of them are eligible fit stands")
        rows["role"] = "validation"
        return rows.reset_index(drop=True)
    unassigned = roster["role"].astype(str).eq("unassigned")
    usable = roster["target_status"].astype(str).str.lower().eq("usable") & valid_shares(roster)
    protected = flag(roster, "fit_validation_blocked")  # the flag train.py honours: never fitted or validated on
    if name == "benchmark":
        ids = read_ids(own.benchmark_ids)
        rows = roster[roster["stand_id"].astype(str).isin(ids)]
        used = rows[~protected[rows.index] | ~unassigned[rows.index]]
        if len(used):
            raise SystemExit(f"{len(used)} benchmark stands are not in the protected pool (they have a role or were not blocked from "
                             "fitting); refusing to score them")
        train.log(f"benchmark: {len(ids):,} IDs listed, {len(rows):,} in the roster, {int((~valid_shares(rows)).sum())} without valid shares left out")
        rows = rows[valid_shares(rows)]
    elif name == "blocks":
        rows = roster[protected & unassigned & usable & roster[args.stage_column].astype(str).isin(LATER_STAGES)]
    else:  # young: stage N with a usable label, outside the protected squares; the same sample on every machine
        rows = roster[unassigned & usable & ~protected & roster[args.stage_column].astype(str).eq("N")]
        order = np.argsort([train.stable_bucket(s, 2 ** 32) for s in rows["stand_id"].astype(str)], kind="stable")
        rows = rows.iloc[np.sort(order[:YOUNG_SAMPLE])]
    rows = rows.copy()
    rows["role"] = "validation"
    return rows.reset_index(drop=True)


def output_folder(own):
    return Path(own.ensemble) / ("rehearsal" if own.rehearsal else "final")


def gate_passed(out):
    """True when the validation gate has been run in this folder and passed."""
    path = Path(out) / "gate.json"
    return path.exists() and json.loads(path.read_text(encoding="utf-8")).get("passed") is True


def save_npz(path, **arrays):
    """Write an .npz file so that it exists only when it is complete."""
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def stand_blocks(reference, ids, tiles):
    """A 5 km square per stand (in its tile's grid), from the mean position of its cells; None without positions."""
    square = {}
    for tile in pd.unique(tiles):
        path = Path(reference) / f"cells_{tile}.parquet"
        try:
            cells = pd.read_parquet(path, columns=["stand_id", "x", "y"])
        except (FileNotFoundError, ValueError, KeyError):
            return None
        cells["stand_id"] = cells["stand_id"].astype(str)
        centre = cells[cells["stand_id"].isin(set(ids[tiles == tile]))].groupby("stand_id")[["x", "y"]].mean()
        for stand, (x, y) in zip(centre.index, centre.to_numpy()):
            square[stand] = f"{tile}_{int(x // 5000)}_{int(y // 5000)}"
    return np.array([square[s] for s in ids]) if all(s in square for s in ids) else None


def roster_and_args(own, config=None):
    """The roster and the stand-selection arguments (those of the trained runs when their config is given)."""
    out = output_folder(own)
    out.mkdir(parents=True, exist_ok=True)
    if config is None:
        args = train.parse_args(["--roster", str(own.roster), "--cache-root", str(own.cache_root), "--run-dir", str(out)])
    else:
        args = predict.selection_args(own.roster, own.cache_root, out, config)
    roster, sources, _ = train.load_roster(args)
    return out, args, roster, sources


def command_sets(own):
    """Selects every stand set from the roster and prints its size, so that a bad list stops the run before anything is scored."""
    out, args, roster, sources = roster_and_args(own)
    for name in (REHEARSAL_SETS if own.rehearsal else SETS):
        train.log(f"{name}: {len(stand_set(roster, name, args, own)):,} stands")
    return 0


def command_prepare(own):
    """Caches only: needs no trained member, so it can run while the members train."""
    out, args, roster, sources = roster_and_args(own)
    for name in own.sets.split(","):
        selected = stand_set(roster, name, args, own)
        folder = train.cache_folder(args, selected, sources)
        if (folder / "cache.json").exists():
            train.log(f"{name}: cache of {len(selected):,} stands exists: {folder}")
        else:
            train.log(f"{name}: building the cache of {len(selected):,} stands in {folder}")
            train.build_cache(selected, folder)
    return 0


def command_predict(own):
    name = own.set
    runs = member_runs(own.ensemble, own.members)
    members = predict.load_members([str(r) for r in runs], own.members)
    out, args, roster, sources = roster_and_args(own, members[0]["config"])
    if members[0]["data"]["sources"].get("roster_sha256") != sources.get("roster_sha256"):
        raise SystemExit("This roster is not the one the members were trained on")
    target = out / name
    if (target / "predictions.npz").exists():
        raise SystemExit(f"{target} already holds predictions; a stand set is scored once")
    if name != "validation" and not own.rehearsal and not gate_passed(out):
        raise SystemExit(f"The {name} stands are read only after the validation gate has passed ({out / 'gate.json'})")
    if name not in ("validation", "calibration") and not (out / "calibration.json").exists():
        raise SystemExit(f"The {name} stands are scored only after the correction is frozen: {out / 'calibration.json'} does not exist")
    selected = stand_set(roster, name, args, own)
    held_out_sha256 = None
    if name == "used" and not own.rehearsal:
        held_out_sha256 = train.sha256_file(Path(own.held_out_ids))
        for run, member in zip(runs, members):
            if member["data"]["selection"].get("fit_exclude_ids_sha256") != held_out_sha256:
                raise SystemExit(f"{run} was not trained with exactly these stands left out (--fit-exclude-ids {own.held_out_ids}); "
                                 "they cannot be scored as held out")
    folder = train.cache_folder(args, selected, sources)
    if not (folder / "cache.json").exists():
        train.log(f"{name}: building the cache of {len(selected):,} stands in {folder}")
        train.build_cache(selected, folder)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "test":  # written before the test labels meet a prediction; an earlier, interrupted opening stays on record
        opening = {"time": train.now(), "user": getpass.getuser(), "job": os.environ.get("SLURM_JOB_ID"),
                   "rehearsal": own.rehearsal, "calibration_sha256": train.sha256_file(out / "calibration.json")}
        if (out / "TEST_OPENED.json").exists():
            earlier = json.loads((out / "TEST_OPENED.json").read_text(encoding="utf-8"))
            opening["earlier_openings"] = [{k: v for k, v in earlier.items() if k != "earlier_openings"}, *earlier.get("earlier_openings", [])]
        train.write_json(out / "TEST_OPENED.json", opening)
    spec, config = members[0]["model_spec"], members[0]["config"]
    data = predict.prepare_data(folder, selected, device, spec, config)
    if held_out_sha256 is not None:  # every member left out as many stands as are scored here (those with a valid observation)
        left_out = {member["data"]["selection"].get("fit_left_out") for member in members}
        if left_out != {len(data)}:
            raise SystemExit(f"The members left {sorted(left_out)} stands out of fitting, but {len(data):,} held-out stands are to be scored")
    batches = predict.size_batches(data, np.arange(len(data)), size=128)
    order = np.concatenate(batches)
    y = data.y_numpy[order]
    outputs = [predict.member_outputs(member, data, batches, device) for member in members]
    mean = {key: np.mean([o[key] for o in outputs], axis=0) for key in ("composition", "dominant", "purity")}
    kept = data.kept.iloc[order]
    attributes = {a: np.asarray(kept[a].astype(str).to_numpy(), dtype=str) for a in ATTRIBUTES if a in kept.columns}
    blocks = stand_blocks(own.cells_reference, data.ids, data.tiles) if own.cells_reference else None
    if blocks is not None:
        attributes["block"] = blocks[order]
    target.mkdir(parents=True, exist_ok=True)
    result = {"set": name, "rehearsal": own.rehearsal, "stands": int(len(order)), "stands_without_any_valid_observation": int(data.no_observation),
              "device": str(device), "roster_sha256": sources.get("roster_sha256"), "weights": [m["weights"] for m in members],
              "held_out_ids_sha256": held_out_sha256,
              "uncorrected": calibration.summary(mean["composition"], y),
              "members_uncorrected": {r.name: calibration.summary(o["composition"], y) for r, o in zip(runs, outputs)}}
    train.write_json(target / "metrics.json", result)
    save_npz(target / "predictions.npz", stand_id=data.ids[order], y=y, cells=data.count_numpy[order],
             runs=np.array([str(r) for r in runs]),
             composition=mean["composition"].astype(np.float32), dominant=mean["dominant"].astype(np.float32),
             purity=mean["purity"].astype(np.float32),
             member_composition=np.stack([o["composition"] for o in outputs]).astype(np.float32), **attributes)
    u = result["uncorrected"]
    train.log(f"{name}: {u['stands']:,} stands | share error {u['share_error_pp']:.2f} pp uncorrected | members "
              + ", ".join(f"{m['share_error_pp']:.2f}" for m in result["members_uncorrected"].values()))
    return 0


def command_gate(own):
    out = output_folder(own)
    metrics = json.loads((out / "validation" / "metrics.json").read_text(encoding="utf-8"))
    ensemble = metrics["uncorrected"]["share_error_pp"]
    worst = max(m["share_error_pp"] for m in metrics["members_uncorrected"].values())
    passed = ensemble <= own.max_ensemble and worst <= own.max_member
    record = {"validation_ensemble_pp": ensemble, "worst_member_pp": worst, "max_ensemble_pp": own.max_ensemble,
              "max_member_pp": own.max_member, "passed": passed, "time": train.now(), "job": os.environ.get("SLURM_JOB_ID")}
    train.append_jsonl(out / "gate_history.jsonl", record)  # every run of the gate stays on record
    train.write_json(out / "gate.json", record)
    train.log(f"gate: validation ensemble {ensemble:.2f} pp (limit {own.max_ensemble}), worst member {worst:.2f} pp (limit {own.max_member}): "
              + ("passed" if passed else "NOT passed; the reserved stands stay unread"))
    return 0 if passed else 1


def load_set(out, name, file="predictions.npz"):
    z = np.load(out / name / file, allow_pickle=False)
    return {key: z[key] for key in z.files}


def baselines_of(out, name, hashes=None):
    """{baseline name: its predictions aligned to the set's stand order} for the baseline files present.

    hashes: {name: sha256 of the model that was calibrated}; a file from another model is refused.
    """
    stands = load_set(out, name)["stand_id"].astype(str)
    found = {}
    for path in sorted(q for q in (out / name).glob("baseline_*.npz") if not q.name.endswith(".tmp.npz")):
        z = np.load(path, allow_pickle=False)
        label = path.stem.removeprefix("baseline_")
        position = pd.Series(np.arange(len(z["stand_id"])), index=z["stand_id"].astype(str))
        if len(position) != len(stands) or not position.index.is_unique or set(position.index) != set(stands):
            raise SystemExit(f"{path} does not hold exactly the stands of {name}")
        if hashes is not None and label in hashes and str(z["model_sha256"]) != hashes[label]:
            raise SystemExit(f"{path} comes from another model than the one whose correction was fitted on calibration")
        found[label] = z["composition"][position.loc[stands].to_numpy()].astype(np.float64)
    return found


def baseline_hashes(out, name):
    return {q.stem.removeprefix("baseline_"): str(np.load(q, allow_pickle=False)["model_sha256"])
            for q in sorted((out / name).glob("baseline_*.npz")) if not q.name.endswith(".tmp.npz")}


def command_calibrate(own):
    from sklearn.ensemble import HistGradientBoostingRegressor
    import joblib

    out = output_folder(own)
    if (out / "calibration.json").exists():
        raise SystemExit(f"{out / 'calibration.json'} exists; the correction is fitted once")
    if (out / "TEST_OPENED.json").exists():
        raise SystemExit("The test stands have been opened; the correction cannot be fitted any more")
    if not own.rehearsal and not gate_passed(out):
        raise SystemExit("The validation gate has not passed; the correction is not fitted")
    data = load_set(out, "calibration")
    shares, y = data["composition"].astype(np.float64), data["y"].astype(np.float64)
    penalties = sorted({float(p) for p in own.also.split(",") if p} | {own.penalty})
    corrections = {}
    for penalty in penalties:
        fitted = calibration.fit_correction(shares, y, penalty)
        corrected = calibration.apply_correction(fitted, shares)
        corrections[f"{penalty:g}"] = {**fitted, "on_calibration": calibration.summary(corrected, y)}
        train.log(f"penalty {penalty:g}: share error {corrections[f'{penalty:g}']['on_calibration']['share_error_pp']:.2f} pp, false-pure "
                  f"{corrections[f'{penalty:g}']['on_calibration']['false_pure_percent']:.2f} % on calibration; power {fitted['power']:.3f}, "
                  "thresholds " + " ".join(f"{t:.2f}" for t in fitted["thresholds_pp"]))
    primary = corrections[f"{own.penalty:g}"]
    crossed = calibration.cross_fitted(shares, y, own.penalty)
    # every other predictor gets its own correction, fitted on the same stands with the same penalty
    first = data["member_composition"][0].astype(np.float64)
    others = {"first_member": first, **{f"baseline_{k}": v for k, v in baselines_of(out, "calibration").items()}}
    own_corrections = {}
    for label, predicted in others.items():
        fitted = calibration.fit_correction(predicted, y, own.penalty)
        own_corrections[label] = {**fitted, "uncorrected_on_calibration": calibration.summary(predicted, y),
                                  "on_calibration": calibration.summary(calibration.apply_correction(fitted, predicted), y)}
        train.log(f"{label}: {own_corrections[label]['uncorrected_on_calibration']['share_error_pp']:.2f} pp uncorrected, "
                  f"{own_corrections[label]['on_calibration']['share_error_pp']:.2f} pp with its own correction, on calibration")

    # expected error of the corrected prediction, from label-free outputs; cross-fitted for its own check
    corrected = calibration.apply_correction(primary, shares)
    features = calibration.confidence_features(shares, data["dominant"].astype(np.float64), data["purity"].astype(np.float64))
    error = calibration.share_error(corrected, y)

    def new_estimator():
        return HistGradientBoostingRegressor(loss="squared_error", max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                             min_samples_leaf=100, random_state=0)

    fold = np.random.default_rng(20261201).integers(0, 5, len(y))
    held = np.zeros(len(y))
    for k in range(5):
        held[fold == k] = new_estimator().fit(features[fold != k], error[fold != k]).predict(features[fold == k])
    joblib.dump(new_estimator().fit(features, error), out / "confidence.joblib")
    result = {"fitted_on": "half A of the unseen validation stands (rehearsal)" if own.rehearsal else "calibration", "rehearsal": own.rehearsal,
              "stands": int(len(y)), "predictions_sha256": train.sha256_file(out / "calibration" / "predictions.npz"),
              "primary_penalty": own.penalty, "corrections": corrections, "uncorrected_on_calibration": calibration.summary(shares, y),
              "primary_cross_fitted_on_calibration": calibration.summary(crossed, y), "own_corrections": own_corrections,
              "baseline_models_sha256": baseline_hashes(out, "calibration"),
              "confidence": {"file": "confidence.joblib", "features": list(calibration.CONFIDENCE_FEATURES),
                             "target": "share error of the corrected prediction, pp",
                             "cross_fitted_spearman": rank_correlation(held, error)},
              "time": train.now()}
    train.write_json(out / "calibration.json", result)
    train.log(f"calibration frozen: {out / 'calibration.json'} (primary penalty {own.penalty:g}; cross-fitted "
              f"{result['primary_cross_fitted_on_calibration']['share_error_pp']:.2f} pp against {primary['on_calibration']['share_error_pp']:.2f} in-sample)")
    return 0


def rank_correlation(a, b):
    """Spearman correlation; None when one side is constant."""
    ranks = [pd.Series(v).rank().to_numpy() for v in (a, b)]
    if min(r.std() for r in ranks) == 0:
        return None
    return float(np.corrcoef(ranks[0], ranks[1])[0, 1])


def interval(values, clusters=None, resamples=1000, seed=20261201):
    """95 % bootstrap interval of the mean: over stands, or over whole clusters (counties) when given."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=np.float64)
    if clusters is None:
        means = values[rng.integers(0, len(values), (resamples, len(values)))].mean(axis=1)
    else:
        names, index = np.unique(clusters, return_inverse=True)
        sums, counts = np.bincount(index, weights=values), np.bincount(index)
        draws = rng.integers(0, len(names), (resamples, len(names)))
        means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def intervals(prefix, values, data):
    """Intervals over stands, over 5 km squares and (with at least ten of them) over counties, with the cluster counts."""
    result = {f"{prefix}_stands": interval(values)}
    for key, name, least in (("block", "squares_5km", 10), ("county", "counties", 10)):
        if key in data:
            clusters = len(np.unique(data[key]))
            result[f"{name}_count"] = int(clusters)
            if clusters >= least:
                result[f"{prefix}_{name}"] = interval(values, data[key])
    return result


def describe(shares, data, with_groups=True):
    """Headline numbers, intervals, per-species figures and subgroup share errors of one set of predictions."""
    y = data["y"].astype(np.float64)
    error = calibration.share_error(shares, y)
    result = calibration.summary(shares, y)
    result.update(intervals("share_error_interval", error, data))
    if "area_ha" in data:
        area = data["area_ha"].astype(np.float64)
        result["share_error_area_weighted_pp"] = float((error * area).sum() / area.sum())
    difference = 100.0 * (shares - y)
    spread = ((100.0 * (y - y.mean(axis=0))) ** 2).sum(axis=0)
    result["per_species"] = {s: {"rmse_pp": float(np.sqrt((difference[:, k] ** 2).mean())), "bias_pp": float(difference[:, k].mean()),
                                 "r2": float(1.0 - (difference[:, k] ** 2).sum() / spread[k]) if spread[k] > 0 else None}
                             for k, s in enumerate(calibration.SPECIES)}
    if not with_groups:
        return result
    groups = {"cells": {f"{lo}-{hi}": (data["cells"] >= lo) & (data["cells"] <= hi) for lo, hi in CELL_CLASSES},
              "largest_register_share": {"below 0.4": y.max(1) < 0.4, "0.4-0.6": (y.max(1) >= 0.4) & (y.max(1) < 0.6),
                                         "0.6-0.8": (y.max(1) >= 0.6) & (y.max(1) < 0.8), "0.8 and above": y.max(1) >= 0.8}}
    for attribute in ("county", "growth_stage", "target_status"):
        if attribute in data:
            groups[attribute] = {str(v): data[attribute] == v for v in np.unique(data[attribute])}
    if "fresh_holdout_blocked" in data:  # stands that earlier work used are in fit and validation only
        seen = np.isin(data["fresh_holdout_blocked"], ["True", "true", "1"])
        groups["used_in_earlier_work"] = {"no": ~seen, "yes": seen}
    if "inventory_date" in data:
        year = np.array([str(d)[:4] for d in data["inventory_date"]])
        groups["inventory_year"] = {v: year == v for v in np.unique(year)}
        if "growth_stage" in data:
            groups["stage_and_inventory_year"] = {f"{s} {v}": (data["growth_stage"] == s) & (year == v)
                                                  for s in np.unique(data["growth_stage"]) for v in np.unique(year)}
    result["groups"] = {g: {k: {"stands": int(m.sum()), "share_error_pp": float(error[m].mean())} for k, m in masks.items() if m.any()}
                        for g, masks in groups.items()}
    return result


def paired(a, b, data):
    """Mean difference of the share errors of two predictors on the same stands, with intervals."""
    y = data["y"].astype(np.float64)
    difference = calibration.share_error(a, y) - calibration.share_error(b, y)
    return {"difference_pp": float(difference.mean()), **intervals("interval", difference, data)}


def merged(parts):
    """Two scored sets as one: stand-wise arrays concatenated, member arrays along the stand axis."""
    stands = [len(part["y"]) for part in parts]
    out = {}
    for key in parts[0]:
        if any(key not in part for part in parts):
            continue
        if key == "member_composition":
            out[key] = np.concatenate([part[key] for part in parts], axis=1)
        elif all(len(part[key]) == n for part, n in zip(parts, stands)):
            out[key] = np.concatenate([part[key] for part in parts])
    return out


def command_report(own):
    import joblib

    out = output_folder(own)
    frozen = json.loads((out / "calibration.json").read_text(encoding="utf-8"))
    primary = f"{frozen['primary_penalty']:g}"
    members = predict.load_members([str(r) for r in member_runs(own.ensemble, own.members)], own.members)
    prior = np.asarray(members[0]["priors"]["composition_prior"], dtype=np.float64)
    estimator = joblib.load(out / "confidence.joblib")
    report = {"ensemble": str(own.ensemble), "members": own.members, "rehearsal": own.rehearsal, "primary_penalty": frozen["primary_penalty"],
              "calibration_sha256": train.sha256_file(out / "calibration.json"), "time": train.now(), "sets": {}}
    loaded = {}
    for name in SETS:
        if (out / name / "predictions.npz").exists():
            loaded[name] = (load_set(out, name), baselines_of(out, name, frozen.get("baseline_models_sha256")))
    if "used" in loaded and not own.rehearsal:
        # a baseline may be compared on the used stands only if it, too, was fitted without them
        held_out = json.loads((out / "used" / "metrics.json").read_text(encoding="utf-8"))["held_out_ids_sha256"]
        for path in sorted(q for q in (out / "used").glob("baseline_*.npz") if not q.name.endswith(".tmp.npz")):
            if str(np.load(path, allow_pickle=False)["fit_exclude_ids_sha256"]) != held_out:
                raise SystemExit(f"{path}: this baseline was not fitted with the held-out stands left out")
    if "test" in loaded and "used" in loaded:
        # the test stands together with the held-out stands that earlier work had used: the mix of all eligible stands
        (test, test_baselines), (used, used_baselines) = loaded["test"], loaded["used"]
        loaded["all_eligible"] = (merged([test, used]), {label: np.concatenate([test_baselines[label], used_baselines[label]])
                                                         for label in test_baselines if label in used_baselines})
    for name, (data, set_baselines) in loaded.items():
        shares, y = data["composition"].astype(np.float64), data["y"].astype(np.float64)
        corrected = calibration.apply_correction(frozen["corrections"][primary], shares)
        entry = {"uncorrected": describe(shares, data), "corrected": {}}
        for penalty, correction in frozen["corrections"].items():
            entry["corrected"][penalty] = describe(calibration.apply_correction(correction, shares), data, with_groups=penalty == primary)
        entry["fit_set_average_for_every_stand"] = describe(np.repeat(prior[None], len(y), axis=0), data, with_groups=False)
        entry["members_uncorrected_pp"] = [float(calibration.share_error(m.astype(np.float64), y).mean()) for m in data["member_composition"]]
        # the light single model: member 0 with its own correction
        first = data["member_composition"][0].astype(np.float64)
        first_corrected = calibration.apply_correction(frozen["own_corrections"]["first_member"], first)
        entry["first_member"] = {"uncorrected": describe(first, data, with_groups=False), "corrected": describe(first_corrected, data, with_groups=False),
                                 "ensemble_minus_first_member_corrected": paired(corrected, first_corrected, data)}
        entry["baselines"] = {}
        for label, predicted in set_baselines.items():
            own_correction = frozen["own_corrections"].get(f"baseline_{label}")
            fixed = calibration.apply_correction(own_correction, predicted) if own_correction else None
            entry["baselines"][label] = {"uncorrected": describe(predicted, data, with_groups=False),
                                         "corrected": describe(fixed, data, with_groups=False) if own_correction else None,
                                         "ensemble_minus_baseline_uncorrected": paired(shares, predicted, data),
                                         "ensemble_minus_baseline_corrected": paired(corrected, fixed, data) if own_correction else None}
        error = calibration.share_error(corrected, y)
        expected = estimator.predict(calibration.confidence_features(shares, data["dominant"].astype(np.float64), data["purity"].astype(np.float64)))
        order = np.argsort(expected)
        entry["expected_error"] = {"spearman": rank_correlation(expected, error),
                                   "deciles": [{"expected_pp": float(expected[part].mean()), "observed_pp": float(error[part].mean())}
                                               for part in np.array_split(order, 10)],
                                   "most_confident": {f"{int(100 * f)} %": float(error[order[:int(f * len(order))]].mean()) for f in (0.25, 0.5, 0.75, 1.0)}}
        if "growth_stage" in data and "target_status" in data and name in ("benchmark", "blocks"):
            later = np.isin(data["growth_stage"], LATER_STAGES) & (data["target_status"] == "usable")
            subset = {key: value[later] for key, value in data.items() if len(value) == len(y)}
            entry["later_stage_with_usable_label"] = {
                "uncorrected": describe(shares[later], subset, with_groups=False), "corrected": describe(corrected[later], subset, with_groups=False),
                "baselines": {label: {"uncorrected": describe(predicted[later], subset, with_groups=False),
                                      "ensemble_minus_baseline_uncorrected": paired(shares[later], predicted[later], subset)}
                              for label, predicted in set_baselines.items()}}
        report["sets"][name] = entry
        u, c = entry["uncorrected"], entry["corrected"][primary]
        train.log(f"{name:12s} {u['stands']:6,} stands | uncorrected {u['share_error_pp']:.2f} pp | corrected {c['share_error_pp']:.2f} pp "
                  f"[{c['share_error_interval_stands'][0]:.2f}, {c['share_error_interval_stands'][1]:.2f}] | false-pure "
                  f"{u['false_pure_percent']:.2f} -> {c['false_pure_percent']:.2f} % | dominant {c['dominant_accuracy_percent']:.1f} % | "
                  f"one model {entry['first_member']['corrected']['share_error_pp']:.2f} | fit average {entry['fit_set_average_for_every_stand']['share_error_pp']:.1f}"
                  + "".join(f" | {label} {b['uncorrected']['share_error_pp']:.2f}" + (f" -> {b['corrected']['share_error_pp']:.2f}" if b["corrected"] else "")
                            for label, b in entry["baselines"].items()))
    train.write_json(out / "final_metrics.json", report)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def common(sub, data=True, members=True):
        sub.add_argument("--ensemble", required=True, help="folder with member_00_seed*, member_01_seed*, ...")
        if members:
            sub.add_argument("--members", type=int, required=True)
        sub.add_argument("--rehearsal", action="store_true", help="use halves of validation instead of the reserved stands; write to <ensemble>/rehearsal")
        if data:
            sub.add_argument("--roster", required=True)
            sub.add_argument("--cache-root", required=True)
            sub.add_argument("--benchmark-ids", help="text file with the stand IDs of the benchmark, one per line")
            sub.add_argument("--held-out-ids", help="text file with the stand IDs the members left out of fitting (train.py --fit-exclude-ids)")

    sub = commands.add_parser("sets")
    common(sub, members=False)
    sub = commands.add_parser("prepare")
    common(sub, members=False)
    sub.add_argument("--sets", default="validation,calibration,test,used,benchmark,blocks,young")
    sub = commands.add_parser("predict")
    common(sub)
    sub.add_argument("--set", choices=SETS, required=True)
    sub.add_argument("--cells-reference", help="folder with the planner's cells_<tile>.parquet (stand_id, x, y): gives every stand its "
                                               "5 km square, for intervals that respect neighbouring stands")
    sub = commands.add_parser("gate")
    common(sub, data=False)
    sub.add_argument("--max-ensemble", type=float, required=True, help="largest accepted validation share error of the ensemble, pp")
    sub.add_argument("--max-member", type=float, required=True, help="largest accepted validation share error of a member, pp")
    sub = commands.add_parser("calibrate")
    common(sub, data=False)
    sub.add_argument("--penalty", type=float, required=True, help="the primary false-pure penalty")
    sub.add_argument("--also", default="", help="further penalties to fit and report, comma-separated")
    sub = commands.add_parser("report")
    common(sub, data=False)
    own = parser.parse_args(argv)
    if own.command in ("sets", "prepare", "predict") and not own.rehearsal:
        wanted = SETS if own.command == "sets" else getattr(own, "sets", getattr(own, "set", "")).split(",")
        if "benchmark" in wanted and not own.benchmark_ids:
            raise SystemExit("--benchmark-ids is needed for the benchmark")
        if "used" in wanted and not own.held_out_ids:
            raise SystemExit("--held-out-ids is needed for the used set")
    return {"sets": command_sets, "prepare": command_prepare, "predict": command_predict, "gate": command_gate, "calibrate": command_calibrate,
            "report": command_report}[own.command](own)


if __name__ == "__main__":
    sys.exit(main())
