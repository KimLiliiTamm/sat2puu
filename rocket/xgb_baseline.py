#!/usr/bin/env python3
"""Gradient-boosting baselines on the stand feature tables of rocket/stand_features.py.

    fit      .venv/bin/python rocket/xgb_baseline.py fit --recipe liis|own --features FOLDER/training.npz --out MODEL_DIR
    predict  .venv/bin/python rocket/xgb_baseline.py predict --model MODEL_DIR --features FOLDER/<set>.npz --out FILE.npz

Recipe `liis` is the Sentinel-2 part of Liis's EXP076 as she ran it: seven independent regressors
on the shares in percent (400 trees, depth 6, learning rate 0.1, squared error, library defaults
otherwise), missing values replaced by the median of the fit stands, predictions clipped at zero
and renormalised. Her lidar-height and soil features are not available for the national stands,
and she fitted on training and validation stands together; here only the fit stands are used,
so that validation scores the baseline like the network.

Recipe `own` is the same kind of model tuned for this data: all features of the table, missing
values left to XGBoost, a lower learning rate with early stopping on the validation stands, and
a few settings tried (tree depth; independent regressors or one model trained on the shares with
a softmax); the one with the lowest validation share error is kept.

Both write MODEL_DIR/model.json (settings, columns, validation result) and the boosters, and
score the validation stands. predict writes stand_id, y and composition (shares summing to 1).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sat2puu import calibration  # noqa: E402

LIIS = {"max_depth": 6, "learning_rate": 0.1, "objective": "reg:squarederror", "seed": 42}
OWN_SETTINGS = [{"kind": "regressors", "max_depth": 6}, {"kind": "regressors", "max_depth": 8}, {"kind": "regressors", "max_depth": 10},
                {"kind": "softmax", "max_depth": 8}]
OWN = {"learning_rate": 0.08, "subsample": 0.8, "colsample_bytree": 0.5, "min_child_weight": 5, "seed": 42}
MOST_ROUNDS, PATIENCE = 3000, 60


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def device_parameters():
    try:
        import torch
        cuda = torch.cuda.is_available()
    except ImportError:
        cuda = False
    return {"tree_method": "hist", "device": "cuda" if cuda else "cpu", "max_bin": 256}


def to_shares(raw):
    """Clip at zero and renormalise; a row of zeros becomes equal shares."""
    kept = np.clip(raw, 0, None)
    total = kept.sum(axis=1, keepdims=True)
    return np.where(total > 0, kept / np.where(total > 0, total, 1), 1.0 / raw.shape[1])


def softmax(margin):
    shifted = margin - margin.max(axis=1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=1, keepdims=True)


def soft_cross_entropy(predicted, matrix):
    """Gradient and hessian of the cross-entropy between softmax(margins) and the register shares."""
    y = matrix.get_label().reshape(predicted.shape)
    p = softmax(predicted)
    return p - y, np.maximum(2.0 * p * (1.0 - p), 1e-6)


def share_error_metric(predicted, matrix):
    y = matrix.get_label().reshape(predicted.shape)
    return "share_error", float(calibration.share_error(softmax(predicted), y).mean())


def fit_regressors(x_fit, y_fit, x_val, y_val, parameters, rounds, patience):
    """Seven regressors on the shares in percent. Returns (boosters, best rounds, validation shares)."""
    boosters, best, columns = [], [], []
    for k in range(y_fit.shape[1]):
        fit = xgb.QuantileDMatrix(x_fit, label=100.0 * y_fit[:, k], max_bin=parameters["max_bin"])
        val = xgb.QuantileDMatrix(x_val, label=100.0 * y_val[:, k], ref=fit)
        booster = xgb.train(parameters, fit, rounds, evals=[(val, "validation")] if patience else [],
                            early_stopping_rounds=patience or None, verbose_eval=False)
        used = booster.best_iteration + 1 if patience else rounds
        boosters.append(booster)
        best.append(int(used))
        columns.append(booster.predict(val, iteration_range=(0, used)))
    return boosters, best, to_shares(np.column_stack(columns))


def fit_softmax(x_fit, y_fit, x_val, y_val, parameters, rounds, patience):
    """One model with seven outputs per round, trained on the shares through a softmax."""
    fit = xgb.QuantileDMatrix(x_fit, label=y_fit, max_bin=parameters["max_bin"])
    val = xgb.QuantileDMatrix(x_val, label=y_val, ref=fit)
    settings = {**parameters, "num_target": y_fit.shape[1], "multi_strategy": "one_output_per_tree", "base_score": 0.0,
                "disable_default_eval_metric": True}
    booster = xgb.train(settings, fit, rounds, obj=soft_cross_entropy, custom_metric=share_error_metric, evals=[(val, "validation")],
                        early_stopping_rounds=patience, verbose_eval=False)
    used = booster.best_iteration + 1
    return [booster], [int(used)], softmax(booster.predict(val, iteration_range=(0, used), output_margin=True))


def predict_shares(folder, meta, x):
    matrix = xgb.DMatrix(x)
    boosters = []
    for name in meta["boosters"]:
        booster = xgb.Booster()
        booster.load_model(str(folder / name))
        boosters.append(booster)
    if meta["kind"] == "softmax":
        return softmax(boosters[0].predict(matrix, iteration_range=(0, meta["rounds"][0]), output_margin=True))
    return to_shares(np.column_stack([b.predict(matrix, iteration_range=(0, r)) for b, r in zip(boosters, meta["rounds"])]))


def model_sha256(folder, meta):
    """One checksum of a fitted baseline: its settings and every booster."""
    digest = hashlib.sha256()
    for name in ["model.json", *meta["boosters"]]:
        digest.update((Path(folder) / name).read_bytes())
    return digest.hexdigest()


def save_npz(path, **arrays):
    """Write an .npz file so that it exists only when it is complete."""
    path = Path(path)
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def features_of(table, meta):
    names = [str(n) for n in table["names"]]
    x = table["features"][:, [names.index(c) for c in meta["columns"]]].astype(np.float32)
    if meta.get("medians") is not None:  # the liis recipe: median of the fit stands where a value is missing
        medians = np.asarray(meta["medians"], dtype=np.float32)
        x = np.where(np.isnan(x), medians, x)
    return x


def command_fit(own):
    table = np.load(own.features, allow_pickle=False)
    names = [str(n) for n in table["names"]]
    role, y = table["role"], table["y"].astype(np.float64)
    fit, val = role == "fit", role == "validation"
    excluded = None
    if own.exclude_ids:  # stands that are held out of fitting, as for the network (train.py --fit-exclude-ids)
        listed = {line.strip() for line in Path(own.exclude_ids).read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")}
        held = np.isin(table["stand_id"].astype(str), list(listed)) & fit
        fit = fit & ~held
        excluded = {"stands": int(held.sum()), "sha256": hashlib.sha256(Path(own.exclude_ids).read_bytes()).hexdigest()}
    out = Path(own.out)
    out.mkdir(parents=True, exist_ok=True)
    base = device_parameters()
    log(f"{own.recipe}: {int(fit.sum()):,} fit and {int(val.sum()):,} validation stands on {base['device']}")
    if own.recipe == "liis":
        columns = names[:int(table["liis_columns"])]
        raw = table["features"][:, :len(columns)]
        keep = ~np.isnan(raw[fit]).all(axis=0)                       # her pipeline drops columns that are empty in training
        columns = [c for c, k in zip(columns, keep) if k]
        medians = np.nanmedian(raw[fit][:, keep], axis=0)
        meta = {"recipe": "liis", "kind": "regressors", "columns": columns, "medians": [float(m) for m in medians],
                "parameters": {**LIIS, **base}, "rounds_given": 400}
        x = features_of(table, meta)
        boosters, rounds, shares = fit_regressors(x[fit], y[fit], x[val], y[val], meta["parameters"], 400, 0)
        tried = []
    else:
        meta = {"recipe": "own", "columns": names, "medians": None}
        x = features_of(table, meta)
        tried, best = [], None
        for setting in OWN_SETTINGS:
            parameters = {**OWN, **base, "max_depth": setting["max_depth"]}
            started = time.perf_counter()
            fitter = fit_softmax if setting["kind"] == "softmax" else fit_regressors
            if setting["kind"] == "regressors":
                parameters["objective"] = "reg:squarederror"
            result = fitter(x[fit], y[fit], x[val], y[val], parameters, own.rounds, own.patience)
            error = float(calibration.share_error(result[2], y[val]).mean())
            tried.append({**setting, "validation_share_error_pp": error, "rounds": result[1], "seconds": round(time.perf_counter() - started)})
            log(f"own {setting}: validation share error {error:.2f} pp, rounds {result[1]}, {tried[-1]['seconds']} s")
            if best is None or error < best[0]:
                best = (error, setting, parameters, result)
        _, setting, parameters, (boosters, rounds, shares) = best
        meta.update(kind=setting["kind"], parameters=parameters, chosen=setting)
    meta["rounds"] = rounds
    meta["boosters"] = [f"booster_{k}.json" for k in range(len(boosters))]
    for name, booster in zip(meta["boosters"], boosters):
        booster.save_model(str(out / name))
    meta["validation"] = calibration.summary(shares, y[val])
    meta["tried"] = tried
    meta["fit_stands"], meta["xgboost"] = int(fit.sum()), xgb.__version__
    meta["features_version"] = str(table["features_version"])
    meta["fit_exclude_ids"] = excluded
    (out / "model.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    save_npz(out / "validation_predictions.npz", stand_id=table["stand_id"][val], y=table["y"][val], cells=table["cells"][val],
             composition=shares.astype(np.float32))
    v = meta["validation"]
    log(f"{own.recipe}: validation share error {v['share_error_pp']:.2f} pp | dominant species correct {v['dominant_accuracy_percent']:.1f} % | "
        f"false-pure {v['false_pure_percent']:.2f} % | {len(meta['columns'])} features | written to {out}")
    return 0


def command_predict(own):
    folder = Path(own.model)
    if Path(own.out).exists():
        raise SystemExit(f"{own.out} exists; a stand set is predicted once")
    meta = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    table = np.load(own.features, allow_pickle=False)
    if str(table["features_version"]) != meta["features_version"]:
        raise SystemExit(f"{own.features} has features of version {table['features_version']}, the model was fitted on {meta['features_version']}")
    shares = predict_shares(folder, meta, features_of(table, meta))
    Path(own.out).parent.mkdir(parents=True, exist_ok=True)
    save_npz(own.out, stand_id=table["stand_id"], y=table["y"], cells=table["cells"], composition=shares.astype(np.float32),
             recipe=np.array(meta["recipe"]), model_sha256=np.array(model_sha256(folder, meta)),
             fit_exclude_ids_sha256=np.array((meta.get("fit_exclude_ids") or {}).get("sha256", "")))
    log(f"{meta['recipe']}: {len(shares):,} stands predicted, written to {own.out}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("fit")
    sub.add_argument("--recipe", choices=("liis", "own"), required=True)
    sub.add_argument("--features", required=True, help="training.npz of rocket/stand_features.py")
    sub.add_argument("--out", required=True)
    sub.add_argument("--exclude-ids", help="text file with stand IDs to leave out of the fit (the held-out stands of the final run)")
    sub.add_argument("--rounds", type=int, default=MOST_ROUNDS, help="most boosting rounds of the own recipe")
    sub.add_argument("--patience", type=int, default=PATIENCE, help="early-stopping rounds of the own recipe")
    sub = commands.add_parser("predict")
    sub.add_argument("--model", required=True)
    sub.add_argument("--features", required=True)
    sub.add_argument("--out", required=True)
    own = parser.parse_args(argv)
    return {"fit": command_fit, "predict": command_predict}[own.command](own)


if __name__ == "__main__":
    sys.exit(main())
