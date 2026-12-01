#!/usr/bin/env python3
"""Validation predictions and metrics of finished training runs, alone and averaged as an ensemble.

Each run folder must hold model_final.pt (written by train.py when a run finishes). The stands
are the eligible validation rows of the roster; calibration and test rows are never loaded, as in
train.py. The runs must have been trained on the same roster with the same recipe and inputs;
only the seed may differ, unless --mixed is given (then width, extra layers and left-out fit stands
may differ too). --members N refuses to score anything but exactly N runs, so that a failed member
cannot go unnoticed.

    .venv/bin/python rocket/predict.py --roster ROSTER --cache-root CACHE --out OUT_FOLDER [--members N] RUN_DIR [RUN_DIR ...]

Writes OUT_FOLDER/metrics.json (every member, and the average of the first 1, 2, ... members) and
OUT_FOLDER/predictions.npz (stand_id, y, the averaged composition, each member's composition and
the run folders in that order).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rocket"))
import train  # noqa: E402
from sat2puu.model import OpticalCompositionModel  # noqa: E402

# the stands the runs were trained with: copied from the first member's config into the selection
SELECTION_KEYS = ("tiles", "eligible_column", "stage_column", "allowed_stages", "protected_column", "allow_pilot_roster", "exclude_ids",
                  "technical_split", "technical_validation_fraction", "max_stands", "seed")


def load_members(runs, members=None, mixed=False):
    """The model_final.pt of every run, after checking that the runs belong together."""
    missing = [run for run in runs if not (Path(run) / "model_final.pt").exists()]
    if missing or (members and len(runs) != members):
        raise SystemExit(f"Expected {members or len(runs)} finished runs, got {len(runs)} with {len(missing)} unfinished: {missing}")
    loaded = [torch.load(Path(run) / "model_final.pt", map_location="cpu", weights_only=False) for run in runs]
    spec = loaded[0]["model_spec"]
    config = loaded[0]["config"]
    may_differ = {"seed", "run_dir", "resume", "threads", "device", "checkpoint_every", "log_every", "stop_after_steps",
                  "cache_root", "prepare_only", "patience"} | ({"hidden", "fit_exclude_ids", "extra_layers"} if mixed else set())
    # options that are not in the config of older runs, with the value that means "as before"
    absent = {"one_date_per_window": False, "stop_on_average": False, "cell_coverage": False, "compact_inputs": False, "extra_layers": "0,0,0"}
    for run, member in zip(runs, loaded):
        for key in ("cell_inside", "one_date_per_window", "compact_inputs"):
            if member["model_spec"].get(key, False) != spec.get(key, False):
                raise SystemExit(f"{run} was trained with a different {key} than {runs[0]}")
        if member["data"]["sources"].get("roster_sha256") != loaded[0]["data"]["sources"].get("roster_sha256"):
            raise SystemExit(f"{run} was trained on a different roster than {runs[0]}")
        different = sorted(key for key in set(config) | set(member["config"])
                           if key not in may_differ and member["config"].get(key, absent.get(key)) != config.get(key, absent.get(key)))
        if different:
            raise SystemExit(f"{run} differs from {runs[0]} in {different}; pass --mixed only for a study of mixed members")
    return loaded


def selection_args(roster, cache_root, out, config):
    """train.py arguments that select the same stands and inputs as the runs' own config."""
    args = train.parse_args(["--roster", str(roster), "--cache-root", str(cache_root), "--run-dir", str(out)])
    for key in SELECTION_KEYS:
        setattr(args, key, config[key])
    return args


def prepare_data(folder, selected, device, spec, config):
    """The selected stands on the device, with the same input options as the trained runs."""
    data = train.StandData(folder, selected, device, compact=spec.get("compact_inputs", False))
    if spec.get("one_date_per_window", False):
        data.keep_one_date_per_window()
    if spec.get("cell_inside", False):
        data.load_inside(config["cells_dir"], "coverage" if spec["cell_inside"] == "coverage" else "full_inside")
    return data


def size_batches(data, index, size=256):
    """Batches of the given stand rows, sorted by cell count so that little is padding."""
    by_size = index[np.argsort(data.count_numpy[index], kind="stable")]
    return [by_size[start:start + size] for start in range(0, len(by_size), size)]


def member_outputs(member, data, batches, device):
    """One member's composition, dominant and purity outputs for the stands of `batches`, in that order."""
    priors, member_spec = member["priors"], member["model_spec"]
    model = OpticalCompositionModel("optical_mean", priors["composition_prior"], priors["dominant_prior"], priors["purity_prior"],
                                    hidden=member_spec["hidden"], cell_inside=member_spec.get("cell_inside", False),
                                    compact=member_spec.get("compact_inputs", False),
                                    extra_layers=member_spec.get("extra_layers", (0, 0, 0))).to(device)
    model.load_state_dict(member["model"])
    model.eval()
    data.use_scaler(member["scaler"])
    parts = {"composition": [], "dominant": [], "purity": []}
    with torch.inference_mode():
        for index in batches:
            x, mask, dates, _, inside = data.batch(index)
            composition, aux = model(x, mask, dates, return_aux=True, inside=inside)
            parts["composition"].append(composition.float().cpu().numpy())
            parts["dominant"].append(aux["dominant"].float().cpu().numpy())
            parts["purity"].append(aux["purity"].float().cpu().numpy())
    return {key: np.concatenate(value).astype(np.float64) for key, value in parts.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--roster", required=True)
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--members", type=int, help="the number of runs the ensemble must have")
    parser.add_argument("--mixed", action="store_true", help="allow members that differ in width, --extra-layers or --fit-exclude-ids")
    parser.add_argument("runs", nargs="+", help="run folders with model_final.pt")
    own = parser.parse_args(argv)
    members = load_members(own.runs, own.members, own.mixed)
    spec, config = members[0]["model_spec"], members[0]["config"]
    if own.threads:
        torch.set_num_threads(own.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(own.out)
    out.mkdir(parents=True, exist_ok=True)

    # the same selection and input preparation as the training runs
    args = selection_args(own.roster, own.cache_root, out, config)
    roster, sources, _ = train.load_roster(args)
    selected, _ = train.select_stands(roster, args)
    data = prepare_data(train.cache_folder(args, selected, sources), selected, device, spec, config)
    batches = size_batches(data, np.flatnonzero(data.kept["role"].to_numpy() == "validation"))
    order = np.concatenate(batches)
    y = data.y_numpy[order]
    train.log(f"{len(order):,} validation stands on {device}; {len(members)} run(s)")

    outputs = []
    seconds = []
    for member in members:
        started = time.perf_counter()
        outputs.append(member_outputs(member, data, batches, device))
        seconds.append(round(time.perf_counter() - started, 1))

    def scored(first):
        mean = {key: np.mean([o[key] for o in outputs[:first]], axis=0) for key in ("composition", "dominant", "purity")}
        return train.validation_metrics(y, mean["composition"], mean["dominant"], mean["purity"])

    result = {"stands": int(len(order)), "weights": [m["weights"] for m in members], "device": str(device),
              "model_spec": [{key: m["model_spec"].get(key) for key in ("hidden", "extra_layers", "cell_inside", "compact_inputs")} for m in members],
              "seconds_per_member": seconds,
              "members": {str(run): train.validation_metrics(y, o["composition"], o["dominant"], o["purity"]) for run, o in zip(own.runs, outputs)},
              "average_of_first": {str(n): scored(n) for n in range(1, len(outputs) + 1)}}
    train.write_json(out / "metrics.json", result)
    np.savez_compressed(out / "predictions.npz", stand_id=data.ids[order], y=y, cells=data.count_numpy[order],
                        runs=np.array([str(run) for run in own.runs]),  # the order of member_composition
                        composition=np.mean([o["composition"] for o in outputs], axis=0).astype(np.float32),
                        dominant=np.mean([o["dominant"] for o in outputs], axis=0).astype(np.float32),
                        purity=np.mean([o["purity"] for o in outputs], axis=0).astype(np.float32),
                        member_composition=np.stack([o["composition"] for o in outputs]).astype(np.float32))
    for run, metrics in result["members"].items():
        train.log(f"{Path(run).name}: half-L1 {metrics['half_l1_pp']:.2f} pp | argmax accuracy {100 * metrics['composition_argmax_accuracy']:.2f} %")
    for n, metrics in result["average_of_first"].items():
        train.log(f"average of the first {n}: half-L1 {metrics['half_l1_pp']:.2f} pp | argmax accuracy "
                  f"{100 * metrics['composition_argmax_accuracy']:.2f} % | false-pure {100 * metrics['strict_mixed_false_pure_rate']:.2f} %")
    return 0


if __name__ == "__main__":
    sys.exit(main())
