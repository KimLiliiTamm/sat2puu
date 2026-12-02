"""Test-only export of the four members, the correction and the expected-error trees in the layout
model.js reads, the same as build_site.py writes (that is the real export; this one only lets the node
tests run without a built site).

    .venv/bin/python -m demo.web.test.export_model_for_tests [out folder, default demo/web/test/tmp/model]

model.json: {species, correction: {thresholds_pp, power}, members: [{file, tensors: [{name, shape, offset}],
scaler: {mean, scale, clip}}]}; offset counts float32 values from the start of the member's file. The
tensors are the whole state dict (parameters and the three prior buffers) in its own order.
expected_error.json: {baseline, features, trees: [{feature_idx, num_threshold, left, right,
missing_go_to_left, is_leaf, value}]}, one array per field and tree."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

from sat2puu import calibration
from sat2puu.model import SPECIES

DATA = Path(__file__).resolve().parents[3] / "data" / "final_ensemble"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "tmp" / "model"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    members = []
    for k, path in enumerate(sorted((DATA / "members").glob("*/model_final.pt"))):
        member = torch.load(path, map_location="cpu", weights_only=False)
        tensors, chunks, offset = [], [], 0
        for name, tensor in member["model"].items():
            values = tensor.detach().to(torch.float32).numpy().ravel()
            tensors.append({"name": name, "shape": list(tensor.shape), "offset": offset})
            chunks.append(values)
            offset += values.size
        np.concatenate(chunks).astype("<f4").tofile(OUT / f"member_{k}.bin")
        scaler = member["scaler"]
        members.append({"file": f"member_{k}.bin", "tensors": tensors, "scaler": {"mean": list(scaler["mean"]), "scale": list(scaler["scale"]), "clip": scaler["clip"]}})

    frozen = json.loads((DATA / "calibration.json").read_text(encoding="utf-8"))
    correction = frozen["corrections"][f"{frozen['primary_penalty']:g}"]
    model = {"species": list(SPECIES), "correction": {"thresholds_pp": correction["thresholds_pp"], "power": correction["power"]},
             "members": members}
    (OUT / "model.json").write_text(json.dumps(model), encoding="utf-8")

    estimator = joblib.load(DATA / "confidence.joblib")
    fields = ("feature_idx", "num_threshold", "left", "right", "missing_go_to_left", "is_leaf", "value")
    trees = [{f: predictor.nodes[f].tolist() for f in fields} for (predictor,) in estimator._predictors]
    trees_json = {"baseline": float(np.asarray(estimator._baseline_prediction).ravel()[0]),
                  "features": list(calibration.CONFIDENCE_FEATURES), "trees": trees}
    (OUT / "expected_error.json").write_text(json.dumps(trees_json), encoding="utf-8")

    # the plain trees must give what scikit-learn gives
    rng = np.random.default_rng(0)
    shares = rng.dirichlet(np.full(7, 0.5), 2000)
    dominant = rng.dirichlet(np.full(7, 0.5), 2000)
    features = calibration.confidence_features(shares, dominant, rng.random(2000))
    plain = []
    for row in features:
        total = trees_json["baseline"]
        for tree in trees:
            node = 0
            while not tree["is_leaf"][node]:
                node = tree["left"][node] if row[tree["feature_idx"][node]] <= tree["num_threshold"][node] else tree["right"][node]
            total += tree["value"][node]
        plain.append(total)
    print(f"members {len(members)}, trees {len(trees)}, largest tree difference {np.abs(np.array(plain) - estimator.predict(features)).max():.2e}, "
          f"written to {OUT}")


if __name__ == "__main__":
    main()
