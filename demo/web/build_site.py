"""Export the data of the static site into dist/data/ (see demo/web/SPEC.md, section "Data files").

    .venv/bin/python -m demo.web.build_site

Everything comes from data/final_ensemble/: store.sqlite (through sqlite3 and demo.store), the
members' model_final.pt, calibration.json, confidence.joblib, final_metrics.json and scenes_2025.json.
Only dist/data/ is replaced; the page files and vendor/ in dist/ belong to another step.

Only the public sets (test, validation, calibration, young) are exported. A stand that is only in
benchmark or blocks is left out, the role "protected" becomes "not used", and the model files carry
weights, scaler, priors and the one correction, nothing of the training configuration. There is no
file of the roster's roles: it would show which 5 km squares hold no training, validation or test
stand at all. The site's badges exist only for the stands it has results for.

Files written (all JSON compact, little-endian binaries):
    meta.json                 /api/meta of demo/server.py, plus sets [{name, stands}] and squares [[x, y], ...]
    overview_<set>.json       demo.store.overview(set) for each public set
    squares/<x>_<y>.json      the scored stands of one 5 km square (fields in square_stand below)
    index.bin, index.json     all exported stands sorted by id, column blocks (layout in index.json)
    peers.json                per register species count 1-5: test stands and 1,001 quantiles of their share error
    scenes_2025.json          copied
    model/model.json, model/member_<k>.bin, model/expected_error.json
"""

import json
import math
import shutil
import sqlite3
import time
from pathlib import Path

import joblib
import numpy as np
import shapely
import torch
from shapely.geometry import mapping

from demo import server, store
from sat2puu import calibration
from sat2puu.model import LIVE_FEATURES, OpticalCompositionModel

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/final_ensemble"
OUT = ROOT / "dist/data"
FIXTURE = Path(__file__).resolve().parent / "test/fixtures/stand_11119229.json"

PUBLIC_SETS = ["test", "validation", "calibration", "young"]  # the server's order without benchmark and blocks
SET_BITS = {name: 1 << k for k, name in enumerate(PUBLIC_SETS)}  # test 1, validation 2, calibration 4, young 8
SPECIES = list(store.SPECIES)
POLYGON_DECIMALS = 3  # the register gives millimetres for most vertices (checked in the build)
FORBIDDEN = ["/users/", "/gpfs/", "osvald", "@", "einroos", "kimlilii", "miamelan", "liis"]
MAX_FILE_BYTES = 25 * 1024 * 1024


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False), encoding="utf-8")


def rounded(values, digits=6):
    return [round(float(v), digits) for v in values]


def f64(blob):
    return np.frombuffer(blob, dtype="<f8")


def public_role(role):
    return "not used" if role == "protected" else role


# ---------------------------------------------------------------- scored stands


def scored_stands():
    """{stand_id: everything a square file holds about the stand}, plus its index fields, for every
    stand in at least one public set. The stored values do not depend on the set, so the first row counts."""
    query = f"""
        select s.stand_id, s.set_name, s.register, s.corrected, s.members, s.baseline_liis_corrected, s.baseline_own_corrected,
               s.error_pp, s.error_liis_pp, s.error_own_pp, s.expected_error_pp, s.dominant_register, s.dominant_predicted,
               s.cells, s.usable_dates, s.stage, s.area_ha, s.inventory_date, s.county, s.tile,
               g.square_x, g.square_y, g.lon, g.lat, r.role, r.eligible, r.protected, r.held_out, n.wkb
        from scored s join scored_geometry g on g.stand_id = s.stand_id join snapshot n on n.stand_id = s.stand_id
                      join roster r on r.stand_id = s.stand_id
        where s.set_name in ({','.join('?' * len(PUBLIC_SETS))})
        order by s.stand_id"""
    stands = {}
    with store.connect() as connection:
        rows = connection.execute(query, PUBLIC_SETS).fetchall()
        expected_count = connection.execute(f"select count(distinct stand_id) from scored where set_name in ({','.join('?' * len(PUBLIC_SETS))})",
                                            PUBLIC_SETS).fetchone()[0]
    for row in rows:
        (stand_id, set_name, register, corrected, members, thesis, own, error, error_thesis, error_own, expected, dominant_register,
         dominant_predicted, cells, usable_dates, stage, area_ha, inventory_date, county, tile,
         square_x, square_y, lon, lat, role, eligible, protected, held_out, wkb) = row
        if stand_id in stands:
            stands[stand_id]["stand"]["sets"].append(set_name)
            continue
        geometry = shapely.from_wkb(wkb)
        parts = mapping(geometry)["coordinates"]
        if geometry.geom_type == "Polygon":
            parts = [parts]
        polygon = [[[[round(x, POLYGON_DECIMALS), round(y, POLYGON_DECIMALS)] for x, y in ring] for ring in part] for part in parts]
        stand = {
            "id": stand_id, "sets": [set_name], "role": public_role(store.role_of(role, eligible, protected, held_out)),
            "polygon": polygon,
            "register": rounded(f64(register)), "corrected": rounded(f64(corrected)),
            "members": [rounded(member) for member in f64(members).reshape(4, 7)],
            "xgb_thesis": {"corrected": rounded(f64(thesis)), "error_pp": round(error_thesis, 6)},
            "xgb_own": {"corrected": rounded(f64(own)), "error_pp": round(error_own, 6)},
            "error_pp": round(error, 6), "expected_error_pp": round(expected, 4),
            "dominant_register": dominant_register, "dominant_predicted": dominant_predicted,
            "cells": cells, "usable_dates": usable_dates, "stage": stage, "area_ha": round(area_ha, 4),
            "inventory_date": inventory_date, "county": county, "tile": tile,
        }
        stands[stand_id] = {"stand": stand, "square": (square_x, square_y), "lon": lon, "lat": lat}
    assert len(stands) == expected_count, (len(stands), expected_count)
    for item in stands.values():
        item["stand"]["sets"].sort(key=PUBLIC_SETS.index)
    return stands


def write_squares(stands):
    """squares/<x>_<y>.json: the stands of each 5 km square, by id. Returns the sorted squares."""
    by_square = {}
    for stand_id in sorted(stands):
        by_square.setdefault(stands[stand_id]["square"], []).append(stands[stand_id]["stand"])
    for (x, y), items in by_square.items():
        write_json(OUT / "squares" / f"{x}_{y}.json", items)
    return sorted(by_square)


def write_index(stands):
    """index.bin: column blocks over all exported stands sorted by id; index.json: the layout."""
    ids = np.array(sorted(stands), dtype="<u4")
    assert ids.max() < 2**32 and len(set(ids.tolist())) == len(ids)
    columns = [
        ("id", "uint32", ids),
        ("lon", "float32", np.array([stands[i]["lon"] for i in ids], dtype="<f4")),
        ("lat", "float32", np.array([stands[i]["lat"] for i in ids], dtype="<f4")),
        ("square_x", "int16", np.array([stands[i]["square"][0] for i in ids], dtype="<i2")),
        ("square_y", "int16", np.array([stands[i]["square"][1] for i in ids], dtype="<i2")),
        ("cells", "uint8", np.array([stands[i]["stand"]["cells"] for i in ids], dtype="u1")),
        ("sets", "uint8", np.array([sum(SET_BITS[name] for name in stands[i]["stand"]["sets"]) for i in ids], dtype="u1")),
    ]
    fields, blobs, offset = [], [], 0
    for name, kind, values in columns:
        fields.append({"name": name, "type": kind, "offset": offset})  # offset in bytes; 4-byte columns first, so each block is aligned
        blobs.append(values.tobytes())
        offset += values.nbytes
    (OUT / "index.bin").write_bytes(b"".join(blobs))
    write_json(OUT / "index.json", {
        "count": len(ids), "bytes": offset, "byte_order": "little", "fields": fields, "set_bits": SET_BITS,
        "note": "column blocks: field k holds count values of its type starting at its byte offset; "
                "lon, lat: a point inside the polygon (WGS84); square_x, square_y: the 5 km square (floor(X / 5000), floor(Y / 5000) in EPSG:3301)"})
    return len(ids)


def write_peers():
    """peers.json: per register species count (5 = five or more) the test stands' count and 1,001 quantiles of their share error."""
    groups = store.test_errors_by_species()
    levels = np.linspace(0, 1, 1001)
    peers = {str(count): {"stands": int(len(errors)), "quantiles": rounded(np.quantile(errors, levels))}
             for count, errors in sorted(groups.items())}
    write_json(OUT / "peers.json", {"species_counts": peers,
                                    "note": "quantiles[i] is the share error (pp) at level i / 1000 (numpy linear); quantiles[500] is the median"})
    return groups


def write_meta(squares, stand_counts):
    meta = server.build_meta()
    meta["sets"] = [{"name": name, "stands": stand_counts[name]} for name in PUBLIC_SETS]
    meta["squares"] = [list(square) for square in squares]
    write_json(OUT / "meta.json", meta)
    return meta


# ---------------------------------------------------------------- model


def write_model():
    """model/member_<k>.bin (float32 tensors one after another) and model/model.json (their layout,
    the scaler, the priors, the spec the forward pass needs, the correction, the species)."""
    frozen = json.loads((DATA / "calibration.json").read_text(encoding="utf-8"))
    correction = frozen["corrections"][f"{frozen['primary_penalty']:g}"]
    paths = sorted((DATA / "members").glob("*/model_final.pt"))
    assert len(paths) == 4, paths
    (OUT / "model").mkdir(parents=True, exist_ok=True)
    members, specs = [], []
    for k, path in enumerate(paths):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        spec = checkpoint["model_spec"]
        specs.append({"arm": spec["arm"], "hidden": spec["hidden"], "extra_layers": list(spec["extra_layers"]),
                      "cell_inside": spec["cell_inside"], "compact_inputs": spec["compact_inputs"],
                      "coverage_cell_scale": spec["coverage_cell_scale"]})
        tensors, blobs, offset = [], [], 0
        for name, tensor in checkpoint["model"].items():  # the model's own state_dict order
            values = tensor.detach().to(torch.float32).numpy().astype("<f4")
            tensors.append({"name": name, "shape": list(values.shape), "offset": offset})  # offset in float32 values
            blobs.append(values.tobytes())
            offset += values.size
        (OUT / "model" / f"member_{k}.bin").write_bytes(b"".join(blobs))
        scaler = checkpoint["scaler"]
        assert list(scaler["feature_names"]) == list(LIVE_FEATURES)
        priors = checkpoint["priors"]
        members.append({
            "file": f"member_{k}.bin", "values": offset, "tensors": tensors,
            "scaler": {"feature_names": list(scaler["feature_names"]), "mean": [float(v) for v in scaler["mean"]],
                       "scale": [float(v) for v in scaler["scale"]], "clip": float(scaler["clip"])},
            "priors": {"composition_prior": [float(v) for v in priors["composition_prior"]],
                       "dominant_prior": [float(v) for v in priors["dominant_prior"]], "purity_prior": float(priors["purity_prior"])},
        })
    assert all(spec == specs[0] for spec in specs), specs
    write_json(OUT / "model" / "model.json", {
        "species": SPECIES, "spec": specs[0], "members": members,
        "correction": {"thresholds_pp": [float(v) for v in correction["thresholds_pp"]], "power": float(correction["power"])},
        "note": "member_<k>.bin: little-endian float32, tensor values in row-major order (Linear weight [out, in]) at the given offset "
                "(counted in float32 values, not bytes). Scaler mean and scale are float64 here; the Python demo casts them to float32 "
                "before (x - mean) / scale, then clips to +-clip."})
    return members, specs[0], correction


def check_model(members, spec):
    """Rebuild each member from the exported files alone and run it on a fixture's inputs: the shares
    must equal the fixture's (made by pipeline.Ensemble from the original checkpoints)."""
    model_json = json.loads((OUT / "model" / "model.json").read_text(encoding="utf-8"))
    case = json.loads(FIXTURE.read_text(encoding="utf-8"))
    cells, dates, channels = case["shapes"]["x"]
    x = np.fromfile(FIXTURE.with_suffix(".x.bin"), dtype="<f4").reshape(cells, dates, channels)
    mask = np.fromfile(FIXTURE.with_suffix(".mask.bin"), dtype="u1").reshape(cells, dates).astype(bool)
    raw, mask_t = torch.from_numpy(x)[None], torch.from_numpy(mask)[None]
    days = torch.tensor(case["days"], dtype=torch.float32)[None]
    inside = torch.tensor(case["cells"]["coverage"], dtype=torch.float32)[None]
    largest = 0.0
    for k, member in enumerate(model_json["members"]):
        values = np.fromfile(OUT / "model" / member["file"], dtype="<f4")
        assert len(values) == member["values"]
        state = {t["name"]: torch.from_numpy(values[t["offset"]:t["offset"] + int(np.prod(t["shape"], dtype=np.int64))].reshape(t["shape"]).copy())
                 for t in member["tensors"]}
        priors = member["priors"]
        model = OpticalCompositionModel(spec["arm"], priors["composition_prior"], priors["dominant_prior"], priors["purity_prior"],
                                        hidden=spec["hidden"], cell_inside=spec["cell_inside"], compact=spec["compact_inputs"],
                                        extra_layers=spec["extra_layers"])
        model.load_state_dict(state)  # strict: every tensor present, none extra
        model.eval()
        scaler = member["scaler"]
        mean, scale = torch.tensor(scaler["mean"], dtype=torch.float32), torch.tensor(scaler["scale"], dtype=torch.float32)
        scaled = ((raw - mean) / scale).clamp(-scaler["clip"], scaler["clip"])
        scaled = torch.where(mask_t[..., None], scaled, torch.zeros_like(scaled))
        with torch.inference_mode():
            composition = model(scaled, mask_t, days, inside=inside)[0].double().numpy()
        largest = max(largest, float(np.abs(composition - np.array(case["outputs"]["members"][k])).max()))
    assert largest < 1e-7, largest
    print(f"model check: 4 members rebuilt from model.json + member_<k>.bin reproduce fixture {case['name']} "
          f"({cells} cells x {dates} dates), largest share difference {largest:.1e}")


def write_expected_error():
    """model/expected_error.json: the HistGradientBoostingRegressor as plain trees (columns per tree)."""
    estimator = joblib.load(DATA / "confidence.joblib")
    assert type(estimator).__name__ == "HistGradientBoostingRegressor" and estimator.n_trees_per_iteration_ == 1
    assert type(estimator._loss).__name__ == "HalfSquaredError"  # identity link: the prediction is the raw sum
    assert estimator.n_features_in_ == len(calibration.CONFIDENCE_FEATURES)
    trees = []
    for (predictor,) in estimator._predictors:
        nodes = predictor.nodes
        assert not nodes["is_categorical"].any()
        assert np.isfinite(nodes["num_threshold"]).all() and np.isfinite(nodes["value"]).all()
        trees.append({"feature_idx": nodes["feature_idx"].tolist(), "num_threshold": nodes["num_threshold"].tolist(),
                      "left": nodes["left"].tolist(), "right": nodes["right"].tolist(),
                      "missing_go_to_left": nodes["missing_go_to_left"].tolist(), "is_leaf": nodes["is_leaf"].tolist(),
                      "value": nodes["value"].tolist()})
    write_json(OUT / "model" / "expected_error.json", {
        "baseline": float(estimator._baseline_prediction.ravel()[0]), "features": list(calibration.CONFIDENCE_FEATURES), "trees": trees,
        "note": "prediction = baseline + the leaf value of every tree, added in tree order. In a tree start at node 0; at a node "
                "that is not a leaf: a missing (NaN) feature goes left when missing_go_to_left is 1, else a value <= num_threshold "
                "goes left; left and right are node indices in the same tree. Features: sat2puu.calibration.confidence_features."})
    return estimator, sum(len(tree["value"]) for tree in trees), len(trees)


def evaluate_trees(exported, row):
    """The exported estimator in plain Python, for one row of features."""
    total = exported["baseline"]
    for tree in exported["trees"]:
        node = 0
        while not tree["is_leaf"][node]:
            value = row[tree["feature_idx"][node]]
            if math.isnan(value):
                go_left = tree["missing_go_to_left"][node] == 1
            else:
                go_left = value <= tree["num_threshold"][node]
            node = tree["left"][node] if go_left else tree["right"][node]
        total += tree["value"][node]
    return total


def check_expected_error(estimator):
    """The exported trees reproduce estimator.predict on 2,000 random test stands (and 200 with missing features) to 1e-9."""
    exported = json.loads((OUT / "model" / "expected_error.json").read_text(encoding="utf-8"))
    with store.connect() as connection:
        rows = connection.execute("select uncorrected, dominant_head, purity_head, expected_error_pp from scored where set_name = 'test'").fetchall()
    rng = np.random.default_rng(0)
    picked = [rows[i] for i in rng.choice(len(rows), 2000, replace=False)]
    composition = np.stack([f64(row[0]) for row in picked])
    dominant = np.stack([f64(row[1]) for row in picked])
    purity = np.array([row[2] for row in picked])
    features = calibration.confidence_features(composition, dominant, purity)
    ours = np.array([evaluate_trees(exported, row.tolist()) for row in features])
    sklearn = estimator.predict(features)
    stored = np.array([row[3] for row in picked])
    largest = float(np.abs(ours - sklearn).max())
    assert largest <= 1e-9, largest
    holes = features[:200].copy()
    holes[rng.random(holes.shape) < 0.3] = np.nan
    largest_missing = float(np.abs(np.array([evaluate_trees(exported, row.tolist()) for row in holes]) - estimator.predict(holes)).max())
    assert largest_missing <= 1e-9, largest_missing
    print(f"expected-error check: the exported trees in plain Python vs est.predict on 2,000 random test stands: largest difference "
          f"{largest:.1e} pp (vs the stored expected_error_pp: {float(np.abs(ours - stored).max()):.1e}); "
          f"200 rows with 30 % of features set to NaN: {largest_missing:.1e}")


def check_peers(groups):
    """How far the quantile estimate of "better than N %" is from the server's exact count, on 2,000 errors."""
    peers = json.loads((OUT / "peers.json").read_text(encoding="utf-8"))["species_counts"]
    rng = np.random.default_rng(1)
    largest, mismatches = 0.0, 0
    for count, errors in groups.items():
        quantiles = np.array(peers[str(count)]["quantiles"])
        for error in rng.choice(errors, 400) + rng.normal(0, 0.5, 400):
            exact = 100.0 * (len(errors) - np.searchsorted(errors, error, side="right")) / len(errors)
            below = np.interp(error, quantiles, np.linspace(0, 1, 1001), left=0.0, right=1.0)  # share of stands with a smaller error
            estimate = 100.0 * (1.0 - below)
            largest = max(largest, abs(estimate - exact))
            mismatches += round(estimate) != round(exact)
        assert abs(peers[str(count)]["quantiles"][500] - float(np.median(errors))) < 1e-6
    print(f"peers check: 'better than' from the quantiles (linear interpolation) vs the exact count, 2,000 errors: "
          f"largest difference {largest:.3f} percent points, rounded percent differs in {mismatches}")


# ---------------------------------------------------------------- privacy and summary


def check_privacy():
    """Every written text file is free of local paths, names, e-mail signs and the partner's name."""
    found = []
    texts = [path for path in OUT.rglob("*") if path.is_file() and path.suffix == ".json"]
    for path in texts:
        text = path.read_text(encoding="utf-8").lower()
        found += [(str(path.relative_to(OUT)), word) for word in FORBIDDEN if word in text]
    if found:
        shutil.rmtree(OUT)
        raise SystemExit(f"privacy check FAILED, dist/data removed: {found[:20]}")
    print(f"privacy check: {len(texts)} text files scanned for {FORBIDDEN} (case-insensitive): none found")


def summary(started, squares):
    files = sorted(path for path in OUT.rglob("*") if path.is_file())
    sizes = {path: path.stat().st_size for path in files}
    square_sizes = [sizes[path] for path in files if path.parent.name == "squares"]
    largest = max(files, key=sizes.get)
    largest_square = max((path for path in files if path.parent.name == "squares"), key=sizes.get)
    assert sizes[largest] < MAX_FILE_BYTES and len(files) < 20_000
    assert len(square_sizes) == len(squares)
    mb = 1024 * 1024
    print(f"\ndist/data: {len(files):,} files, {sum(sizes.values()) / mb:.1f} MiB; largest {largest.relative_to(OUT)} {sizes[largest] / mb:.2f} MiB")
    print(f"  squares/: {len(square_sizes):,} files, {sum(square_sizes) / mb:.1f} MiB, largest {largest_square.name} "
          f"{sizes[largest_square] / mb:.2f} MiB, median {np.median(square_sizes) / 1024:.0f} KiB")
    for path in files:
        if path.parent.name != "squares":
            print(f"  {str(path.relative_to(OUT)):28s} {sizes[path] / 1024:10.1f} KiB")
    print(f"built in {time.perf_counter() - started:.0f} s")


def main():
    started = time.perf_counter()
    if OUT.exists():
        shutil.rmtree(OUT)  # only dist/data; the page files and vendor/ stay
    OUT.mkdir(parents=True)

    stands = scored_stands()
    stand_counts = {name: sum(name in item["stand"]["sets"] for item in stands.values()) for name in PUBLIC_SETS}
    print(f"scored stands exported: {len(stands):,} (per set {stand_counts}) ({time.perf_counter() - started:.0f} s)")
    squares = write_squares(stands)
    count = write_index(stands)
    print(f"squares: {len(squares):,}; index: {count:,} stands ({time.perf_counter() - started:.0f} s)")
    groups = write_peers()
    for name in PUBLIC_SETS:
        write_json(OUT / f"overview_{name}.json", store.overview(name))
    write_meta(squares, stand_counts)
    shutil.copyfile(DATA / "scenes_2025.json", OUT / "scenes_2025.json")

    members, spec, correction = write_model()
    estimator, nodes, trees = write_expected_error()
    print(f"model: {len(members)} members of {members[0]['values']:,} float32 values, spec {spec}; "
          f"expected error: {trees} trees, {nodes:,} nodes ({time.perf_counter() - started:.0f} s)")

    check_model(members, spec)
    check_expected_error(estimator)
    check_peers(groups)
    check_privacy()
    summary(started, squares)


if __name__ == "__main__":
    main()
