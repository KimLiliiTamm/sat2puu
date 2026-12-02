"""Build data/final_ensemble/store.sqlite: the roster, the stored results of the final run and the
snapshot polygons, in one file the demo server reads (see the Store section of demo/API.md).

Run once from the repository root (pyarrow for the roster, scikit-learn 1.9.1 for the stored
expected-error estimate):

    uv run --no-project --with pyarrow --with pandas --with shapely --with pyproj --with joblib \
        --with scikit-learn==1.9.1 python -m demo.build_store

Tables:
    roster          all 481,050 roster stands, with the flags the page needs for a stand's role
    snapshot        stand_id -> the dataset's polygon as WKB in EPSG:3301 (as in the stands_<county>.gpkg files)
    scored          one row per stand and set of the final run: shares, errors, attributes
    scored_geometry one row per scored stand: polygon as WKB in WGS84, representative point, 5 km square
    scored_index    R-tree of the scored polygons' WGS84 bounding boxes (id = stand_id)
    overview        per set and 5 km square (EPSG:3301 grid): stand count, mean share errors, the square in WGS84

Shares are stored as little-endian float64 blobs of 7 values in species order (members: 4 x 7).
The build writes store.sqlite.part, checks it against final_metrics.json and then renames it.
"""

import json
import sqlite3
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer

from sat2puu import calibration

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/final_ensemble"
REFERENCE = DATA / "reference"
FINAL = ROOT / "reports/final_run_2026-12-02/final"
STORE = DATA / "store.sqlite"

SETS = ("validation", "calibration", "test", "benchmark", "blocks", "young")
SPECIES = ("MA", "KS", "KU", "LV", "LM", "HB", "OTHER")
BASELINES = ("liis", "own")
SQUARE = 5000  # metres, the overview grid in EPSG:3301

SCHEMA = """
create table roster (
    stand_id integer primary key, role text, eligible integer, protected integer, stage text, county text,
    area_ha real, inventory_date text, tile text, held_out integer, used_earlier integer, benchmark integer,
    ineligibility_reason text, target_status text);
create table snapshot (stand_id integer primary key, wkb blob);
create table scored (
    stand_id integer, set_name text,
    register blob, uncorrected blob, corrected blob, members blob, dominant_head blob, purity_head real,
    baseline_liis blob, baseline_liis_corrected blob, baseline_own blob, baseline_own_corrected blob,
    error_pp real, error_uncorrected_pp real, error_liis_pp real, error_own_pp real, expected_error_pp real,
    dominant_register text, dominant_predicted text,
    cells integer, usable_dates integer, stage text, area_ha real, inventory_date text, county text, tile text,
    used_earlier integer, block text, target_status text,
    primary key (stand_id, set_name));
create index scored_by_set on scored (set_name, cells);
create table scored_geometry (
    stand_id integer primary key, wkb blob, lon real, lat real,
    west real, south real, east real, north real, square_x integer, square_y integer);
create virtual table scored_index using rtree (id, min_lon, max_lon, min_lat, max_lat);
create table overview (
    set_name text, square_x integer, square_y integer, stands integer, error_pp real, error_uncorrected_pp real,
    geometry text, primary key (set_name, square_x, square_y));
create table meta (key text primary key, value text);
"""


def blob(values):
    return np.ascontiguousarray(values, dtype="<f8").tobytes()


def listed_ids(path):
    """Stand IDs of a text file with one ID per line and '#' comment lines."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return {int(line) for line in lines if line.strip() and not line.startswith("#")}


def gpkg_wkb(blob):
    """GeoPackage geometry -> plain WKB: 8 header bytes, an optional envelope whose size is in the flags, then WKB."""
    envelope = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(blob[3] >> 1) & 7]
    return bytes(blob[8 + envelope:])


def snapshot_polygons():
    """{stand_id: WKB in EPSG:3301} from every stands_<county>.gpkg."""
    polygons = {}
    for path in sorted((REFERENCE / "stands").glob("stands_*.gpkg")):
        connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        table, column, srs = connection.execute("select table_name, column_name, srs_id from gpkg_geometry_columns").fetchone()
        assert srs == 3301, path
        for stand_id, geometry in connection.execute(f'select stand_id, "{column}" from "{table}"'):
            assert stand_id not in polygons, stand_id
            polygons[int(stand_id)] = gpkg_wkb(geometry)
        connection.close()
    return polygons


def roster_rows(held_out, benchmark):
    roster = pd.read_parquet(REFERENCE / "training_roster.parquet",
                             columns=["stand_id", "role", "eligible", "protected_pool", "growth_stage", "county", "area_ha",
                                      "inventory_date", "tile", "fresh_holdout_blocked", "ineligibility_reason", "target_status"])
    assert len(roster) == 481_050 and roster["stand_id"].is_unique
    ids = roster["stand_id"].astype(int).to_numpy()
    assert held_out <= set(ids), "every held-out stand is in the roster"
    rows = []
    for i, r in enumerate(roster.itertuples(index=False)):
        rows.append((int(ids[i]), r.role, int(r.eligible), int(r.protected_pool),
                     None if pd.isna(r.growth_stage) else str(r.growth_stage), r.county, float(r.area_ha), r.inventory_date,
                     r.tile, int(ids[i] in held_out), int(r.fresh_holdout_blocked), int(ids[i] in benchmark),
                     str(r.ineligibility_reason), r.target_status))
    return rows


def scored_set(name, frozen, estimator):
    """Everything stored for one set, as arrays in the order of its predictions.npz."""
    z = np.load(FINAL / name / "predictions.npz", allow_pickle=False)
    ids = z["stand_id"].astype(str)
    y = z["y"].astype(np.float64)
    shares = z["composition"].astype(np.float64)
    dominant = z["dominant"].astype(np.float64)
    purity = z["purity"].astype(np.float64)
    corrected = calibration.apply_correction(frozen["corrections"]["1"], shares)
    # expected error of the corrected prediction from label-free outputs, as in pipeline.Ensemble.predict
    expected = estimator.predict(calibration.confidence_features(shares, dominant, purity))
    out = {"stand_id": ids.astype(int), "y": y, "uncorrected": shares, "corrected": corrected,
           "members": z["member_composition"].astype(np.float64).transpose(1, 0, 2), "dominant": dominant, "purity": purity,
           "error": calibration.share_error(corrected, y), "error_uncorrected": calibration.share_error(shares, y),
           "expected": expected, "cells": z["cells"].astype(int), "usable_dates": z["usable_dates"].astype(int),
           "stage": z["growth_stage"], "area_ha": z["area_ha"].astype(float), "inventory_date": z["inventory_date"],
           "county": z["county"], "tile": z["tile"], "used_earlier": z["fresh_holdout_blocked"] == "True",
           "block": z["block"], "target_status": z["target_status"]}
    assert set(np.unique(z["fresh_holdout_blocked"])) <= {"True", "False"}
    for label in BASELINES:
        b = np.load(FINAL / name / f"baseline_{label}.npz", allow_pickle=False)
        position = pd.Series(np.arange(len(b["stand_id"])), index=b["stand_id"].astype(str))
        assert position.index.is_unique and len(position) == len(ids) and set(position.index) == set(ids), (name, label)
        order = position.loc[ids].to_numpy()
        assert np.array_equal(b["y"][order], z["y"]), f"{name} {label}: register shares differ from predictions.npz"
        predicted = b["composition"][order].astype(np.float64)
        fixed = calibration.apply_correction(frozen["own_corrections"][f"baseline_{label}"], predicted)
        out[f"baseline_{label}"] = predicted
        out[f"baseline_{label}_corrected"] = fixed
        out[f"error_{label}"] = calibration.share_error(fixed, y)
        out[f"error_{label}_uncorrected"] = calibration.share_error(predicted, y)
    return out


def dominant_register(y):
    """The species with the largest register share; None when two share the largest (as in
    calibration.dominant_accuracy, which leaves such stands out)."""
    largest = np.flatnonzero(y == y.max())
    return SPECIES[int(largest[0])] if len(largest) == 1 else None


def scored_rows(name, s):
    rows = []
    for i in range(len(s["stand_id"])):
        rows.append((int(s["stand_id"][i]), name,
                     blob(s["y"][i]), blob(s["uncorrected"][i]), blob(s["corrected"][i]), blob(s["members"][i]),
                     blob(s["dominant"][i]), float(s["purity"][i]),
                     blob(s["baseline_liis"][i]), blob(s["baseline_liis_corrected"][i]),
                     blob(s["baseline_own"][i]), blob(s["baseline_own_corrected"][i]),
                     float(s["error"][i]), float(s["error_uncorrected"][i]), float(s["error_liis"][i]), float(s["error_own"][i]),
                     float(s["expected"][i]), dominant_register(s["y"][i]), SPECIES[int(np.argmax(s["corrected"][i]))],
                     int(s["cells"][i]), int(s["usable_dates"][i]), str(s["stage"][i]), float(s["area_ha"][i]),
                     str(s["inventory_date"][i]), str(s["county"][i]), str(s["tile"][i]), int(s["used_earlier"][i]),
                     str(s["block"][i]), str(s["target_status"][i])))
    return rows


def same_across_sets(sets):
    """A stand in two sets (benchmark and blocks) was scored twice: the register shares and baselines
    must be identical, the network's shares may differ only by float32 rounding (the GPU batches differ).
    Returns the number of distinct stands and the largest differences."""
    first, largest = {}, {"uncorrected": 0.0, "members": 0.0, "expected": 0.0}
    for name, s in sets.items():
        for i, stand in enumerate(s["stand_id"]):
            if stand not in first:
                first[stand] = (name, i)
                continue
            other, j = first[stand]
            for key in ("y", "baseline_liis", "baseline_own"):
                assert np.array_equal(sets[other][key][j], s[key][i]), (stand, other, name, key)
            for key in largest:
                largest[key] = max(largest[key], float(np.abs(sets[other][key][j] - s[key][i]).max()))
    assert largest["uncorrected"] < 1e-5 and largest["members"] < 1e-5, largest
    return len(first), largest


def geometry_rows(stand_ids, wkb_3301):
    """WGS84 polygon (coordinates rounded to 1e-7 degrees, about 1 cm), representative point,
    bounding box and the 5 km square of every scored stand."""
    to_wgs84 = Transformer.from_crs(3301, 4326, always_xy=True)

    def move(xy):
        lon, lat = to_wgs84.transform(xy[:, 0], xy[:, 1])
        return np.round(np.column_stack([lon, lat]), 7)

    polygons = shapely.from_wkb(wkb_3301)
    invalid = int((~shapely.is_valid(polygons)).sum())
    inside = shapely.point_on_surface(shapely.make_valid(polygons))  # as snapshot_polygon in store.py hands it to the pipeline
    x, y = shapely.get_x(inside), shapely.get_y(inside)
    lon, lat = to_wgs84.transform(x, y)
    moved = shapely.transform(polygons, move)
    bounds = shapely.bounds(moved)
    rows = [(int(stand_ids[i]), shapely.to_wkb(moved[i]), float(lon[i]), float(lat[i]), *map(float, bounds[i]),
             int(np.floor(x[i] / SQUARE)), int(np.floor(y[i] / SQUARE))) for i in range(len(stand_ids))]
    return rows, invalid


def square_geometry(square_x, square_y, to_wgs84):
    """A 5 km square of the EPSG:3301 grid as a GeoJSON polygon in WGS84 (corners only: its sides stay nearly straight)."""
    x0, y0 = square_x * SQUARE, square_y * SQUARE
    xs = np.array([x0, x0 + SQUARE, x0 + SQUARE, x0, x0])
    ys = np.array([y0, y0, y0 + SQUARE, y0 + SQUARE, y0])
    lon, lat = to_wgs84.transform(xs, ys)
    return json.dumps({"type": "Polygon", "coordinates": [[[round(a, 7), round(b, 7)] for a, b in zip(lon, lat)]]})


def main():
    started = time.perf_counter()
    frozen = json.loads((FINAL / "calibration.json").read_text(encoding="utf-8"))
    assert frozen == json.loads((DATA / "calibration.json").read_text(encoding="utf-8")), "calibration.json copies differ"
    metrics = json.loads((FINAL / "final_metrics.json").read_text(encoding="utf-8"))
    estimator = joblib.load(DATA / "confidence.joblib")
    held_out = listed_ids(REFERENCE / "held_out_used_stands.txt")
    benchmark = listed_ids(REFERENCE / "benchmark_sr2_held_1696.txt")
    assert len(held_out) == 8_494 and len(benchmark) == 1_696

    part = STORE.with_name(STORE.name + ".part")
    part.unlink(missing_ok=True)
    connection = sqlite3.connect(part)
    connection.executescript("pragma journal_mode = off; pragma synchronous = off;" + SCHEMA)

    roster = roster_rows(held_out, benchmark)
    connection.executemany(f"insert into roster values ({','.join('?' * 14)})", roster)
    roster_ids = {row[0] for row in roster}
    print(f"roster: {len(roster):,} stands ({time.perf_counter() - started:.0f} s)")

    polygons = snapshot_polygons()
    missing = roster_ids - set(polygons)
    print(f"snapshot polygons: {len(polygons):,} in the gpkg files, {len(missing)} roster stands without one, "
          f"{len(set(polygons) - roster_ids):,} not in the roster (not stored)")
    connection.executemany("insert into snapshot values (?, ?)", ((i, polygons[i]) for i in sorted(roster_ids - missing)))

    sets = {name: scored_set(name, frozen, estimator) for name in SETS}
    stands, largest = same_across_sets(sets)
    print(f"stands scored in two sets: largest difference between the two scorings {largest} "
          "(shares as fractions, expected error in pp)")
    for name, s in sets.items():
        connection.executemany(f"insert into scored values ({','.join('?' * 29)})", scored_rows(name, s))
    print(f"scored: {sum(len(s['stand_id']) for s in sets.values()):,} rows, {stands:,} stands ({time.perf_counter() - started:.0f} s)")

    scored_ids = sorted({int(i) for s in sets.values() for i in s["stand_id"]})
    without = [i for i in scored_ids if i not in polygons]
    with_polygon = [i for i in scored_ids if i in polygons]
    geometry, invalid = geometry_rows(np.array(with_polygon), np.array([polygons[i] for i in with_polygon], dtype=object))
    connection.executemany(f"insert into scored_geometry values ({','.join('?' * 10)})", geometry)
    connection.execute("insert into scored_index select stand_id, west, east, south, north from scored_geometry")
    print(f"scored polygons: {len(geometry):,}, without a polygon {len(without)}, invalid in the source (stored as they are) {invalid}")

    to_wgs84 = Transformer.from_crs(3301, 4326, always_xy=True)
    squares = connection.execute("""select s.set_name, g.square_x, g.square_y, count(*), avg(s.error_pp), avg(s.error_uncorrected_pp)
                                    from scored s join scored_geometry g using (stand_id)
                                    group by s.set_name, g.square_x, g.square_y""").fetchall()
    connection.executemany("insert into overview values (?, ?, ?, ?, ?, ?, ?)",
                           [(*row, square_geometry(row[1], row[2], to_wgs84)) for row in squares])

    connection.executemany("insert into meta values (?, ?)", [
        ("built", time.strftime("%Y-%m-%dT%H:%M:%S%z")),
        ("final_run", str(FINAL.relative_to(ROOT))),
        ("final_metrics_time", metrics["time"]),
        ("calibration_sha256", metrics["calibration_sha256"]),
        ("primary_penalty", f"{frozen['primary_penalty']:g}"),
        ("species", json.dumps(SPECIES)),
    ])
    connection.commit()
    connection.execute("analyze")
    connection.close()

    check(part, sets, metrics, without)
    part.replace(STORE)
    print(f"{STORE}: {STORE.stat().st_size / 1e6:.0f} MB, built in {time.perf_counter() - started:.0f} s")


def check(path, sets, metrics, without):
    """Compare the written file with final_metrics.json: counts, mean errors and the expected-error deciles."""
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    assert not without, f"{len(without)} scored stands have no polygon"
    assert len(sets["test"]["stand_id"]) == 46_828
    print("set           stands   corrected  (final_metrics)   uncorrected  liis corr.  own corr.  expected")
    for name in SETS:
        reported = metrics["sets"][name]
        count, corrected, uncorrected, liis, own, expected = connection.execute(
            "select count(*), avg(error_pp), avg(error_uncorrected_pp), avg(error_liis_pp), avg(error_own_pp), avg(expected_error_pp) "
            "from scored where set_name = ?", (name,)).fetchone()
        s = sets[name]
        # uncorrected baseline errors are not stored as columns (their shares are): checked on the arrays
        liis_raw, own_raw = s["error_liis_uncorrected"].mean(), s["error_own_uncorrected"].mean()
        assert count == len(s["stand_id"]) == reported["uncorrected"]["stands"], name
        assert abs(corrected - reported["corrected"]["1"]["share_error_pp"]) < 1e-6, name
        assert abs(uncorrected - reported["uncorrected"]["share_error_pp"]) < 1e-6, name
        assert abs(liis - reported["baselines"]["liis"]["corrected"]["share_error_pp"]) < 1e-6, name
        assert abs(own - reported["baselines"]["own"]["corrected"]["share_error_pp"]) < 1e-6, name
        assert abs(liis_raw - reported["baselines"]["liis"]["uncorrected"]["share_error_pp"]) < 1e-6, name
        assert abs(own_raw - reported["baselines"]["own"]["uncorrected"]["share_error_pp"]) < 1e-6, name
        # the expected error, by deciles exactly as final_eval.py reported them
        order = np.argsort(s["expected"])
        deciles = [s["expected"][part].mean() for part in np.array_split(order, 10)]
        stored = [d["expected_pp"] for d in reported["expected_error"]["deciles"]]
        assert np.abs(np.array(deciles) - np.array(stored)).max() < 1e-6, name
        print(f"{name:12s} {count:7,d}   {corrected:.6f}  ({reported['corrected']['1']['share_error_pp']:.6f})   "
              f"{uncorrected:.6f}    {liis:.4f}    {own:.4f}    {expected:.4f}")
    print("all set means equal final_metrics.json to 1e-6 (corrected, uncorrected, both baselines raw and corrected, expected-error deciles)")

    # the page's roles agree with the sets the final run scored
    from demo import store
    store.STORE = Path(path)
    roles = store.roles([i for (i,) in connection.execute("select stand_id from roster")])
    for name in ("validation", "calibration", "test"):
        own = {i for i, role in roles.items() if role == name}
        assert own == set(sets[name]["stand_id"].tolist()), name
    benchmark = {i for (i,) in connection.execute("select stand_id from roster where benchmark = 1")}
    assert set(sets["benchmark"]["stand_id"].tolist()) <= benchmark
    counts = pd.Series(list(roles.values())).value_counts().to_dict()
    print(f"roles: {counts}; validation, calibration and test roles equal the scored sets")
    connection.close()


if __name__ == "__main__":
    main()
