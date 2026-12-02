"""Read access to data/final_ensemble/store.sqlite (built by demo/build_store.py).

Every function opens its own read-only connection, so the server may call them from several
threads. Return values are plain dicts and lists ready for json.dumps; shares are lists of 7
fractions in species order MA, KS, KU, LV, LM, HB, OTHER.

Baselines: "liis" is the XGBoost recipe of Liis's thesis, "own" our XGBoost on the same stand
features; both were refitted without the held-out stands and corrected with their own correction.
dominant_register is None for the 2,518 rows whose largest register share is tied (for example 50/50).
"""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import shapely

STORE = Path(__file__).resolve().parents[1] / "data/final_ensemble/store.sqlite"
SETS = ("validation", "calibration", "test", "benchmark", "blocks", "young")
SPECIES = ("MA", "KS", "KU", "LV", "LM", "HB", "OTHER")


def connect():
    return closing(sqlite3.connect(f"file:{STORE}?mode=ro", uri=True))


def shares(blob):
    return np.frombuffer(blob, dtype="<f8").tolist()


def check_sets(names):
    unknown = [name for name in names if name not in SETS]
    if unknown:
        raise ValueError(f"unknown set {unknown}; sets are {', '.join(SETS)}")


# ---------------------------------------------------------------- roster


def role_of(role, eligible, protected, held_out):
    """The stand's part in the final run. The trainer and the evaluation use only eligible rows of a
    role; the held-out stands are eligible fit stands that were scored with the test instead.
    Returns test, fit, validation, calibration, protected or "not used"."""
    if held_out:
        return "test"
    if eligible and role in ("fit", "validation", "calibration", "test"):
        return role
    if protected:
        return "protected"
    return "not used"


def roles(stand_ids):
    """{stand_id: final role} for the given IDs; IDs that are not in the roster are left out."""
    with connect() as connection:
        rows = connection.execute("select stand_id, role, eligible, protected, held_out from roster "
                                  "where stand_id in (select value from json_each(?))", (json.dumps([int(i) for i in stand_ids]),))
        return {stand_id: role_of(role, eligible, protected, held_out) for stand_id, role, eligible, protected, held_out in rows}


def roster_record(stand_id):
    """The roster row of one stand with its final role and, for a stand the run did not use, the
    roster's reason (empty when the stand was eligible but only in the unassigned pool). None when not in the roster."""
    with connect() as connection:
        connection.row_factory = sqlite3.Row
        row = connection.execute("select * from roster where stand_id = ?", (int(stand_id),)).fetchone()
    if row is None:
        return None
    record = dict(row)
    record["final_role"] = role_of(row["role"], row["eligible"], row["protected"], row["held_out"])
    for flag in ("eligible", "protected", "held_out", "used_earlier", "benchmark"):
        record[flag] = bool(record[flag])
    return record


def snapshot_polygon(stand_id):
    """The polygon the dataset was built from, in EPSG:3301, made valid as demo/check_against_final.py
    does before handing it to the pipeline. None for a stand outside the roster."""
    with connect() as connection:
        row = connection.execute("select wkb from snapshot where stand_id = ?", (int(stand_id),)).fetchone()
    return shapely.make_valid(shapely.from_wkb(row[0])) if row else None


# ---------------------------------------------------------------- scored stands


def scored_in_bbox(west, south, east, north, sets=SETS, limit=3000):
    """Scored stands whose bounding box meets the WGS84 box, as a GeoJSON FeatureCollection with the
    original (unsimplified) polygons. One feature per stand and set, ordered by a fixed hash of the
    stand id (an odd multiplier, so no ties) and the set: a cut at `limit` is stable and an even
    sample, where plain id order would drop the newest inventories. `matched` counts all features
    before the cut."""
    sets = list(sets)
    check_sets(sets)
    box = (east, west, north, south)
    where = ("i.min_lon <= ? and i.max_lon >= ? and i.min_lat <= ? and i.max_lat >= ? "
             f"and s.set_name in ({','.join('?' * len(sets))})")
    with connect() as connection:
        matched = connection.execute(f"select count(*) from scored_index i join scored s on s.stand_id = i.id where {where}",
                                     (*box, *sets)).fetchone()[0]
        rows = connection.execute(
            "select s.stand_id, s.set_name, s.error_pp, s.dominant_register, s.dominant_predicted, s.cells, s.stage, g.wkb, s.expected_error_pp "
            f"from scored_index i join scored s on s.stand_id = i.id join scored_geometry g on g.stand_id = i.id where {where} "
            "order by (s.stand_id * 2654435761) % 4294967296, s.set_name limit ?", (*box, *sets, int(limit))).fetchall()
    geometries = shapely.to_geojson(shapely.from_wkb([row[7] for row in rows])) if rows else []
    features = [{"type": "Feature", "geometry": json.loads(geometries[k]),
                 "properties": {"stand_id": row[0], "set": row[1], "error_pp": row[2], "dominant_register": row[3],
                                "dominant_predicted": row[4], "cells": row[5], "stage": row[6], "expected_error_pp": row[8]}}
                for k, row in enumerate(rows)]
    return {"type": "FeatureCollection", "features": features, "matched": matched, "truncated": matched > len(features)}


def scored_record(stand_id):
    """Everything stored for one scored stand, or None. The stored values do not depend on the set
    (the build checks this for stands in two sets), so `sets` lists the sets and the values are given once."""
    with connect() as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute("select * from scored where stand_id = ?", (int(stand_id),)).fetchall()
        if not rows:
            return None
        g = connection.execute("select * from scored_geometry where stand_id = ?", (int(stand_id),)).fetchone()
        roster = connection.execute("select role, eligible, protected, held_out from roster where stand_id = ?", (int(stand_id),)).fetchone()
    rows = sorted(rows, key=lambda r: SETS.index(r["set_name"]))
    r = rows[0]
    members = np.frombuffer(r["members"], dtype="<f8").reshape(4, 7).tolist()
    return {
        "stand_id": r["stand_id"], "sets": [row["set_name"] for row in rows], "species": list(SPECIES),
        "role": role_of(*roster) if roster else None,
        "register_shares": shares(r["register"]), "corrected": shares(r["corrected"]), "uncorrected": shares(r["uncorrected"]),
        "members": members, "dominant_head": shares(r["dominant_head"]), "purity_head": r["purity_head"],
        "error_pp": r["error_pp"], "error_uncorrected_pp": r["error_uncorrected_pp"], "expected_error_pp": r["expected_error_pp"],
        "dominant_register": r["dominant_register"], "dominant_predicted": r["dominant_predicted"],
        "baselines": {
            "liis": {"uncorrected": shares(r["baseline_liis"]), "corrected": shares(r["baseline_liis_corrected"]), "error_pp": r["error_liis_pp"]},
            "own": {"uncorrected": shares(r["baseline_own"]), "corrected": shares(r["baseline_own_corrected"]), "error_pp": r["error_own_pp"]},
        },
        "cells": r["cells"], "usable_dates": r["usable_dates"], "stage": r["stage"], "area_ha": r["area_ha"],
        "inventory_date": r["inventory_date"], "county": r["county"], "tile": r["tile"], "used_earlier": bool(r["used_earlier"]),
        "block": r["block"], "target_status": r["target_status"],
        "lon": g["lon"], "lat": g["lat"], "bbox": [g["west"], g["south"], g["east"], g["north"]],
        "square": [g["square_x"], g["square_y"]], "geometry": json.loads(shapely.to_geojson(shapely.from_wkb(g["wkb"]))),
    }


def scored_location(stand_id):
    """{stand_id, lon, lat, bbox} of a scored stand (a point inside its polygon and its WGS84 bounding box), or None."""
    with connect() as connection:
        row = connection.execute("select lon, lat, west, south, east, north from scored_geometry where stand_id = ?",
                                 (int(stand_id),)).fetchone()
    return {"stand_id": int(stand_id), "lon": row[0], "lat": row[1], "bbox": list(row[2:])} if row else None


def random_scored(set_name, min_cells=0):
    """A random stand of the set with at least min_cells cells, or None."""
    check_sets([set_name])
    with connect() as connection:
        row = connection.execute("select stand_id from scored where set_name = ? and cells >= ? order by random() limit 1",
                                 (set_name, int(min_cells))).fetchone()
    return row[0] if row else None


def summary():
    """Per set: stand count and mean share errors (corrected, uncorrected, both corrected baselines),
    mean expected error and how many stands earlier work had used. Equal to final_metrics.json."""
    with connect() as connection:
        rows = connection.execute("select set_name, count(*), avg(error_pp), avg(error_uncorrected_pp), avg(error_liis_pp), "
                                  "avg(error_own_pp), avg(expected_error_pp), sum(used_earlier) from scored group by set_name").fetchall()
    found = {row[0]: row for row in rows}
    return {name: {"stands": found[name][1], "share_error_pp": found[name][2], "share_error_uncorrected_pp": found[name][3],
                   "baselines_corrected_pp": {"liis": found[name][4], "own": found[name][5]},
                   "expected_error_pp": found[name][6], "used_earlier": found[name][7]}
            for name in SETS if name in found}


def confidence_groups(high_below, medium_below):
    """Test stands grouped by expected error (below high_below: high, below medium_below: medium,
    else low): {name: {stands, percent of test stands, mean share error}}."""
    with connect() as connection:
        rows = connection.execute(
            "select case when expected_error_pp < ? then 'high' when expected_error_pp < ? then 'medium' else 'low' end, "
            "count(*), 100.0 * count(*) / sum(count(*)) over (), avg(error_pp) from scored where set_name = 'test' group by 1",
            (high_below, medium_below)).fetchall()
    return {name: {"stands": stands, "percent": percent, "error_pp": error} for name, stands, percent, error in rows}


def test_errors_by_species():
    """The test stands' share errors grouped by how many species the register gives the stand
    (shares of at least 5 %; 5 stands for five or more): {count: sorted errors}. For comparing a
    stand with stands like it: a stand of many species is harder than a pure one."""
    with connect() as connection:
        rows = connection.execute("select register, error_pp from scored where set_name = 'test'").fetchall()
    groups = {}
    for register, error in rows:
        count = min(int((np.frombuffer(register, dtype="<f8") >= 0.05).sum()), 5)
        groups.setdefault(count, []).append(error)
    return {count: np.sort(errors) for count, errors in groups.items()}


def occupied_squares():
    """The 5 km squares (floor(x / 5000), floor(y / 5000) in EPSG:3301) that hold a scored stand."""
    with connect() as connection:
        return set(connection.execute("select distinct square_x, square_y from scored_geometry").fetchall())


def overview(set_name):
    """5 km squares (EPSG:3301 grid, floor(x / 5000), floor(y / 5000) of each polygon's representative
    point) with the set's stand count, mean share errors, mean expected error and the most common
    main species of the register (ties go to the first in species order), as GeoJSON in WGS84."""
    check_sets([set_name])
    with connect() as connection:
        rows = connection.execute("select square_x, square_y, stands, error_pp, error_uncorrected_pp, geometry from overview "
                                  "where set_name = ? order by square_x, square_y", (set_name,)).fetchall()
        expected = {(x, y): value for x, y, value in connection.execute(
            "select g.square_x, g.square_y, avg(s.expected_error_pp) from scored s join scored_geometry g on g.stand_id = s.stand_id "
            "where s.set_name = ? group by g.square_x, g.square_y", (set_name,))}
        counts = connection.execute(
            "select g.square_x, g.square_y, s.dominant_register, count(*) from scored s join scored_geometry g on g.stand_id = s.stand_id "
            "where s.set_name = ? and s.dominant_register is not null group by g.square_x, g.square_y, s.dominant_register", (set_name,)).fetchall()
    main = {}
    for x, y, species, n in counts:
        best = main.get((x, y))
        if best is None or (n, -SPECIES.index(species)) > (best[1], -SPECIES.index(best[0])):
            main[(x, y)] = (species, n)
    features = [{"type": "Feature", "geometry": json.loads(row[5]),
                 "properties": {"square": [row[0], row[1]], "stands": row[2], "error_pp": row[3], "error_uncorrected_pp": row[4],
                                "expected_error_pp": expected.get((row[0], row[1])),
                                "main_species": main.get((row[0], row[1]), (None, 0))[0]}}
                for row in rows]
    return {"type": "FeatureCollection", "features": features}
