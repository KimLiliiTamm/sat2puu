"""The demo's web server: the page, a JSON API over the stored final run and the live register,
and live predictions for one polygon at a time.

    .venv/bin/python -m demo.server        then open http://127.0.0.1:8848
    .venv/bin/python -m demo.server 8849   the same on another port

Standard library only (http.server). It binds to 127.0.0.1, so only this machine can reach it.
The model is loaded once at start; prediction jobs run one at a time on a worker thread, because
the Sentinel-2 reads of one job already use many threads. The API is described in demo/API.md.
"""

import base64
import json
import math
import queue
import sys
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import requests
import shapely
import shapely.geometry
import torch
from pyproj import Transformer

from demo import setup_data

if setup_data.missing():  # a fresh clone has no model or data yet; say so before anything tries to read them
    sys.exit("The demo's model and data are missing. Get them with: .venv/bin/python -m demo.setup_data --download")

from demo import pipeline, register, store  # noqa: E402
from sat2puu import calibration  # noqa: E402

PORT = 8848
HOST = "127.0.0.1"
STATIC = Path(__file__).resolve().parent / "static"
FINAL_METRICS = pipeline.DATA / "final_metrics.json"  # the final run's report, part of the demo's data bundle

SPECIES = list(pipeline.SPECIES)
SPECIES_NAMES = {"MA": ("pine", "mänd"), "KS": ("birch", "kask"), "KU": ("spruce", "kuusk"),
                 "LV": ("grey alder", "hall lepp"), "LM": ("black alder", "sanglepp"),
                 "HB": ("aspen", "haab"), "OTHER": ("other", "muu")}
SETS = ["test", "validation", "calibration", "benchmark", "blocks", "young"]
BADGES = {"test": "test stand", "fit": "training stand", "validation": "validation stand",
          "calibration": "calibration stand", "protected": "not used", "not used": "not used"}
USED_ROLES = ("test", "fit", "validation", "calibration")

CONFIDENCE_HIGH_BELOW, CONFIDENCE_MEDIUM_BELOW = 10, 20  # expected error in pp
ESTONIA = (21.5, 57.3, 28.5, 60.0)  # west, south, east, north: the box the register lookup accepts
SQUARE_M = 5000
MAX_VERTICES = 2000
MAX_HECTARES = 400
MAX_SPAN_M = 5000  # the largest real stand spans 3.3 km
MAX_REGISTER_KM2 = 25
REGISTER_LIMIT = 5000
MAX_BODY_BYTES = 2_000_000
KEEP_JOBS = 200
KEEP_PIXELS = 20  # finished jobs whose pictures stay in memory

SCL_NAMES = {0: "no data", 1: "saturated or defective", 2: "dark area", 3: "cloud shadow", 4: "vegetation",
             5: "not vegetated", 6: "water", 7: "unclassified", 8: "cloud medium probability",
             9: "cloud high probability", 10: "thin cirrus", 11: "snow or ice"}
BAND_NAMES = ["Blue", "Green", "Red", "Near infrared", "Red edge 1", "Red edge 2", "Red edge 3", "Narrow NIR", "SWIR 1", "SWIR 2"]

# pipeline errors in plain words; the page shows them after "Could not run the model:"
PLAIN_ERRORS = [("no Sentinel-2 tile contains", "the area lies across two satellite tiles; draw it a little smaller or move it"),
                ("the polygon covers no 20 m cell", "the area is too small for the model; draw a larger one"),
                ("no scene of the season has a clear cell", "no clear satellite picture of this area in 2025"),
                ("no valid observation", "no usable satellite data over this area in 2025"),
                ("the catalogue has no usable scenes", "no satellite pictures of this area in 2025")]

STATIC_FILES = {"/": ("index.html", "text/html; charset=utf-8"),
                "/index.html": ("index.html", "text/html; charset=utf-8"),
                "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                "/style.css": ("style.css", "text/css; charset=utf-8"),
                "/viewer.js": ("viewer.js", "text/javascript; charset=utf-8"),
                "/viewer.css": ("viewer.css", "text/css; charset=utf-8")}


# ---------------------------------------------------------------- small helpers


class ApiError(Exception):
    """An error the client caused or a service failed: status code, readable text, extra fields."""

    def __init__(self, status, message, **extra):
        super().__init__(message)
        self.status, self.message, self.extra = status, message, extra


def json_default(value):
    """numpy values in API answers become plain numbers and lists."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"{type(value).__name__} is not JSON serialisable")


def one(query, name, default=None):
    values = query.get(name)
    if not values:
        if default is None:
            raise ApiError(400, f"parameter {name} is missing")
        return default
    return values[0]


def parse_int(text, name, low, high):
    try:
        value = int(text)
    except (TypeError, ValueError):
        raise ApiError(400, f"{name} must be an integer")
    if not low <= value <= high:
        raise ApiError(400, f"{name} must be between {low} and {high}")
    return value


def parse_stand_id(text):
    return parse_int(text, "stand id", 1, 2**62)


def parse_bbox(text):
    """west,south,east,north in degrees."""
    try:
        west, south, east, north = (float(v) for v in text.split(","))
    except ValueError:
        raise ApiError(400, "bbox must be four numbers: west,south,east,north")
    if not all(math.isfinite(v) for v in (west, south, east, north)) or not (west < east and south < north) \
            or not (-180 <= west and east <= 180 and -90 <= south and north <= 90):
        raise ApiError(400, "bbox must be west,south,east,north in degrees with west < east and south < north")
    return west, south, east, north


def parse_set(text):
    if text not in SETS:
        raise ApiError(400, f"unknown set {text!r}; sets are {', '.join(SETS)}")
    return text


def bbox_km2(west, south, east, north):
    """Approximate area of a lon/lat box in square kilometres."""
    middle = math.radians((south + north) / 2)
    return (east - west) * 111.32 * math.cos(middle) * (north - south) * 110.57


def location(geometry):
    """lon, lat of a point inside a WGS84 GeoJSON geometry, and its bounding box."""
    shape = shapely.geometry.shape(geometry)
    point = shape.representative_point()
    return {"lon": round(point.x, 6), "lat": round(point.y, 6), "bbox": [round(v, 6) for v in shape.bounds]}


def in_estonia(lon, lat):
    west, south, east, north = ESTONIA
    return west <= lon <= east and south <= lat <= north


def plain_error(text):
    for start, plain in PLAIN_ERRORS:
        if text.startswith(start):
            return plain
    return text


def outside_estonia(lon, lat):
    """True when the point is not in or next to a 5 km square that holds a stand of the dataset."""
    x, y = TO_3301.transform(lon, lat)
    if not (math.isfinite(x) and math.isfinite(y)):
        return True
    square = (math.floor(x / SQUARE_M), math.floor(y / SQUARE_M))
    return not any((square[0] + dx, square[1] + dy) in SQUARES for dx in (-1, 0, 1) for dy in (-1, 0, 1))


def confidence(expected_error_pp):
    if expected_error_pp < CONFIDENCE_HIGH_BELOW:
        return "high"
    if expected_error_pp < CONFIDENCE_MEDIUM_BELOW:
        return "medium"
    return "low"


def peers(label_shares, error_pp):
    """How this stand's error compares with the test stands of as many species: a stand of five
    species is harder than a pure one, so the comparison is with stands like it."""
    count = min(int((np.asarray(label_shares, dtype=np.float64) >= 0.05).sum()), 5)
    errors = PEER_ERRORS.get(count)
    if errors is None or error_pp is None:
        return None
    worse = len(errors) - int(np.searchsorted(errors, error_pp, side="right"))  # test stands with a larger error
    return {"species": count, "or_more": count == 5, "stands": int(len(errors)),
            "better_than_percent": round(100.0 * worse / len(errors)), "typical_error_pp": float(np.median(errors))}


def badge(role):
    """The one badge of a stand: test, training, validation or calibration stand, not used, or None
    for a stand the dataset did not have."""
    return BADGES.get(role)


# ---------------------------------------------------------------- meta


def build_meta():
    """Species, the About facts and the confidence groups, read once at start."""
    metrics = json.loads(FINAL_METRICS.read_text(encoding="utf-8"))
    frozen = json.loads((pipeline.DATA / "calibration.json").read_text(encoding="utf-8"))
    test = metrics["sets"]["test"]["corrected"][f"{frozen['primary_penalty']:g}"]
    groups = store.confidence_groups(CONFIDENCE_HIGH_BELOW, CONFIDENCE_MEDIUM_BELOW)
    return {
        "species": [{"code": code, "name_en": SPECIES_NAMES[code][0], "name_et": SPECIES_NAMES[code][1]} for code in SPECIES],
        "about": {"test_stands": test["stands"], "share_error_pp": test["share_error_pp"],
                  "dominant_accuracy_percent": test["dominant_accuracy_percent"]},
        "confidence": {"high_below_pp": CONFIDENCE_HIGH_BELOW, "medium_below_pp": CONFIDENCE_MEDIUM_BELOW,
                       "test": [{"level": level, **groups[level]} for level in ("high", "medium", "low")]},
    }


# ---------------------------------------------------------------- prediction jobs

TO_3301 = Transformer.from_crs(4326, 3301, always_xy=True)
ENSEMBLE = None
META = None
SQUARES = set()
JOBS = OrderedDict()  # job id -> job dict, oldest first
JOBS_LOCK = threading.Lock()
PEER_ERRORS = {}  # species count -> the test stands' sorted share errors, filled at start
WITH_PIXELS = []  # ids of the finished jobs that still hold their pictures, oldest first
WAITING = queue.Queue()


def validate_predict(body):
    """The checked request of POST /api/predict: {stand_id} or {geometry}; other keys are ignored."""
    if not isinstance(body, dict):
        raise ApiError(400, "the request body must be a JSON object")
    if "stand_id" in body:
        stand_id = body["stand_id"]
        if not isinstance(stand_id, int) or isinstance(stand_id, bool) or not 1 <= stand_id <= 2**62:
            raise ApiError(400, "stand_id must be a positive integer")
        return {"kind": "stand", "stand_id": stand_id}
    if "geometry" in body:
        return {"kind": "drawn", "polygon": drawn_polygon(body["geometry"])}
    raise ApiError(400, "send stand_id or geometry")


def drawn_polygon(geometry):
    """A drawn GeoJSON Polygon or MultiPolygon (WGS84), checked. Area and span are measured in the
    UTM zone of its centroid, so the limits hold anywhere on Earth."""
    if not isinstance(geometry, dict) or geometry.get("type") not in ("Polygon", "MultiPolygon"):
        raise ApiError(400, "geometry must be a GeoJSON Polygon or MultiPolygon")
    try:
        shape = shapely.geometry.shape(geometry)
    except (ValueError, TypeError, IndexError, KeyError, AttributeError):
        raise ApiError(400, "geometry is not readable GeoJSON")
    if shapely.get_num_coordinates(shape) > MAX_VERTICES:
        raise ApiError(400, f"the polygon has more than {MAX_VERTICES} vertices")
    coordinates = shapely.get_coordinates(shape)
    if len(coordinates) == 0 or not np.isfinite(coordinates).all():
        raise ApiError(400, "the polygon has no usable coordinates")
    if not (np.abs(coordinates[:, 0]) <= 180).all():
        raise ApiError(400, "the polygon must lie between 180 W and 180 E")
    if not ((coordinates[:, 1] >= -80) & (coordinates[:, 1] <= 84)).all():
        raise ApiError(400, "the polygon must lie between 80 S and 84 N")
    west, _, east, _ = shape.bounds
    if east - west > 1:  # a ring across the 180th meridian is a very wide one in degrees
        raise ApiError(400, f"the polygon spans more than {MAX_SPAN_M // 1000} km; draw a stand-sized area")
    centre = shape.centroid
    zone = int((centre.x + 180) // 6) % 60 + 1
    utm = (32600 if centre.y >= 0 else 32700) + zone
    moved = pipeline.to_crs(shape, 4326, utm)  # also makes it valid
    hectares = moved.area / 10_000
    if hectares <= 0:
        raise ApiError(400, "the polygon has no area")
    if hectares > MAX_HECTARES:
        raise ApiError(400, f"the polygon is {hectares:.0f} ha; at most {MAX_HECTARES} ha are allowed")
    left, bottom, right, top = moved.bounds
    if max(right - left, top - bottom) > MAX_SPAN_M:  # the read window follows the bounding box, not the area
        raise ApiError(400, f"the polygon spans more than {MAX_SPAN_M // 1000} km; draw a stand-sized area")
    return shape


def create_job(request):
    job = {"id": uuid.uuid4().hex, "status": "running", "request": request,
           "progress": {"stage": "waiting in the queue", "done": 0, "total": 0},
           "error": None, "result": None, "pixels": None}
    with JOBS_LOCK:
        JOBS[job["id"]] = job
        finished = [key for key, old in JOBS.items() if old["status"] != "running"]
        for key in finished[:max(0, len(finished) - KEEP_JOBS)]:
            del JOBS[key]
    WAITING.put(job)
    return job["id"]


def keep_pixels(job, pixels):
    """Keep the pictures of this job and drop those of jobs older than the last KEEP_PIXELS."""
    with JOBS_LOCK:
        job["pixels"] = pixels
        WITH_PIXELS.append(job["id"])
        while len(WITH_PIXELS) > KEEP_PIXELS:
            old = JOBS.get(WITH_PIXELS.pop(0))
            if old is not None:
                old["pixels"] = None


def job_view(job):
    """What GET /api/jobs/<id> returns."""
    view = {"status": job["status"], "progress": job["progress"]}
    if job["status"] == "error":
        view["error"] = job["error"]
    if job["status"] == "done":
        view["result"] = job["result"]
    return view


def worker():
    """Runs the queued jobs one after another, for as long as the server runs."""
    while True:
        job = WAITING.get()
        try:
            result, pixels = run_job(job)
            job["result"] = result
            keep_pixels(job, pixels)
            job["status"] = "done"
        except (ValueError, register.RegisterError) as error:  # both texts are written for people
            job["error"], job["status"] = plain_error(str(error)), "error"
        except requests.RequestException as error:
            host = urlparse(error.request.url).hostname if error.request is not None else "a service"
            job["error"], job["status"] = f"a request to {host} failed ({type(error).__name__})", "error"
        except Exception as error:
            traceback.print_exc()
            job["error"], job["status"] = f"the prediction failed: {type(error).__name__}: {error}", "error"
        request = job["request"]
        what = f"stand {request['stand_id']}" if request["kind"] == "stand" else "drawn"
        print(f"job {job['id'][:8]} {what} {job['status']}" + (f": {job['error']}" if job["error"] else ""), flush=True)


def stand_polygon_and_label(stand_id):
    """The polygon of a stand (the dataset's own when the dataset has the stand, else the
    register's), its label {shares, inventoried} or None, and the stored corrected shares of a
    scored stand or None."""
    polygon = store.snapshot_polygon(stand_id)
    scored = store.scored_record(stand_id)
    if scored is not None:
        label = {"shares": scored["register_shares"], "inventoried": scored["inventory_date"]}
        return polygon, label, scored["corrected"]
    try:
        record = register.stand(stand_id)
    except register.RegisterError:
        if polygon is None:
            raise
        record = None  # a dataset stand still runs without the register; it only has no label
    if polygon is None and record is None:
        raise ValueError(f"stand {stand_id} was not found in the register")
    if polygon is None:
        polygon = record["geometry_3301"]
    label = None
    if record is not None and record["shares"] is not None:
        label = {"shares": [float(record["shares"][code]) for code in SPECIES],
                 "inventoried": record["properties"].get("invent_kp")}
    return polygon, label, None


def run_job(job):
    """One prediction: polygon -> Sentinel-2 values -> the model -> the API's result and the pictures."""
    started = time.perf_counter()
    request = job["request"]
    label, stored = None, None

    def progress(state):
        job["progress"] = dict(state)

    job["progress"] = {"stage": "polygon", "done": 0, "total": 1}
    if request["kind"] == "stand":
        polygon, label, stored = stand_polygon_and_label(request["stand_id"])
        prepared = pipeline.prepare(polygon, training_scene_list=True, progress=progress)
    else:
        prepared = pipeline.prepare(request["polygon"], crs=4326, training_scene_list=False, progress=progress)

    job["progress"] = {"stage": "model", "done": 0, "total": 1}
    cells = prepared["cells"]
    prediction = ENSEMBLE.predict(prepared["x"], prepared["mask"], prepared["days"], cells["coverage"])
    shares = np.asarray(prediction["corrected"], dtype=np.float64)
    spread = calibration.apply_correction(ENSEMBLE.correction, prediction["members"])
    expected = float(prediction["expected_error_pp"])

    error_pp = None
    if label is not None:
        error_pp = float(calibration.share_error(shares[None], np.asarray(label["shares"], dtype=np.float64)[None])[0])
    matches = None
    if stored is not None:
        matches = bool(100 * np.abs(shares - np.asarray(stored)).max() <= 0.01)

    centre = prepared["polygon_tile"].centroid
    lon, lat = Transformer.from_crs(prepared["epsg"], 4326, always_xy=True).transform(centre.x, centre.y)
    outside = outside_estonia(lon, lat)

    order = sorted(range(len(prepared["scenes"])), key=lambda k: prepared["scenes"][k]["datetime"])
    scenes = [prepared["scenes"][k] for k in order]
    dates = [{"date": datetime.fromisoformat(scene["datetime"]).date().isoformat(),
              "clear_cells": int(scene["clear_cells"]), "valid_cells": int(scene["valid_cells"])} for scene in scenes]

    stats = prepared["stats"]
    result = {"kind": request["kind"], "tile": prepared["tile"],
              "cells": {"used": len(cells["row"]), "total": int(cells["cells_total"]), "geojson": cell_squares(cells, prepared["epsg"])},
              "dates": dates, "shares": shares.tolist(), "spread": spread.tolist(),
              "expected_error_pp": expected, "confidence": confidence(expected),
              "label": label, "error_pp": error_pp, "peers": peers(label["shares"], error_pp) if label else None,
              "matches_stored": matches, "outside_estonia": bool(outside),
              "stats": {"seconds": round(time.perf_counter() - started, 1), "files_read": stats["files_read"],
                        "from_cache": stats["from_cache"]}}
    return result, pictures(prepared, scenes, dates, order)


def cell_squares(cells, epsg):
    """The used cells as 20 m squares in WGS84, in the order the model reads them."""
    to_wgs84 = Transformer.from_crs(epsg, 4326, always_xy=True)
    half = pipeline.RES / 2
    x, y = cells["x"], cells["y"]
    corner_x = np.stack([x - half, x + half, x + half, x - half, x - half], axis=1)
    corner_y = np.stack([y - half, y - half, y + half, y + half, y - half], axis=1)
    lon, lat = to_wgs84.transform(corner_x, corner_y)
    features = []
    for i in range(len(x)):
        ring = [[round(float(a), 7), round(float(b), 7)] for a, b in zip(lon[i], lat[i])]
        features.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
                         "properties": {"index": i, "coverage": round(float(cells["coverage"][i]), 4)}})
    return {"type": "FeatureCollection", "features": features}


def pictures(prepared, scenes, dates, order):
    """The window's pictures of every date (scenes in time order), the polygon's outline and the
    read cells in picture coordinates: x right, y down, in units of 20 m * step from the top-left."""
    view = prepared["view"]
    step = view["step"]
    rows, cols = scenes[0]["view_scl"].shape
    # a thinned 10 m picture can be a pixel short of twice the 20 m one: pad with 0 (no data)
    bands10 = np.zeros((len(scenes), 4, 2 * rows, 2 * cols), dtype="<u2")
    for k, scene in enumerate(scenes):
        h, w = scene["view10"].shape[1:]
        bands10[k, :, :h, :w] = scene["view10"]
    bands20 = np.stack([scene["view20"] for scene in scenes]).astype("<u2")
    scl = np.stack([scene["view_scl"] for scene in scenes]).astype(np.uint8)

    size = pipeline.RES * step
    outline = []
    for part in shapely.get_parts(prepared["polygon_tile"]):
        if part.geom_type != "Polygon":
            continue
        for ring in [part.exterior, *part.interiors]:
            xy = np.asarray(ring.coords)
            outline.append(np.round(np.column_stack([(xy[:, 0] - view["x_left"]) / size, (view["y_top"] - xy[:, 1]) / size]), 3).tolist())
    cells = prepared["cells"]
    read = np.column_stack([(cells["col"] - view["col0"]) / step, (cells["row"] - view["row0"]) / step]).tolist()

    # which of the read cells went into the model on each date (clear and complete): [dates, cells], 1 or 0
    valid = np.ascontiguousarray(prepared["mask"][:, order].T).astype(np.uint8)

    return {"rows": rows, "cols": cols, "step": step, "dates": dates, "band_names": BAND_NAMES,
            "bands10": bands10, "bands20": bands20, "scl": scl, "scl_names": SCL_NAMES,
            "outline": outline, "cells": read, "valid": valid, "scale": 0.0001, "offset": -0.1}


# ---------------------------------------------------------------- GET endpoints


def get_meta(query):
    return META


def get_scored(query):
    west, south, east, north = parse_bbox(one(query, "bbox"))
    sets = [parse_set(name) for name in one(query, "sets", "test").split(",") if name]
    limit = parse_int(one(query, "limit", "3000"), "limit", 1, 20000)
    answer = store.scored_in_bbox(west, south, east, north, sets, limit)
    for feature in answer["features"]:  # the word the map colours by
        feature["properties"]["confidence"] = confidence(feature["properties"]["expected_error_pp"])
    return answer


def get_scored_random(query):
    set_name = parse_set(one(query, "set", "test"))
    min_cells = parse_int(one(query, "min_cells", "1"), "min_cells", 1, pipeline.MAX_CELLS)
    stand_id = store.random_scored(set_name, min_cells)
    if stand_id is None:
        raise ApiError(404, f"no stand of the {set_name} set has at least {min_cells} cells")
    where = store.scored_location(int(stand_id))
    return {"stand_id": where["stand_id"], "lon": where["lon"], "lat": where["lat"]}


def get_scored_stand(stand_id):
    record = store.scored_record(stand_id)
    if record is None:
        raise ApiError(404, f"stand {stand_id} was not scored in the final run")
    roster = store.roster_record(stand_id)
    # stands the run used are in scope; the others scored here are the protected comparison stands
    # (in scope when pole to mature) and the young set
    reasons = []
    if record["role"] not in USED_ROLES and record["stage"] not in register.LATER_STAGES:
        reasons.append(f"{register.stage_name(record['stage']) or 'unknown'} stage; trained on pole to mature stands")
    spread = calibration.apply_correction(ENSEMBLE.correction, np.asarray(record["members"], dtype=np.float64))
    return {**record, "spread": spread.tolist(), "ineligibility_reason": roster["ineligibility_reason"] if roster else None,
            "stage_name": register.stage_name(record["stage"]), "confidence": confidence(record["expected_error_pp"]),
            "in_scope": not reasons, "scope_reasons": reasons, "badge": badge(record["role"]),
            "peers": peers(record["register_shares"], record["error_pp"])}


def get_overview(query):
    return store.overview(parse_set(one(query, "set", "test")))


def get_find(query):
    stand_id = parse_stand_id(one(query, "id"))
    where = store.scored_location(stand_id)
    if where is not None:
        return {**where, "source": "scored"}
    record = register.stand(stand_id)
    if record is not None:
        return {"stand_id": stand_id, **location(record["geometry"]), "source": "register"}
    raise ApiError(404, f"stand {stand_id} is neither among the scored stands nor in the register")


def get_register(query):
    west, south, east, north = parse_bbox(one(query, "bbox"))
    area = bbox_km2(west, south, east, north)
    if area > MAX_REGISTER_KM2:
        raise ApiError(400, f"the area is about {area:.0f} km2; register stands are loaded for at most {MAX_REGISTER_KM2} km2,"
                            " zoom in", too_large=True)
    collection = register.stands_in_bbox(west, south, east, north, REGISTER_LIMIT)
    roles = store.roles([feature["properties"]["id"] for feature in collection["features"]])
    for feature in collection["features"]:
        feature["properties"]["role"] = roles.get(int(feature["properties"]["id"]))
    return collection


def get_register_stand(query):
    if "id" in query:
        record = register.stand(parse_stand_id(one(query, "id")))
    else:
        try:
            lon, lat = float(one(query, "lon")), float(one(query, "lat"))
        except ValueError:
            raise ApiError(400, "lon and lat must be numbers")
        if not in_estonia(lon, lat):
            raise ApiError(400, "the register covers Estonia only")
        record = register.stand_at(lon, lat)
    if record is None:
        raise ApiError(404, "no register stand found")
    stand_id = int(record["properties"]["id"])
    in_scope, reasons = register.in_scope(record["properties"], record["area_ha"], record["shares"], record["first_layer_sum"])
    roster = store.roster_record(stand_id)
    role = roster["final_role"] if roster else None
    answer = {key: value for key, value in record.items() if key != "geometry_3301"}
    answer.update({"role": role, "ineligibility_reason": roster["ineligibility_reason"] if roster else None,
                   "stage_name": register.stage_name(record["properties"].get("arengukl_kood")),
                   "in_scope": bool(in_scope), "scope_reasons": list(reasons), "badge": badge(role)})
    return answer


def get_job(job_id):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None:
        raise ApiError(404, "no such job; run the model again")
    return job_view(job)


def get_pixels(job_id):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        pixels = job["pixels"] if job else None
    if job is None:
        raise ApiError(404, "no such job; run the model again")
    if job["status"] == "running":
        raise ApiError(409, "the job is not finished")
    if job["status"] == "error":
        raise ApiError(404, "the job failed, so it has no pictures")
    if pixels is None:
        raise ApiError(410, "the pictures of this run are gone; run the model again")
    answer = dict(pixels)
    for name in ("bands10", "bands20", "scl", "valid"):
        answer[name] = base64.b64encode(pixels[name].tobytes()).decode("ascii")
    return answer


def route_get(path, query):
    """The answer of a GET API path, or ApiError."""
    if path == "/api/meta":
        return get_meta(query)
    if path == "/api/scored":
        return get_scored(query)
    if path == "/api/scored/random":
        return get_scored_random(query)
    if path.startswith("/api/scored/"):
        return get_scored_stand(parse_stand_id(path.removeprefix("/api/scored/")))
    if path == "/api/overview":
        return get_overview(query)
    if path == "/api/find":
        return get_find(query)
    if path == "/api/register":
        return get_register(query)
    if path == "/api/register/stand":
        return get_register_stand(query)
    if path.startswith("/api/jobs/") and path.endswith("/pixels"):
        return get_pixels(path.removeprefix("/api/jobs/").removesuffix("/pixels"))
    if path.startswith("/api/jobs/"):
        return get_job(path.removeprefix("/api/jobs/"))
    raise ApiError(404, f"no endpoint {path}")


# ---------------------------------------------------------------- HTTP


class Handler(BaseHTTPRequestHandler):
    server_version = "demo"

    def do_GET(self):
        started = time.perf_counter()
        url = urlparse(self.path)
        if url.path in STATIC_FILES:
            self.send_static(*STATIC_FILES[url.path])
        elif url.path.startswith("/api/"):
            self.answer(lambda: route_get(url.path, parse_qs(url.query)))
        else:
            self.send_json(404, {"error": f"not found: {url.path}"})
        self.log_line(started)

    def do_POST(self):
        started = time.perf_counter()
        url = urlparse(self.path)
        if url.path == "/api/predict":
            self.answer(self.post_predict)
        else:
            self.send_json(404, {"error": f"no endpoint {url.path}"})
        self.log_line(started)

    def post_predict(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise ApiError(400, "bad Content-Length")
        if length < 0 or length > MAX_BODY_BYTES:
            raise ApiError(400, "the request body is too large")
        try:
            body = json.loads(self.rfile.read(length) or b"null")
        except (ValueError, UnicodeDecodeError):
            raise ApiError(400, "the request body is not valid JSON")
        return {"job_id": create_job(validate_predict(body))}

    def answer(self, produce):
        """Run one API handler and send its JSON, or the error as {error}."""
        try:
            self.send_json(200, produce())
        except ApiError as error:
            self.send_json(error.status, {"error": error.message, **error.extra})
        except register.RegisterError as error:
            self.send_json(502, {"error": str(error)})
        except Exception as error:
            traceback.print_exc()
            self.send_json(500, {"error": f"internal error: {type(error).__name__}: {error}"})

    def send_json(self, status, value):
        body = json.dumps(value, default=json_default, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_static(self, name, content_type):
        path = STATIC / name
        if not path.is_file():
            self.send_json(404, {"error": f"{name} is missing"})
            return
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def send_response(self, code, message=None):
        self.status = code
        super().send_response(code, message)

    def log_line(self, started):
        print(f"{self.command} {self.path} {getattr(self, 'status', '-')} {1000 * (time.perf_counter() - started):.0f} ms", flush=True)

    def log_message(self, format, *args):
        pass  # one line per request comes from log_line


def main():
    global ENSEMBLE, META
    if not store.STORE.is_file():
        sys.exit(f"{store.STORE} is missing; get it with: .venv/bin/python -m demo.setup_data --download")
    torch.set_num_threads(4)
    ENSEMBLE = pipeline.Ensemble()
    META = build_meta()
    SQUARES.update(store.occupied_squares())
    PEER_ERRORS.update(store.test_errors_by_species())
    threading.Thread(target=worker, daemon=True).start()
    server = ThreadingHTTPServer((HOST, PORT if len(sys.argv) < 2 else int(sys.argv[1])), Handler)
    print(f"serving on http://{HOST}:{server.server_address[1]}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
