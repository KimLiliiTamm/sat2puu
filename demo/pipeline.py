"""One polygon -> the model's inputs -> a prediction, built the way the national dataset was.

Each step mirrors one script of the pipeline:

    pick_tile       scripts/01_scenes.py assign_tiles
    plan_cells      scripts/01_scenes.py centre_cells and maximin, rocket/cell_coverage.py
    choose_scenes   scripts/01_scenes.py choose_tile, on the polygon's own cells
    read_scenes     scripts/02_download.py extract, but only the polygon's window of every file
    features        the packing recipe: SCL 4 or 5, all 22 values present, 10 bands, 4 sub-pixel stds
    Ensemble        rocket/predict.py member_outputs and sat2puu/calibration.py

For 2025 the scenes are the ones the national dataset was built from (scenes_2025.json), so a
stand of that dataset gets the same inputs here as in training. For another year the scenes are
searched in the public catalogue and chosen for this polygon alone.
"""

import hashlib
import json
import math
import os
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import rasterio
import requests
import shapely
import torch
from pyproj import Transformer
from rasterio.windows import Window
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from sat2puu import calibration
from sat2puu.model import LIVE_FEATURES, SPECIES, OpticalCompositionModel

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/final_ensemble"
CACHE = DATA / "cache"

STAC = "https://earth-search.aws.element84.com/v1/search"
COLLECTION = "sentinel-2-c1-l2a"
USER_AGENT = "forest-composition-demo"

RES = 20  # metres, the cell grid
MAX_CELLS = 128
N_WINDOWS = 24  # ten-day windows from 15 March
MAX_CLOUD, MIN_SUN = 80, 12
CLEAR_SCL = (4, 5)  # vegetation, not vegetated
B10 = ["blue", "green", "red", "nir"]
B20 = ["rededge1", "rededge2", "rededge3", "nir08", "swir16", "swir22"]
BANDS = B10 + B20
SUBPIXELS = [(0, 0), (0, 1), (1, 0), (1, 1)]  # (row, col) offsets of the 10 m pixels inside a 20 m cell
READ_THREADS = 48
VIEW_MARGIN = 2  # cells of surroundings around the polygon in the stored pictures
VIEW_MAX_CELLS = 10_000  # a larger window is thinned to about this many 20 m cells for the pictures
SCENE_RULE = "rank2-second-clearest"  # change it whenever choose_scenes or the catalogue filters change: it is part of the cache key

GDAL_OPTIONS = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",  # do not list the bucket folder
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MAX_RETRY": "4",
    "GDAL_HTTP_RETRY_DELAY": "1",
    "GDAL_HTTP_TIMEOUT": "60",
    "GDAL_HTTP_USERAGENT": USER_AGENT,
    "VSI_CACHE": "TRUE",
}

SCENES_2025 = json.loads((DATA / "scenes_2025.json").read_text(encoding="utf-8"))
TILES = SCENES_2025["tiles"]


# ---------------------------------------------------------------- geometry


def to_crs(geometry, source, target):
    transformer = Transformer.from_crs(source, target, always_xy=True)
    moved = shapely.transform(geometry, lambda xy: np.column_stack(transformer.transform(xy[:, 0], xy[:, 1])))
    return shapely.make_valid(moved, method="structure", keep_collapsed=False)  # as scripts/01_scenes.py does


def pick_tile(polygon, crs=3301):
    """Among the tiles whose grid contains the whole polygon, the one whose centre is nearest to the
    polygon's centroid, both measured in the tile's own projection. Returns (tile, polygon in that
    projection), or (None, None) when no tile contains it. The dataset's own tiles come first;
    for a polygon outside them the catalogue is asked which tiles cover the place."""
    for attempt in ("dataset tiles", "catalogue"):
        best, best_distance, best_polygon = None, math.inf, None
        by_epsg = {}
        for tile in sorted(TILES, key=lambda t: (TILES[t]["epsg"], t)):
            grid = TILES[tile]
            if grid["epsg"] not in by_epsg:
                by_epsg[grid["epsg"]] = to_crs(polygon, crs, grid["epsg"])
            moved = by_epsg[grid["epsg"]]
            x0, y1 = grid["x0"], grid["y0"]  # y0 of the grid is its top edge
            x1, y0 = x0 + grid["width"] * RES, y1 - grid["height"] * RES
            left, bottom, right, top = moved.bounds
            inside = left >= x0 and right <= x1 and bottom >= y0 and top <= y1
            centroid = moved.centroid
            distance = math.hypot(centroid.x - (x0 + x1) / 2, centroid.y - (y0 + y1) / 2)
            if inside and distance < best_distance:
                best, best_distance, best_polygon = tile, distance, moved
        if best is not None or attempt == "catalogue" or not find_tiles(to_crs(polygon, crs, 4326)):
            return best, best_polygon
    return None, None


def find_tiles(polygon_wgs84):
    """Ask the catalogue which Sentinel-2 tiles cover a place outside the dataset's tiles and add
    their 20 m grids to TILES. Returns how many tiles were new."""
    west, south, east, north = polygon_wgs84.bounds
    body = {"collections": [COLLECTION], "bbox": [west, south, east, north],
            "datetime": "2025-06-01T00:00:00Z/2025-07-15T23:59:59Z", "limit": 100}
    response = requests.post(STAC, json=body, headers={"User-Agent": USER_AGENT}, timeout=60)
    response.raise_for_status()
    new = 0
    for item in response.json()["features"]:
        p, scl = item["properties"], item["assets"].get("scl", {})
        tile = p.get("grid:code", "").removeprefix("MGRS-")
        transform, shape = scl.get("proj:transform"), scl.get("proj:shape")
        code = p.get("proj:epsg") or scl.get("proj:epsg") or (p.get("proj:code") or scl.get("proj:code") or ":").split(":")[1]
        if not tile or tile in TILES or transform is None or not code or (transform[0], transform[4]) != (RES, -RES):
            continue
        TILES[tile] = {"epsg": int(code), "x0": float(transform[2]), "y0": float(transform[5]),
                       "height": int(shape[0]), "width": int(shape[1])}
        new += 1
    return new


def maximin(rows, cols, centroid_row, centroid_col):
    """Order up to MAX_CELLS cells so that every prefix is spread out: start at the cell nearest
    the centroid, then repeatedly add the cell farthest from all cells picked so far."""
    r, c = rows.astype(np.int64), cols.astype(np.int64)
    first = int(np.argmin((r + 0.5 - centroid_row) ** 2 + (c + 0.5 - centroid_col) ** 2))
    picked = [first]
    nearest = (r - r[first]) ** 2 + (c - c[first]) ** 2
    for _ in range(min(len(r), MAX_CELLS) - 1):
        following = int(np.argmax(nearest))
        picked.append(following)
        np.minimum(nearest, (r - r[following]) ** 2 + (c - c[following]) ** 2, out=nearest)
    return np.array(picked)


def plan_cells(polygon, grid):
    """The polygon's 20 m cells: those whose centre the polygon covers, at most 128 in maximin
    order, with the share of each cell's area inside the polygon."""
    x0, y0, height, width = grid["x0"], grid["y0"], grid["height"], grid["width"]
    left, bottom, right, top = polygon.bounds
    c0 = int(np.clip(math.floor((left - x0) / RES), 0, width - 1))
    c1 = int(np.clip(math.ceil((right - x0) / RES) - 1, 0, width - 1))
    r0 = int(np.clip(math.floor((y0 - top) / RES), 0, height - 1))
    r1 = int(np.clip(math.ceil((y0 - bottom) / RES) - 1, 0, height - 1))
    row, col = np.meshgrid(np.arange(r0, r1 + 1), np.arange(c0, c1 + 1), indexing="ij")
    row, col = row.ravel(), col.ravel()  # row-major, as in the pipeline
    x, y = x0 + (col + 0.5) * RES, y0 - (row + 0.5) * RES

    shapely.prepare(polygon)
    centre = shapely.intersects_xy(polygon, x, y)
    row, col, x, y = row[centre], col[centre], x[centre], y[centre]
    total = len(row)
    if total == 0:
        return None
    centroid = polygon.centroid
    order = maximin(row, col, (y0 - centroid.y) / RES, (centroid.x - x0) / RES)
    row, col, x, y = row[order], col[order], x[order], y[order]

    half = RES / 2
    squares = shapely.box(x - half, y - half, x + half, y + half)
    full_inside = shapely.covers(polygon, squares)
    coverage = np.ones(len(row), dtype=np.float32)
    edge = ~full_inside
    coverage[edge] = shapely.area(shapely.intersection(polygon, squares[edge])) / (RES * RES)
    return {"row": row, "col": col, "x": x, "y": y, "full_inside": full_inside,
            "coverage": np.clip(coverage, 0, 1), "cells_total": total}


# ---------------------------------------------------------------- scenes


def window_of(day, year):
    return (day - date(year, 3, 15)).days // 10


def training_scenes(tile):
    """The rank 1 and rank 2 scenes of 2025 that the national dataset used on this tile."""
    return [dict(scene) for scene in SCENES_2025["chosen"].get(tile, [])]


def search_scenes(tile, year):
    """Candidate scenes of one tile and season from the public catalogue, with the pipeline's
    filters: cloud below 80 %, sun at least 12 degrees, the newest version per acquisition time,
    and the same 20 m grid as the tile."""
    grid = TILES[tile]
    start, end = date(year, 3, 15), date(year, 3, 15) + timedelta(days=10 * N_WINDOWS - 1)
    body = {"collections": [COLLECTION], "query": {"grid:code": {"eq": f"MGRS-{tile}"}},
            "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z", "limit": 100}
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    # the search is a POST, so retries must be allowed for it; short waits, someone is watching
    session.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1, status_forcelist=[502, 503, 504], allowed_methods=None)))
    items, request = [], ("POST", STAC, body)
    while request:
        method, url, payload = request
        response = session.request(method, url, json=payload, timeout=120)
        response.raise_for_status()
        page = response.json()
        items += page["features"]
        link = next((l for l in page.get("links", []) if l["rel"] == "next"), None)
        request = None
        if link and page["features"]:
            following = link.get("body")
            if following is not None and link.get("merge"):
                following = {**payload, **following}
            request = (link.get("method", "GET"), link["href"], following)

    newest = {}
    for item in items:
        p, assets = item["properties"], item["assets"]
        if not (p.get("eo:cloud_cover", 100) < MAX_CLOUD and p.get("view:sun_elevation", 0) >= MIN_SUN):
            continue
        if any(asset not in assets for asset in BANDS + ["scl"]):
            continue
        scl = assets["scl"]
        transform, shape = scl.get("proj:transform"), scl.get("proj:shape")
        if transform is None or tuple(transform[:6]) != (RES, 0, grid["x0"], 0, -RES, grid["y0"]) \
                or tuple(shape) != (grid["height"], grid["width"]):
            continue
        moment = datetime.fromisoformat(p["datetime"].replace("Z", "+00:00"))
        scene = {"scene_id": item["id"], "datetime": moment.isoformat(), "window": window_of(moment.date(), year),
                 "hrefs": {asset: assets[asset]["href"] for asset in BANDS + ["scl"]},
                 "_version": (p.get("updated") or p.get("created") or "", p.get("s2:processing_baseline") or "", item["id"])}
        if not 0 <= scene["window"] < N_WINDOWS:
            continue
        if p["datetime"] not in newest or scene["_version"] > newest[p["datetime"]]["_version"]:
            newest[p["datetime"]] = scene
    scenes = sorted(newest.values(), key=lambda s: (s["datetime"], s["scene_id"]))
    for scene in scenes:
        del scene["_version"]
    return scenes


def choose_scenes(scenes, clear):
    """Rank 1 and 2 per ten-day window, on this polygon's own cells. Rank 1 is the scene with the
    most clear cells, as in choose_tile of scripts/01_scenes.py. That script ranks scenes over a
    whole tile, so a training stand got two scenes in nearly every window; on one polygon its
    rule would almost never add a rank 2. So rank 2 here is the second-clearest scene (with at
    least one clear cell), which gives a polygon about as many dates as a training stand had.
    clear: bool [scene, cell]. Returns the chosen scenes in time order, each with its rank."""
    chosen = []
    for w in range(N_WINDOWS):
        columns = [i for i, scene in enumerate(scenes) if scene["window"] == w]  # earliest first, so ties go early
        if not columns:
            continue
        n_clear = clear[columns].sum(axis=1)
        first = int(np.argmax(n_clear))
        if n_clear[first] == 0:
            continue
        chosen.append((columns[first], 1))
        gain = n_clear.copy()
        gain[first] = 0
        second = int(np.argmax(gain))
        if gain[second] > 0:
            chosen.append((columns[second], 2))
    chosen.sort()
    return [{**scenes[i], "rank": rank} for i, rank in chosen], [i for i, _ in chosen]


# ---------------------------------------------------------------- reading


def read_window(href, grid, factor, window):
    """One file's values over the polygon's window. factor: 1 for a 20 m file, 2 for a 10 m file.
    window: (first row, first column, rows, columns) on the 20 m grid."""
    row0, col0, rows, cols = window
    try:
        with rasterio.Env(**GDAL_OPTIONS):
            with rasterio.open(href) as source:
                resolution = RES / factor
                expected = (resolution, 0.0, grid["x0"], 0.0, -resolution, grid["y0"])
                if source.crs.to_epsg() != grid["epsg"] or source.shape != (grid["height"] * factor, grid["width"] * factor) \
                        or not np.allclose(tuple(source.transform)[:6], expected):
                    raise ValueError(f"{href}: not on the tile grid")
                values = source.read(1, window=Window(col0 * factor, row0 * factor, cols * factor, rows * factor))
                return values, (source.scales[0], source.offsets[0], source.nodata)
    except rasterio.errors.RasterioIOError as error:  # the bare message names neither scene nor band
        raise ValueError(f"reading {'/'.join(href.rsplit('/', 2)[-2:])} failed: {error}") from error


def read_scenes(scenes, cells, grid, progress=None, choose=False):
    """Raw values of the polygon's cells in every scene: first the scene classification of all
    scenes, then the ten bands of the scenes worth reading (with choose=True the rank 1 and 2
    scenes per window, otherwise every scene with at least one clear cell).

    Returns the scenes kept (in time order, each with b10 [cells, 4, 4], b20 [cells, 6] and
    scl [cells]) and how many files were read."""
    rows, cols = cells["row"], cells["col"]
    # the window read: the polygon's cells and a few cells of surroundings for the pictures
    row0, col0 = max(int(rows.min()) - VIEW_MARGIN, 0), max(int(cols.min()) - VIEW_MARGIN, 0)
    row1 = min(int(rows.max()) + VIEW_MARGIN, grid["height"] - 1)
    col1 = min(int(cols.max()) + VIEW_MARGIN, grid["width"] - 1)
    window = (row0, col0, row1 - row0 + 1, col1 - col0 + 1)
    step = max(1, math.ceil(math.sqrt(window[2] * window[3] / VIEW_MAX_CELLS)))  # large windows are thinned for the pictures
    r, c = rows - row0, cols - col0
    files = 0

    def report(stage, done, total):
        if progress:
            progress({"stage": stage, "done": done, "total": total})

    pool = ThreadPoolExecutor(READ_THREADS)
    try:
        report("scene classification", 0, len(scenes))
        jobs = [pool.submit(read_window, scene["hrefs"]["scl"], grid, 1, window) for scene in scenes]
        scl, scl_views = [], []
        for done, job in enumerate(jobs, 1):
            values, _ = job.result()
            scl.append(values[r, c])
            scl_views.append(values[::step, ::step].astype(np.uint8))
            report("scene classification", done, len(scenes))
        files += len(scenes)
        clear = np.isin(np.array(scl), CLEAR_SCL)  # [scene, cell]

        if choose:
            kept, positions = choose_scenes(scenes, clear)
        else:
            positions = [i for i in range(len(scenes)) if clear[i].any()]
            kept = [dict(scenes[i]) for i in positions]

        report("bands", 0, len(kept) * len(BANDS))
        jobs = {(k, band): pool.submit(read_window, scene["hrefs"][band], grid, 2 if band in B10 else 1, window)
                for k, scene in enumerate(kept) for band in BANDS}
        done = 0
        for k, scene in enumerate(kept):
            b10 = np.empty((len(rows), len(B10), len(SUBPIXELS)), np.uint16)
            b20 = np.empty((len(rows), len(B20)), np.uint16)
            view10, view20 = [], []
            for i, band in enumerate(B10):
                values, info = jobs[(k, band)].result()
                check_scaling(scene, band, info)
                for s, (dr, dc) in enumerate(SUBPIXELS):
                    b10[:, i, s] = values[2 * r + dr, 2 * c + dc]
                view10.append(values[::step, ::step])
                done += 1
            for i, band in enumerate(B20):
                values, info = jobs[(k, band)].result()
                check_scaling(scene, band, info)
                b20[:, i] = values[r, c]
                view20.append(values[::step, ::step])
                done += 1
            scene["b10"], scene["b20"], scene["scl"] = b10, b20, scl[positions[k]].astype(np.uint8)
            # the window as pictures: [4, 2h, 2w] at 10 m, [6, h, w] at 20 m and the classes [h, w] (thinned by step)
            scene["view10"], scene["view20"], scene["view_scl"] = np.stack(view10), np.stack(view20), scl_views[positions[k]]
            report("bands", done, len(kept) * len(BANDS))
        files += len(kept) * len(BANDS)
    except BaseException:  # stop the queued reads at the first failure instead of waiting for all of them
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown()
    view = {"row0": row0, "col0": col0, "rows": window[2], "cols": window[3], "step": step}
    return kept, {"scenes_looked_at": len(scenes), "files_read": files, "view": view}


def check_scaling(scene, band, info):
    """The recipe assumes reflectance = value * 0.0001 - 0.1 and 0 for no data, as in all 599 training scenes."""
    scale, offset, nodata = info
    if not (abs(scale - 0.0001) < 1e-10 and abs(offset + 0.1) < 1e-8 and nodata == 0):
        raise ValueError(f"{scene['scene_id']} {band}: scale {scale}, offset {offset}, nodata {nodata}; "
                         "the model's inputs assume 0.0001, -0.1 and 0")


# ---------------------------------------------------------------- features


def features(b10, b20, scl):
    """The 18 channels of one scene, as the release was packed: ten band values (a 10 m band is the
    mean of its four sub-pixels), four standard deviations over the sub-pixels, four ones.
    A cell is valid when its class is 4 or 5 and none of its 22 values is 0 (no data)."""
    valid = np.isin(scl, CLEAR_SCL) & (b10 != 0).all(axis=(1, 2)) & (b20 != 0).all(axis=1)
    ten = b10.astype(np.float64) * 0.0001 - 0.1
    twenty = b20.astype(np.float64) * 0.0001 - 0.1
    values = np.concatenate([ten.mean(axis=2), twenty, ten.std(axis=2, ddof=0), np.isfinite(ten).mean(axis=2)], axis=1)
    values = values.astype(np.float32)
    values[~valid] = np.nan
    return values, valid


def model_inputs(kept):
    """x float16 [cells, dates, 18] (0 where invalid, rounded as the training cache was), mask
    [cells, dates] and the day of year of every date."""
    x, mask, days = [], [], []
    for scene in kept:
        values, valid = features(scene["b10"], scene["b20"], scene["scl"])
        x.append(np.where(valid[:, None], values, 0).astype(np.float16))
        mask.append(valid)
        days.append(datetime.fromisoformat(scene["datetime"]).timetuple().tm_yday)
    return np.stack(x, axis=1), np.stack(mask, axis=1), np.array(days, dtype=np.float32)


# ---------------------------------------------------------------- model


class Ensemble:
    """The four final members, the frozen correction and the expected-error estimate."""

    def __init__(self, folder=DATA):
        self.members = []
        for path in sorted((folder / "members").glob("*/model_final.pt")):
            member = torch.load(path, map_location="cpu", weights_only=False)
            priors, spec = member["priors"], member["model_spec"]
            model = OpticalCompositionModel("optical_mean", priors["composition_prior"], priors["dominant_prior"], priors["purity_prior"],
                                            hidden=spec["hidden"], cell_inside=spec.get("cell_inside", False),
                                            compact=spec.get("compact_inputs", False), extra_layers=spec.get("extra_layers", (0, 0, 0)))
            model.load_state_dict(member["model"])
            model.eval()
            assert spec.get("compact_inputs") and spec.get("cell_inside") == "coverage", "the demo builds compact inputs with cell coverage"
            assert list(member["scaler"]["feature_names"]) == list(LIVE_FEATURES)
            self.members.append({"name": path.parent.name, "model": model, "scaler": member["scaler"]})
        assert len(self.members) == 4, f"expected 4 members under {folder / 'members'}, found {len(self.members)}"
        frozen = json.loads((folder / "calibration.json").read_text(encoding="utf-8"))
        self.penalty = frozen["primary_penalty"]
        self.correction = frozen["corrections"][f"{self.penalty:g}"]
        self.first_member_correction = frozen["own_corrections"]["first_member"]
        self.estimator = joblib.load(folder / "confidence.joblib")

    def predict(self, x, mask, days, coverage):
        """x float16 [cells, dates, 18], mask bool [cells, dates], days [dates], coverage [cells]."""
        channels = len(LIVE_FEATURES)
        raw = torch.from_numpy(x[:, :, :channels].astype(np.float32))[None]
        mask_t = torch.from_numpy(mask)[None]
        days_t = torch.from_numpy(days)[None]
        inside = torch.from_numpy(coverage.astype(np.float32))[None]
        outputs = []
        with torch.inference_mode():
            for member in self.members:
                scaler = member["scaler"]
                mean, scale = torch.tensor(scaler["mean"], dtype=torch.float32), torch.tensor(scaler["scale"], dtype=torch.float32)
                scaled = ((raw - mean) / scale).clamp(-scaler["clip"], scaler["clip"])
                scaled = torch.where(mask_t[..., None], scaled, torch.zeros_like(scaled))
                composition, aux = member["model"](scaled, mask_t, days_t, return_aux=True, inside=inside)
                outputs.append({"composition": composition[0].double().numpy(), "dominant": aux["dominant"][0].double().numpy(),
                                "purity": float(aux["purity"][0])})
        shares = np.mean([o["composition"] for o in outputs], axis=0)
        dominant = np.mean([o["dominant"] for o in outputs], axis=0)
        purity = float(np.mean([o["purity"] for o in outputs]))
        corrected = calibration.apply_correction(self.correction, shares[None])[0]
        expected = float(self.estimator.predict(calibration.confidence_features(shares[None], dominant[None], np.array([purity])))[0])
        first = calibration.apply_correction(self.first_member_correction, outputs[0]["composition"][None])[0]
        return {"species": list(SPECIES), "corrected": corrected, "uncorrected": shares,
                "members": np.stack([o["composition"] for o in outputs]), "first_member_corrected": first,
                "dominant_head": dominant, "purity_head": purity, "expected_error_pp": expected}


# ---------------------------------------------------------------- one polygon


def prepare(polygon, year=2025, training_scene_list=True, progress=None, use_cache=True, crs=3301):
    """Everything the model needs for one polygon (in EPSG:3301, or in `crs`). On the dataset's
    tiles with year 2025 and training_scene_list the scenes are the national dataset's own;
    otherwise they are searched and chosen for this polygon. Raw values and the pictures of the
    polygon's window are kept under data/final_ensemble/cache."""
    started = time.perf_counter()
    tile, polygon = pick_tile(polygon, crs)
    if tile is None:
        raise ValueError("no Sentinel-2 tile contains this polygon whole (it may lie across two tiles)")
    grid = TILES[tile]
    cells = plan_cells(polygon, grid)
    if cells is None:
        raise ValueError("the polygon covers no 20 m cell centre (it is too small or too narrow)")
    own_list = year == 2025 and training_scene_list and tile in SCENES_2025["chosen"]

    # the training list is fixed; searched lists depend on the scene rule, so the rule is part of their key
    identity = ["with pictures", tile, cells["row"].tolist(), cells["col"].tolist(), year, own_list] + ([] if own_list else [SCENE_RULE])
    key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:20]
    cached = CACHE / f"{key}.npz"
    kept = None
    if use_cache and cached.exists():
        try:
            stored = np.load(cached, allow_pickle=False)
            kept = json.loads(str(stored["scenes"]))
            for k, scene in enumerate(kept):
                scene["b10"], scene["b20"], scene["scl"] = stored["b10"][k], stored["b20"][k], stored["scl"][k]
                scene["view10"], scene["view20"], scene["view_scl"] = stored["view10"][k], stored["view20"][k], stored["view_scl"][k]
            stats = {**json.loads(str(stored["stats"])), "from_cache": True}
        except (zipfile.BadZipFile, KeyError, ValueError, OSError):  # a broken file: delete it and read again
            cached.unlink(missing_ok=True)
            kept = None
    if kept is None:
        if progress:
            progress({"stage": "scene list", "done": 0, "total": 1})
        scenes = training_scenes(tile) if own_list else search_scenes(tile, year)
        if not scenes:
            raise ValueError(f"the catalogue has no usable scenes of tile {tile} for {year}")
        kept, stats = read_scenes(scenes, cells, grid, progress, choose=not own_list)
        stats["from_cache"] = False
        if kept:
            CACHE.mkdir(parents=True, exist_ok=True)
            arrays = ("b10", "b20", "scl", "view10", "view20", "view_scl")
            listing = [{k: v for k, v in scene.items() if k not in arrays + ("hrefs",)} for scene in kept]
            temporary = cached.with_name(f"{cached.name}.{os.getpid()}.{threading.get_ident()}.part")  # no two writers share a file
            with open(temporary, "wb") as f:
                np.savez_compressed(f, scenes=np.array(json.dumps(listing)), stats=np.array(json.dumps(stats)),
                                    **{name: np.stack([s[name] for s in kept]) for name in arrays})
            temporary.replace(cached)
    if not kept:
        raise ValueError("no scene of the season has a clear cell over this polygon")

    x, mask, days = model_inputs(kept)
    if not mask.any():
        raise ValueError("no valid observation over this polygon")
    for k, scene in enumerate(kept):
        scene["clear_cells"] = int(np.isin(scene["scl"], CLEAR_SCL).sum())
        scene["valid_cells"] = int(mask[:, k].sum())
    stats["seconds"] = round(time.perf_counter() - started, 1)
    # where the pictures sit: the window's top-left corner in the tile's projection, cells of 20 m x step
    view = {**stats["view"], "x_left": grid["x0"] + stats["view"]["col0"] * RES, "y_top": grid["y0"] - stats["view"]["row0"] * RES}
    return {"tile": tile, "epsg": grid["epsg"], "year": year, "training_scene_list": own_list, "cells": cells,
            "scenes": kept, "x": x, "mask": mask, "days": days, "stats": stats, "view": view, "polygon_tile": polygon}
