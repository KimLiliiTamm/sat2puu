"""Check whether the data collection plan is doable for one Estonian county.

Three independent checks:
  1. labels: Metsaregister stands inventoried 2022-2025 and their species rows
  2. scenes: Sentinel-2 L2A scenes per 10-day window, 1 March to 31 October 2025
  3. timed read: windowed COG reads for 50 stands from the clearest summer scene

A failing check is logged and the remaining checks still run. Run from the
repository root (paths are relative to the current working directory):

    uv run python scripts/feasibility_check.py --county Rapla
"""

import argparse
import json
import logging
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
from affine import Affine
from pyproj import Transformer
from rasterio.windows import Window
from requests.adapters import HTTPAdapter
from shapely import make_valid
from shapely.geometry import shape
from shapely.ops import transform
from urllib3.util.retry import Retry

sys.path.insert(0, "notebooks")
from grid_geometry import center_plan  # noqa: E402  centre-inside/on-boundary rule

WFS = "https://gsavalik.envir.ee/geoserver/metsaregister/wfs"
COUNTY_WFS = "https://gsavalik.envir.ee/geoserver/baasandmed/wfs"  # EHAK county boundaries
INVENT_FROM, INVENT_TO = "2022-01-01", "2025-12-31"
PAGE_SIZE = 10_000
IDS_PER_REQUEST = 400  # keeps GET URLs below server header limits

STAC = "https://earth-search.aws.element84.com/v1/search"
COLLECTION = "sentinel-2-c1-l2a"
DATETIME = "2025-03-01T00:00:00Z/2025-10-31T23:59:59Z"
SEASON_START = date(2025, 3, 1)
N_WINDOWS = 24  # 10-day windows; the last one runs 17 to 31 October
CANDIDATES_PER_WINDOW = 3
BANDS = ["blue", "green", "red", "nir", "rededge1", "rededge2", "rededge3", "nir08", "swir16", "swir22"]
ASSETS = BANDS + ["scl"]

SAMPLE_STANDS = 50
MAX_CELLS = 48
SEED = 2025

log = logging.getLogger("feasibility")
http = requests.Session()
http.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=5, status_forcelist=[502, 503, 504],
                                                     allowed_methods=None)))
state = {}  # data shared between checks (county, stands, scenes); results go in the returned dicts


def wfs_get(url, params, timeout=300):
    base = {"service": "WFS", "version": "2.0.0", "request": "GetFeature"}
    response = http.get(url, params={**base, **params}, timeout=timeout)
    response.raise_for_status()
    if "ExceptionReport" in response.text[:2000]:
        raise RuntimeError(response.text[:500])
    return response


def load_county(name):
    """County polygon in EPSG:3301 and its bounding boxes in EPSG:3301 and WGS84."""
    features = wfs_get(COUNTY_WFS, {"typeNames": "baasandmed:ehak_maakond", "srsName": "EPSG:3301",
                                    "outputFormat": "application/json",
                                    "CQL_FILTER": f"nimi = '{name} maakond'"}).json()["features"]
    if len(features) != 1:
        raise ValueError(f"Expected one county named '{name} maakond', got {len(features)}")
    polygon = shape(features[0]["geometry"])
    to_wgs84 = Transformer.from_crs(3301, 4326, always_xy=True)
    state["county"] = polygon
    state["bbox_3301"] = polygon.bounds
    state["bbox_wgs84"] = to_wgs84.transform_bounds(*polygon.bounds, densify_pts=21)


# ---------------------------------------------------------------- check 1


def fetch_elements(ids):
    params = {"typeNames": "metsaregister:eraldis_element", "outputFormat": "application/json",
              "CQL_FILTER": f"eraldis_id IN ({','.join(str(i) for i in ids)})"}
    features = wfs_get(WFS, params).json()["features"]
    return pd.DataFrame([f["properties"] for f in features])


def check_labels(out):
    x0, y0, x1, y1 = state["bbox_3301"]
    cql = (f"BBOX(shape,{x0},{y0},{x1},{y1},'EPSG:3301') "
           f"AND invent_kp >= '{INVENT_FROM}' AND invent_kp <= '{INVENT_TO}'")
    base = {"typeNames": "metsaregister:eraldis", "srsName": "EPSG:3301", "CQL_FILTER": cql}
    hits_text = wfs_get(WFS, {**base, "resultType": "hits"}).text
    matched = int(hits_text.split('numberMatched="')[1].split('"')[0])
    log.info("labels: %d stands in the county bbox, downloading in pages of %d", matched, PAGE_SIZE)

    pages = []
    for start in range(0, matched, PAGE_SIZE):
        page = wfs_get(WFS, {**base, "outputFormat": "application/json", "sortBy": "id",
                             "count": PAGE_SIZE, "startIndex": start}).json()
        pages.append(gpd.GeoDataFrame.from_features(page["features"], crs=3301))
        log.info("labels: stands %d/%d", start + len(page["features"]), matched)
    in_bbox = gpd.GeoDataFrame(pd.concat(pages, ignore_index=True).drop_duplicates("id"),
                               geometry="geometry", crs=3301)
    stands = in_bbox[in_bbox.geometry.centroid.within(state["county"])].copy()

    # Elements have no geometry, so fetch them by stand id in batches.
    ids = stands["id"].astype("int64").tolist()
    batches = [ids[i:i + IDS_PER_REQUEST] for i in range(0, len(ids), IDS_PER_REQUEST)]
    with ThreadPoolExecutor(4) as pool:
        elements = pd.concat(list(pool.map(fetch_elements, batches)), ignore_index=True)
    log.info("labels: %d element rows for %d stands", len(elements), len(stands))

    # Identify the join, storey and species fields from the columns.
    join_col = "eraldis_id" if "eraldis_id" in elements else "id"
    storey_col = next(c for c in elements.columns if "rinne" in c)
    species_col = next(c for c in elements.columns if "puuliik" in c)
    first = elements[(elements[storey_col].astype(str) == "1") & elements[species_col].notna()]
    stands["has_first_storey"] = stands["id"].astype("int64").isin(set(first[join_col].astype("int64")))
    stands["area_ha"] = stands.geometry.area / 10_000

    keywords = {"county": ["maakond", "county"],
                "municipality": ["omavalitsus", "vald", "kov", "linn", "municip"],
                "ownership": ["omand", "owner", "omanik"]}
    all_columns = list(stands.columns) + list(elements.columns)
    admin_columns = {kind: [c for c in all_columns if any(k in c.lower() for k in words)]
                     for kind, words in keywords.items()}

    area = stands["area_ha"]
    bins = pd.cut(area, [0, 0.25, 0.5, 1, np.inf], right=False,
                  labels=["<0.25", "0.25-0.5", "0.5-1", ">=1"]).value_counts().sort_index()

    state["stands"] = stands
    stands.to_file(out / "stands.gpkg", driver="GPKG")

    return {
        "bbox_3301": [round(v) for v in state["bbox_3301"]],
        "stand_columns": {c: str(t) for c, t in stands.drop(columns=["has_first_storey", "area_ha"]).dtypes.items()},
        "element_columns": {c: str(t) for c, t in elements.dtypes.items()},
        "join": f"eraldis.id = eraldis_element.{join_col}",
        "storey_field": storey_col,
        "species_field": species_col,
        "storey_values": elements[storey_col].astype(str).value_counts().to_dict(),
        "stands_in_bbox": int(len(in_bbox)),
        "total_stands": int(len(stands)),
        "element_rows": int(len(elements)),
        "stands_with_first_storey": int(stands["has_first_storey"].sum()),
        "stands_without_first_storey": int((~stands["has_first_storey"]).sum()),
        "admin_columns": admin_columns,
        "area_ha_quantiles": {str(q): round(float(area.quantile(q)), 3)
                              for q in (0, 0.05, 0.25, 0.5, 0.75, 0.95, 1)},
        "area_ha_bins": {k: int(v) for k, v in bins.items()},
        "invent_kp_range": [str(stands["invent_kp"].min()), str(stands["invent_kp"].max())],
    }


# ---------------------------------------------------------------- check 2


def check_scenes(out):
    body = {"collections": [COLLECTION], "bbox": list(state["bbox_wgs84"]), "datetime": DATETIME, "limit": 100}
    items, request = [], ("POST", STAC, body)
    while request:
        method, url, payload = request
        response = http.request(method, url, json=payload, timeout=120)
        response.raise_for_status()
        page = response.json()
        items += page["features"]
        log.info("scenes: %d items so far", len(items))
        link = next((l for l in page.get("links", []) if l["rel"] == "next"), None)
        request = None
        if link and page["features"]:
            next_body = link.get("body")
            if next_body is not None and link.get("merge"):
                next_body = {**payload, **next_body}
            request = (link.get("method", "GET"), link["href"], next_body)

    rows = []
    for item in items:
        p = item["properties"]
        row = {"id": item["id"], "grid:code": p.get("grid:code"), "datetime": p["datetime"],
               "eo:cloud_cover": p.get("eo:cloud_cover"), "view:sun_elevation": p.get("view:sun_elevation")}
        row.update({f"href_{a}": item["assets"].get(a, {}).get("href") for a in ASSETS})
        rows.append(row)
    scenes = pd.DataFrame(rows)
    scenes["datetime"] = pd.to_datetime(scenes["datetime"], utc=True, format="ISO8601")
    days = (scenes["datetime"].dt.date - SEASON_START).apply(lambda d: d.days)
    scenes["window"] = days.floordiv(10).clip(upper=N_WINDOWS - 1)

    ok80 = (scenes["eo:cloud_cover"] < 80) & (scenes["view:sun_elevation"] >= 12)
    ok50 = (scenes["eo:cloud_cover"] < 50) & (scenes["view:sun_elevation"] >= 12)
    windows = pd.DataFrame({"start": [str(SEASON_START + timedelta(days=10 * w)) for w in range(N_WINDOWS)]})
    windows["all"] = scenes.groupby("window").size()
    windows["cloud<80"] = scenes[ok80].groupby("window").size()
    windows["cloud<50"] = scenes[ok50].groupby("window").size()
    windows = windows.fillna(0).astype({"all": int, "cloud<80": int, "cloud<50": int})

    tiles = sorted(scenes["grid:code"].unique())
    per_tile80 = scenes[ok80].groupby(["grid:code", "window"]).size()
    per_tile50 = scenes[ok50].groupby(["grid:code", "window"]).size()
    zero80 = {t: [w for w in range(N_WINDOWS) if (t, w) not in per_tile80.index] for t in tiles}
    zero50 = {t: [w for w in range(N_WINDOWS) if (t, w) not in per_tile50.index] for t in tiles}
    full80 = {t: int(sum(per_tile80.get((t, w), 0) >= CANDIDATES_PER_WINDOW for w in range(N_WINDOWS)))
              for t in tiles}

    scenes.to_parquet(out / "scenes.parquet", index=False)
    state["scenes"], state["items"] = scenes, {item["id"]: item for item in items}

    return {
        "bbox_wgs84": [round(v, 4) for v in state["bbox_wgs84"]],
        "total_scenes": int(len(scenes)),
        "scenes_per_tile": scenes["grid:code"].value_counts().sort_index().to_dict(),
        "same_tile_same_datetime_duplicates": int(scenes.duplicated(["grid:code", "datetime"]).sum()),
        "per_window": windows.to_dict(orient="index"),
        "zero_windows_per_tile_cloud80": {t: len(w) for t, w in zero80.items()},
        "zero_window_indices_per_tile_cloud80": zero80,
        "zero_windows_per_tile_cloud50": {t: len(w) for t, w in zero50.items()},
        "windows_with_3_candidates_per_tile_cloud80": full80,
    }


# ---------------------------------------------------------------- check 3


def check_timed_read(out):
    stands, scenes, items = state["stands"], state["scenes"], state["items"]
    summer = scenes[scenes["datetime"].dt.month.isin([6, 7])].sort_values("eo:cloud_cover")

    # Lowest-cloud June/July scene whose tile footprint fully contains at least 50 stands.
    to_3301 = Transformer.from_crs(4326, 3301, always_xy=True).transform
    scene_id = inside = None
    for candidate in summer["id"]:
        footprint = transform(to_3301, shape(items[candidate]["geometry"]))
        inside = stands[stands.within(footprint)]
        if len(inside) >= SAMPLE_STANDS:
            scene_id = candidate
            break
    if scene_id is None:
        raise ValueError(f"No June/July scene contains {SAMPLE_STANDS} stands")
    item = items[scene_id]
    sample = inside.sample(SAMPLE_STANDS, random_state=SEED)
    rng = np.random.default_rng(SEED)

    scene_crs = item["properties"].get("proj:code") or f"EPSG:{item['properties']['proj:epsg']}"
    to_scene = Transformer.from_crs(3301, scene_crs, always_xy=True).transform
    scl = item["assets"]["scl"]
    grid20 = Affine(*scl["proj:transform"][:6])
    height20, width20 = scl["proj:shape"]

    # Cell plans are geometry only and not part of the timed read.
    plans, repaired, unplanned = [], 0, 0
    for stand_id, polygon in zip(sample["id"], sample.geometry):
        polygon = transform(to_scene, polygon)
        if not polygon.is_valid:
            polygon, repaired = make_valid(polygon), repaired + 1
        try:
            cells = center_plan(polygon, grid20, width20, height20)["cells"]
        except ValueError as error:
            log.warning("timed_read: no cell plan for stand %s: %s", stand_id, error)
            unplanned += 1
            continue
        if len(cells) > MAX_CELLS:
            cells = [cells[i] for i in sorted(rng.choice(len(cells), MAX_CELLS, replace=False))]
        plans.append((int(stand_id), [(c["grid_row"], c["grid_col"]) for c in cells]))

    env = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
               GDAL_HTTP_MAX_RETRY=3, GDAL_HTTP_TIMEOUT=60, GDAL_HTTP_MULTIRANGE="YES")
    out_ids, out_cells, out_refl, out_scl = [], [], [], []
    with rasterio.Env(**env):
        t0 = time.perf_counter()
        sources = {a: rasterio.open(item["assets"][a]["href"]) for a in ASSETS}
        t_open = time.perf_counter() - t0
        for stand_id, cells in plans:
            if not cells:
                continue
            rows, cols = np.array(cells).T
            r0, c0 = rows.min(), cols.min()
            h20, w20 = rows.max() - r0 + 1, cols.max() - c0 + 1
            values = []
            for asset in ASSETS:
                schema = item["assets"][asset]["raster:bands"][0]
                f = round(20 / schema["spatial_resolution"])  # 2 for 10 m bands, 1 for 20 m bands and SCL
                dn = sources[asset].read(1, window=Window(c0 * f, r0 * f, w20 * f, h20 * f))
                if asset == "scl":
                    out_scl.append(dn[rows - r0, cols - c0])
                    continue
                refl = dn.astype(float) * schema.get("scale", 1) + schema.get("offset", 0)
                refl[dn == schema.get("nodata", 0)] = np.nan
                # Mean of the 2x2 native 10 m pixels inside each 20 m cell, as in notebook 05.
                blocks = refl.reshape(h20, f, w20, f).mean(axis=(1, 3))
                values.append(blocks[rows - r0, cols - c0])
            out_refl.append(np.stack(values, axis=-1))
            out_ids.append(np.full(len(cells), stand_id))
            out_cells.append(np.array(cells))
        t_total = time.perf_counter() - t0
        for source in sources.values():
            source.close()

    counts = np.array([len(c) for _, c in plans])
    scl_all = np.concatenate(out_scl)
    np.savez_compressed(out / "timed_read.npz", stand_id=np.concatenate(out_ids),
                        row_col_20m=np.concatenate(out_cells), reflectance=np.concatenate(out_refl),
                        scl=scl_all, bands=np.array(BANDS), scene_id=np.array(scene_id))

    per_stand = (t_total - t_open) / len(plans)
    n_all = len(stands)
    one_scene_h = per_stand * n_all / 3600
    return {
        "scene_id": scene_id,
        "scene_cloud_cover": float(item["properties"]["eo:cloud_cover"]),
        "stands_inside_tile": int(len(inside)),
        "sampled_stands": len(plans),
        "stands_without_cell_plan": unplanned,
        "stands_without_center_cell": int((counts == 0).sum()),
        "polygons_repaired_after_reprojection": repaired,
        "open_seconds": round(t_open, 2),
        "total_seconds": round(t_total, 2),
        "seconds_per_stand": round(per_stand, 3),
        "cells_per_stand": {"min": int(counts.min()), "median": float(np.median(counts)), "max": int(counts.max())},
        "share_cells_scl_4_5": round(float(np.isin(scl_all, [4, 5]).mean()), 3),
        "all_county_stands": n_all,
        "extrapolated_hours_one_scene": round(one_scene_h, 2),
        "extrapolated_hours_24x3_scenes": round(one_scene_h * N_WINDOWS * CANDIDATES_PER_WINDOW, 1),
    }


# ---------------------------------------------------------------- report


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def failed(r):
    return "error" in r


def assumptions(results):
    ok, revisit = [], []
    labels, scenes, read = results["labels"], results["scenes"], results["timed_read"]
    if not failed(labels):
        n, with_first = labels["total_stands"], labels["stands_with_first_storey"]
        (ok if with_first / n >= 0.9 else revisit).append(
            f"Recent inventories (2022-2025) give {with_first:,} of {n:,} stands with first-storey species.")
        small = labels["area_ha_bins"].get("<0.25", 0) + labels["area_ha_bins"].get("0.25-0.5", 0)
        (ok if small / n < 0.2 else revisit).append(
            f"{small:,} stands ({small / n:.0%}) are under 0.5 ha, i.e. fewer than about 12 cells of 20 m.")
        admin = labels["admin_columns"]
        if admin["ownership"]:
            ok.append(f"Ownership column available for stratifying: {', '.join(admin['ownership'])}.")
        else:
            revisit.append("No ownership column in the WFS.")
    if not failed(scenes):
        zero = scenes["zero_windows_per_tile_cloud80"]
        worst = max(zero.values()) if zero else 0
        (ok if worst <= 2 else revisit).append(
            f"24 ten-day windows with cloud < 80 and sun >= 12: worst tile misses {worst} windows.")
        full = scenes["windows_with_3_candidates_per_tile_cloud80"]
        (ok if min(full.values()) >= 12 else revisit).append(
            f"Windows per tile with at least 3 candidates after the 80 filter: {full}.")
    if not failed(read):
        hours = read["extrapolated_hours_24x3_scenes"]
        (ok if hours <= 48 else revisit).append(
            f"Sequential windowed reads: {read['seconds_per_stand']} s per stand, about {hours:,} h for "
            f"24 x 3 scenes over all stands (before parallelism or block sharing).")
        cells = read["cells_per_stand"]
        (ok if cells["median"] >= 10 else revisit).append(
            f"Cells per stand (centre inside, cap 48): min {cells['min']}, median {cells['median']}, max {cells['max']}.")
    for name, r in results.items():
        if failed(r):
            revisit.append(f"Check '{name}' failed: {r['error']}")
    return ok, revisit


def write_report(results, county, out):
    md = [f"# {county} feasibility check", "",
          f"Run {datetime.now():%Y-%m-%d %H:%M}. Stands are kept when their centroid lies inside the EHAK "
          f"boundary of {county} maakond; scenes are searched over that boundary's bounding box.", ""]

    r = results["labels"]
    md += ["## 1. Labels (Metsaregister WFS)", ""]
    if failed(r):
        md += [f"Failed: {r['error']}", ""]
    else:
        md += [f"invent_kp {INVENT_FROM} to {INVENT_TO}; {r['stands_in_bbox']:,} stands in the county bbox, "
               f"{r['total_stands']:,} inside the county. Join {r['join']}; storey field `{r['storey_field']}` "
               f"(first storey = '1'), species `{r['species_field']}`.", "",
               table(["stands", "with first storey", "without", "element rows"],
                     [[r["total_stands"], r["stands_with_first_storey"], r["stands_without_first_storey"],
                       r["element_rows"]]]), "",
               table(["area ha", *r["area_ha_bins"]], [["stands", *r["area_ha_bins"].values()]]), "",
               "Area quantiles (ha): " + ", ".join(f"q{k}={v}" for k, v in r["area_ha_quantiles"].items()), "",
               f"County/municipality/ownership columns: {r['admin_columns']}. "
               f"Stand columns: {', '.join(r['stand_columns'])}. Element columns: {', '.join(r['element_columns'])}.", ""]

    r = results["scenes"]
    md += ["## 2. Scenes (Earth Search, 2025-03-01 to 2025-10-31)", ""]
    if failed(r):
        md += [f"Failed: {r['error']}", ""]
    else:
        md += [f"{r['total_scenes']} scenes; per tile {r['scenes_per_tile']}; "
               f"same tile and datetime duplicates: {r['same_tile_same_datetime_duplicates']}.", "",
               table(["window", "start", "all", "cloud<80", "cloud<50"],
                     [[w, v["start"], v["all"], v["cloud<80"], v["cloud<50"]] for w, v in r["per_window"].items()]), "",
               table(["tile", "zero windows (<80)", "zero windows (<50)", "windows with >=3 (<80)"],
                     [[t, n, r["zero_windows_per_tile_cloud50"][t], r["windows_with_3_candidates_per_tile_cloud80"][t]]
                      for t, n in r["zero_windows_per_tile_cloud80"].items()]), ""]

    r = results["timed_read"]
    md += ["## 3. Timed read", ""]
    if failed(r):
        md += [f"Failed: {r['error']}", ""]
    else:
        c = r["cells_per_stand"]
        md += [f"Scene {r['scene_id']} (cloud {r['scene_cloud_cover']}%), {r['sampled_stands']} of "
               f"{r['stands_inside_tile']} stands inside the tile, 11 assets, one sequential thread.", "",
               table(["total s", "open s", "s/stand", "cells min/median/max", "SCL 4/5 share",
                      "h, 1 scene", "h, 24x3 scenes"],
                     [[r["total_seconds"], r["open_seconds"], r["seconds_per_stand"],
                       f"{c['min']}/{c['median']}/{c['max']}", r["share_cells_scl_4_5"],
                       r["extrapolated_hours_one_scene"], r["extrapolated_hours_24x3_scenes"]]]), "",
               f"Extrapolated to {r['all_county_stands']:,} stands. Random stands share few COG blocks, so "
               "a spatially ordered bulk read should be faster than this estimate.", ""]

    ok, revisit = assumptions(results)
    md += ["## Plan assumptions confirmed", ""] + [f"- {x}" for x in ok or ["none"]] + [""]
    md += ["## Plan assumptions to revisit", ""] + [f"- {x}" for x in revisit or ["none"]] + [""]
    text = "\n".join(md)
    (out / "report.md").write_text(text, encoding="utf-8")
    return text


def run(name, func, *args):
    log.info("---- %s", name)
    t0 = time.perf_counter()
    try:
        result = func(*args)
    except Exception as error:
        log.error("%s failed: %s\n%s", name, error, traceback.format_exc())
        result = {"error": f"{type(error).__name__}: {error}"}
    result["seconds"] = round(time.perf_counter() - t0, 1)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--county", default="Rapla", help="EHAK county name without 'maakond', e.g. Rapla, Tartu")
    parser.add_argument("--out", default="data/feasibility", help="output folder, relative to the working directory")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    load_county(args.county)  # every check needs the boundary, so a failure here stops the run
    results = {"labels": run("labels", check_labels, out), "scenes": run("scenes", check_scenes, out)}
    if "stands" in state and "scenes" in state:
        results["timed_read"] = run("timed_read", check_timed_read, out)
    else:
        results["timed_read"] = {"error": "needs checks 1 and 2"}

    (out / "feasibility.json").write_text(json.dumps({"county": args.county, **results}, indent=2, default=str),
                                          encoding="utf-8")
    print("\n" + write_report(results, args.county, out))
    print("Files in", out)
    for path in sorted(out.iterdir()):
        print(" ", path)


if __name__ == "__main__":
    main()
