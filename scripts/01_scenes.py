"""Choose the Sentinel-2 scenes to download and the 20 m cells that represent each stand.

Inputs are the stands_<county>.gpkg files written by 00_labels.py (EPSG:3301). Stages:

    scenes  Earth Search STAC items 2025-03-15 to 2025-11-09, cloud < 80, sun >= 12, newest
            version per tile and datetime, tiles that fully contain at least one stand
    cells   each stand (area_ha >= 0.25) goes to one tile; its cells are the tile's 20 m pixels
            whose centre the stand covers (center_plan() rule), at most 128, in maximin order
    scl     download the whole SCL file of every candidate scene
    choose  clear fraction (SCL 4 or 5) per stand and scene; per tile and 10-day window pick
            scene 1 (most clear stands) and scene 2 (most extra clear stands), then report

Every stage skips outputs that already exist unless --force. Files are written to a .part
name and renamed, so a killed job never leaves a half file. Run from the repository root:

    uv run --no-sync python scripts/01_scenes.py --stage all
    uv run --no-sync python scripts/01_scenes.py --stage cells --tile 35VLF --force
"""

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
import shapely
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Same endpoint, collection and asset keys as scripts/feasibility_check.py.
STAC = "https://earth-search.aws.element84.com/v1/search"
COLLECTION = "sentinel-2-c1-l2a"
ESTONIA_BBOX = [21.5, 57.3, 28.5, 60.0]  # WGS84 lon/lat, mainland and islands with a margin
SEASON_START, SEASON_END = date(2025, 3, 15), date(2025, 11, 9)
DATETIME = f"{SEASON_START}T00:00:00Z/{SEASON_END}T23:59:59Z"
N_WINDOWS = 24  # 10-day windows; 2025-03-15 + 240 days = 2025-11-10
MAX_CLOUD, MIN_SUN = 80, 12
BANDS = ["blue", "green", "red", "nir", "rededge1", "rededge2", "rededge3", "nir08", "swir16", "swir22"]
ASSETS = BANDS + ["scl"]

RES = 20  # metres, the SCL grid
MIN_AREA_HA = 0.25
MAX_CELLS = 128
CLEAR_SCL = (4, 5)  # vegetation, not vegetated
CLEAR_FRACTION = 0.5
MIN_WINDOWS = 12
STAND_CHUNK = 2000  # stands per vectorised geometry batch, bounds memory per worker
GRID_COLS = ["epsg", "grid_x0", "grid_y0", "grid_height", "grid_width"]

http = requests.Session()
http.mount("https://", HTTPAdapter(pool_maxsize=64, max_retries=Retry(
    total=3, backoff_factor=5, status_forcelist=[502, 503, 504], allowed_methods=None)))


# ---------------------------------------------------------------- helpers


def write_parquet(frame, path):
    tmp = path.with_name(path.name + ".part")
    frame.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def write_csv(frame, path):
    tmp = path.with_name(path.name + ".part")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def window_dates(w):
    start = SEASON_START + timedelta(days=10 * w)
    return start, start + timedelta(days=9)


_stands = {}


def load_stands(ref, workers):
    """All stands from stands_<county>.gpkg, loaded once per run."""
    if "all" not in _stands:
        files = sorted(ref.glob("stands_*.gpkg"))
        assert files, f"no stands_*.gpkg in {ref}"
        with ThreadPoolExecutor(workers) as pool:
            parts = list(pool.map(lambda f: gpd.read_file(f, columns=["stand_id", "county", "area_ha"]), files))
        stands = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=parts[0].crs)
        assert stands.crs.to_epsg() == 3301, f"stands are in {stands.crs}, expected EPSG:3301"
        assert stands["stand_id"].is_unique, "stand_id not unique across counties"
        print(f"  {len(stands):,} stands from {len(files)} counties")
        _stands["all"] = stands
    return _stands["all"]


def tile_grids(scenes):
    """One row per tile: CRS and the 20 m SCL grid. All scenes of a tile must share it."""
    differing = scenes.groupby("tile")[GRID_COLS].nunique().gt(1).any(axis=1)
    assert not differing.any(), f"tiles whose scenes disagree on the grid: {list(differing[differing].index)}"
    return scenes.drop_duplicates("tile").set_index("tile")[GRID_COLS].sort_index()


def assign_tiles(stands, grids):
    """Tile per stand: among tiles whose full grid extent contains the whole stand, the one whose
    centre is nearest to the stand centroid, both measured in that tile's CRS. Ties go to the
    first tile in (epsg, tile) order. Returns the tile per stand (None if no tile contains it),
    the tiles that contain at least one stand, and the stand geometries per tile CRS."""
    best = np.full(len(stands), None, dtype=object)
    best_d = np.full(len(stands), np.inf)
    containing, by_epsg = set(), {}
    for epsg, group in grids.groupby("epsg"):
        geoms = stands.geometry.to_crs(epsg).to_numpy()
        by_epsg[epsg] = geoms
        b = shapely.bounds(geoms)
        centroids = shapely.centroid(geoms)
        cx, cy = shapely.get_x(centroids), shapely.get_y(centroids)
        for tile, g in group.sort_index().iterrows():
            x0, y1 = g["grid_x0"], g["grid_y0"]  # y0 of the grid is its top edge
            x1, y0 = x0 + g["grid_width"] * RES, y1 - g["grid_height"] * RES
            inside = (b[:, 0] >= x0) & (b[:, 2] <= x1) & (b[:, 1] >= y0) & (b[:, 3] <= y1)
            if inside.any():
                containing.add(tile)
            d = np.hypot(cx - (x0 + x1) / 2, cy - (y0 + y1) / 2)
            better = inside & (d < best_d)
            best[better], best_d[better] = tile, d[better]
    return best, containing, by_epsg


# ---------------------------------------------------------------- stage scenes


def stac_items():
    """All items of the season over Estonia, following 'next' links (as in feasibility_check.py)."""
    body = {"collections": [COLLECTION], "bbox": ESTONIA_BBOX, "datetime": DATETIME, "limit": 100}
    items, request = [], ("POST", STAC, body)
    while request:
        method, url, payload = request
        response = http.request(method, url, json=payload, timeout=120)
        response.raise_for_status()
        page = response.json()
        items += page["features"]
        print(f"  {len(items):,} STAC items so far", flush=True)
        link = next((l for l in page.get("links", []) if l["rel"] == "next"), None)
        request = None
        if link and page["features"]:
            next_body = link.get("body")
            if next_body is not None and link.get("merge"):
                next_body = {**payload, **next_body}
            request = (link.get("method", "GET"), link["href"], next_body)
    return items


def scene_row(item):
    p, assets = item["properties"], item["assets"]
    scl = assets["scl"]
    code = p.get("proj:epsg") or scl.get("proj:epsg") or (p.get("proj:code") or scl["proj:code"]).split(":")[1]
    a, b, x0, d, e, y0 = scl["proj:transform"][:6]
    assert (a, b, d, e) == (RES, 0, 0, -RES), f"{item['id']}: SCL grid is not a north-up 20 m grid"
    row = {"scene_id": item["id"], "tile": p["grid:code"].removeprefix("MGRS-"), "datetime": p["datetime"],
           "cloud_cover": p.get("eo:cloud_cover"), "sun_elevation": p.get("view:sun_elevation"),
           "epsg": int(code), "grid_x0": float(x0), "grid_y0": float(y0),
           "grid_height": int(scl["proj:shape"][0]), "grid_width": int(scl["proj:shape"][1]),
           "_version": p.get("updated") or p.get("created") or "",
           "_baseline": p.get("s2:processing_baseline") or ""}
    for asset in ASSETS:
        row[f"href_{asset}"] = assets[asset]["href"]
        row[f"bytes_{asset}"] = assets[asset].get("file:size")
    return row


def stage_scenes(ref, workers, force):
    path = ref / "scenes.parquet"
    if path.exists() and not force:
        print(f"== scenes: {path} exists, skipping")
        return
    print("== scenes")
    scenes = pd.DataFrame([scene_row(item) for item in stac_items()])
    scenes["datetime"] = pd.to_datetime(scenes["datetime"], utc=True, format="ISO8601")
    scenes["date"] = scenes["datetime"].dt.date
    scenes["window"] = scenes["date"].map(lambda d: (d - SEASON_START).days // 10)
    assert scenes["window"].between(0, N_WINDOWS - 1).all(), "scene outside the 24 windows"
    print(f"  {len(scenes):,} items, {scenes['tile'].nunique()} tiles")

    scenes = scenes[(scenes["cloud_cover"] < MAX_CLOUD) & (scenes["sun_elevation"] >= MIN_SUN)]
    print(f"  {len(scenes):,} with cloud < {MAX_CLOUD} and sun elevation >= {MIN_SUN}")
    scenes = (scenes.sort_values(["tile", "datetime", "_version", "_baseline", "scene_id"])
              .drop_duplicates(["tile", "datetime"], keep="last").drop(columns=["_version", "_baseline"]))
    print(f"  {len(scenes):,} after keeping the newest version per tile and datetime")

    stands = load_stands(ref, workers)
    stands = stands[stands["area_ha"] >= MIN_AREA_HA]
    _, containing, _ = assign_tiles(stands, tile_grids(scenes))
    dropped = sorted(set(scenes["tile"]) - containing)
    scenes = scenes[scenes["tile"].isin(containing)].sort_values(["tile", "datetime"]).reset_index(drop=True)
    print(f"  dropped tiles without a whole stand: {dropped}")
    print(f"  {len(scenes):,} candidate scenes on {scenes['tile'].nunique()} tiles")

    for asset in ASSETS:
        scenes[f"bytes_{asset}"] = scenes[f"bytes_{asset}"].astype("Int64")  # missing file:size stays <NA>
    columns = (["scene_id", "tile", "datetime", "date", "window", "cloud_cover", "sun_elevation"] + GRID_COLS
               + [f"href_{a}" for a in ASSETS] + [f"bytes_{a}" for a in ASSETS])
    write_parquet(scenes[columns], path)


# ---------------------------------------------------------------- stage cells


def centre_cells(geoms, x0, y0, height, width):
    """Cells whose centre is covered by the stand, the center_plan() rule in notebooks/grid_geometry.py
    (covers(point), which for a point equals intersects: boundary in, hole interiors out). Vectorised
    over the cells of each stand's bounding box. full_inside is center_plan()'s fully_contained test,
    covers(cell square). Returns stand index, row, col and full_inside, in row-major order per stand."""
    b = shapely.bounds(geoms)
    c0 = np.clip(np.floor((b[:, 0] - x0) / RES), 0, width - 1).astype(np.int64)
    c1 = np.clip(np.ceil((b[:, 2] - x0) / RES) - 1, 0, width - 1).astype(np.int64)
    r0 = np.clip(np.floor((y0 - b[:, 3]) / RES), 0, height - 1).astype(np.int64)
    r1 = np.clip(np.ceil((y0 - b[:, 1]) / RES) - 1, 0, height - 1).astype(np.int64)
    n_cols = c1 - c0 + 1
    n = (r1 - r0 + 1) * n_cols
    stand = np.repeat(np.arange(len(geoms)), n)
    k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    row, col = r0[stand] + k // n_cols[stand], c0[stand] + k % n_cols[stand]
    x, y = x0 + (col + 0.5) * RES, y0 - (row + 0.5) * RES

    centre = shapely.intersects_xy(geoms[stand], x, y)
    stand, row, col, x, y = stand[centre], row[centre], col[centre], x[centre], y[centre]
    half = RES / 2
    full_inside = shapely.covers(geoms[stand], shapely.box(x - half, y - half, x + half, y + half))
    return stand, row, col, full_inside


def maximin(rows, cols, centroid_row, centroid_col):
    """NEW implementation (not the frozen model's code): order up to MAX_CELLS cells so that every
    prefix is spread out. Start at the cell whose centre is nearest the stand centroid, then
    repeatedly add the cell farthest from all cells picked so far. Cells come in row-major order,
    so argmin/argmax ties go to the lowest row, then the lowest column. Returns the picked
    positions in picking order; the first k are the stand's k-cell maximin selection."""
    r, c = rows.astype(np.int64), cols.astype(np.int64)
    first = int(np.argmin((r + 0.5 - centroid_row) ** 2 + (c + 0.5 - centroid_col) ** 2))
    picked = [first]
    nearest = (r - r[first]) ** 2 + (c - c[first]) ** 2  # integer squared distance to the picked set
    for _ in range(min(len(r), MAX_CELLS) - 1):
        nxt = int(np.argmax(nearest))  # unpicked cells are > 0, picked ones are 0
        picked.append(nxt)
        np.minimum(nearest, (r - r[nxt]) ** 2 + (c - c[nxt]) ** 2, out=nearest)
    return np.array(picked)


def tile_cells(tile, grid, stand_ids, geoms, ref):
    """Worker: cells of all stands assigned to one tile. Writes cells_<tile>.parquet and
    cell_counts_<tile>.parquet (n_cells_total, n_cells_used for every assigned stand)."""
    t0 = time.perf_counter()
    x0, y0, height, width = grid["grid_x0"], grid["grid_y0"], int(grid["grid_height"]), int(grid["grid_width"])
    shapely.prepare(geoms)
    centroids = shapely.centroid(geoms)
    centroid_col = (shapely.get_x(centroids) - x0) / RES
    centroid_row = (y0 - shapely.get_y(centroids)) / RES
    parts, totals = [], []
    for start in range(0, len(geoms), STAND_CHUNK):
        chunk = slice(start, start + STAND_CHUNK)
        stand, row, col, full_inside = centre_cells(geoms[chunk], x0, y0, height, width)
        total = np.bincount(stand, minlength=len(geoms[chunk]))
        totals.append(total)
        first = np.cumsum(total) - total
        order = [first[i] + maximin(row[first[i]:first[i] + total[i]], col[first[i]:first[i] + total[i]],
                                    centroid_row[start + i], centroid_col[start + i])
                 for i in np.flatnonzero(total > 0)]
        if not order:
            continue
        sel = np.concatenate(order)  # stand by stand, each in maximin order
        parts.append(pd.DataFrame({"stand_id": stand_ids[start + stand[sel]],
                                   "cell_idx": np.concatenate([np.arange(len(o)) for o in order]).astype(np.int16),
                                   "row": row[sel].astype(np.int16), "col": col[sel].astype(np.int16),
                                   "x": x0 + (col[sel] + 0.5) * RES, "y": y0 - (row[sel] + 0.5) * RES,
                                   "full_inside": full_inside[sel]}))
    cells = pd.concat(parts, ignore_index=True)
    total = np.concatenate(totals)
    counts = pd.DataFrame({"stand_id": stand_ids, "n_cells_total": total, "n_cells_used": np.minimum(total, MAX_CELLS)})

    assert cells["row"].between(0, height - 1).all() and cells["col"].between(0, width - 1).all(), tile
    assert (cells.groupby("stand_id").size().reindex(stand_ids, fill_value=0).to_numpy()
            == counts["n_cells_used"].to_numpy()).all(), f"{tile}: cell rows do not match counts"
    write_parquet(cells, ref / f"cells_{tile}.parquet")
    write_parquet(counts, ref / f"cell_counts_{tile}.parquet")
    return tile, len(stand_ids), len(cells), time.perf_counter() - t0


def stage_cells(ref, only_tile, workers, force):
    grids = tile_grids(pd.read_parquet(ref / "scenes.parquet", columns=["tile"] + GRID_COLS))
    if only_tile and only_tile not in grids.index:
        raise SystemExit(f"tile {only_tile} not in scenes.parquet; tiles: {list(grids.index)}")
    final = [ref / "stand_tiles.parquet", ref / "filter_table_cells.csv"]
    if only_tile is None and not force and all(p.exists() for p in final):
        tiles = pd.read_parquet(final[0], columns=["tile"])["tile"].unique()
        if all((ref / f"cells_{t}.parquet").exists() for t in tiles):
            print("== cells: outputs exist, skipping")
            return
    print("== cells")
    t0 = time.perf_counter()
    stands_all = load_stands(ref, workers)
    stands = stands_all[stands_all["area_ha"] >= MIN_AREA_HA].reset_index(drop=True)
    assigned, _, by_epsg = assign_tiles(stands, grids)
    stands["tile"] = assigned  # None where no tile's grid contains the whole stand; geoms stay aligned
    no_tile = stands[stands["tile"].isna()]
    placed = stands[stands["tile"].notna()]
    print(f"  tiles assigned in {time.perf_counter() - t0:.0f} s; stands per tile:",
          placed["tile"].value_counts().sort_index().to_dict())
    if len(no_tile):
        print(f"  {len(no_tile):,} stands lie in no tile's grid and are dropped:", no_tile["stand_id"].tolist())

    todo = [t for t in sorted(placed["tile"].unique()) if (only_tile is None or t == only_tile)
            and (force or not (ref / f"cells_{t}.parquet").exists() or not (ref / f"cell_counts_{t}.parquet").exists())]
    with ProcessPoolExecutor(workers) as pool:
        futures = []
        for tile in todo:
            mask = (stands["tile"] == tile).to_numpy()
            geoms = by_epsg[grids.loc[tile, "epsg"]][mask].copy()
            invalid = ~shapely.is_valid(geoms)
            geoms[invalid] = shapely.make_valid(geoms[invalid], method="structure", keep_collapsed=False)
            futures.append(pool.submit(tile_cells, tile, grids.loc[tile], stands["stand_id"].to_numpy()[mask],
                                       geoms, ref))
        for future in as_completed(futures):
            tile, n_stands, n_cells, seconds = future.result()
            print(f"  {tile}: {n_stands:,} stands, {n_cells:,} cells, {seconds:.0f} s", flush=True)

    tiles = sorted(placed["tile"].unique())
    if not all((ref / f"cell_counts_{t}.parquet").exists() for t in tiles):
        print("  not all tiles have cells yet; stand_tiles.parquet and the filter table are written once they do")
        return
    counts = pd.concat([pd.read_parquet(ref / f"cell_counts_{t}.parquet").assign(tile=t) for t in tiles])
    assert counts["stand_id"].is_unique and len(counts) == len(placed), "a stand is counted on 0 or 2+ tiles"
    counts = placed[["stand_id", "county", "tile"]].merge(counts, on=["stand_id", "tile"], validate="1:1")
    kept = counts[counts["n_cells_total"] > 0]  # no cell centre inside: no pixel data possible
    assert kept["n_cells_used"].between(1, MAX_CELLS).all(), f"kept stand outside 1 to {MAX_CELLS} cells"
    for tile in tiles:
        cells = pd.read_parquet(ref / f"cells_{tile}.parquet", columns=["stand_id", "row", "col"])
        g = grids.loc[tile]
        assert cells["row"].between(0, g["grid_height"] - 1).all() and cells["col"].between(0, g["grid_width"] - 1).all()
        per_stand = cells.groupby("stand_id").size()
        expected = kept[kept["tile"] == tile].set_index("stand_id")["n_cells_used"]
        assert per_stand.sort_index().equals(expected.sort_index().rename(None)), f"{tile}: cells disagree with counts"
    stand_tiles = kept[["stand_id", "county", "tile", "n_cells_total", "n_cells_used"]].sort_values("stand_id")
    write_parquet(stand_tiles, final[0])

    table = pd.DataFrame({
        "stands_before": stands_all.groupby("county").size(),
        "stands_area_ge_0_25ha": stands.groupby("county").size(),
        "stands_no_tile_dropped": no_tile.groupby("county").size(),
        "stands_zero_cells_dropped": counts[counts["n_cells_total"] == 0].groupby("county").size(),
        "stands_over_48_cells": kept[kept["n_cells_total"] > 48].groupby("county").size(),
        f"stands_over_{MAX_CELLS}_cells": kept[kept["n_cells_total"] > MAX_CELLS].groupby("county").size(),
        "stands_kept": kept.groupby("county").size(),
        "median_cells_total": kept.groupby("county")["n_cells_total"].median(),
    }).fillna(0).rename_axis("county").reset_index()
    total = table.drop(columns="county").sum().to_frame().T.assign(county="ALL")
    total["median_cells_total"] = kept["n_cells_total"].median()
    table = pd.concat([table, total[table.columns]], ignore_index=True)
    write_csv(table, final[1])
    print(table.to_string(index=False))
    print(f"  {len(stand_tiles):,} stands kept, {stand_tiles['n_cells_used'].sum():,} cells, "
          f"{time.perf_counter() - t0:.0f} s")


# ---------------------------------------------------------------- stage scl


def cell_tiles(ref, only_tile):
    tiles = sorted(p.stem.removeprefix("cells_") for p in ref.glob("cells_*.parquet"))
    return [t for t in tiles if only_tile is None or t == only_tile]


def download(url, path, force):
    """Plain HTTPS GET to path via a .part file; 3 attempts on top of the session's retries."""
    if path.exists() and not force:
        return 0
    tmp = path.with_name(path.name + ".part")
    for attempt in range(1, 4):
        try:
            with http.get(url, stream=True, timeout=120) as response:
                response.raise_for_status()
                expected = int(response.headers.get("Content-Length", -1))
                with open(tmp, "wb") as f:
                    for chunk in response.iter_content(1 << 20):
                        f.write(chunk)
            size = tmp.stat().st_size
            if expected >= 0 and size != expected:
                raise OSError(f"got {size} of {expected} bytes")
            os.replace(tmp, path)
            return size
        except (requests.RequestException, OSError) as error:
            if attempt == 3:
                raise RuntimeError(f"{url}: {error}") from error
            time.sleep(10 * attempt)


def stage_scl(ref, raw, only_tile, workers, force):
    print("== scl")
    scenes = pd.read_parquet(ref / "scenes.parquet", columns=["scene_id", "tile", "href_scl"])
    scenes = scenes[scenes["tile"].isin(cell_tiles(ref, only_tile))]
    jobs = [(row.href_scl, raw / "scl" / row.tile / f"{row.scene_id}.tif") for row in scenes.itertuples()]
    for tile in scenes["tile"].unique():
        (raw / "scl" / tile).mkdir(parents=True, exist_ok=True)
    todo = [(url, path) for url, path in jobs if force or not path.exists()]
    print(f"  {len(jobs):,} SCL files on {scenes['tile'].nunique()} tiles, {len(todo):,} to download")
    t0, done, nbytes, errors = time.perf_counter(), 0, 0, []
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(download, url, path, force): url for url, path in todo}
        for future in as_completed(futures):
            try:
                nbytes += future.result()
            except RuntimeError as error:
                errors.append(str(error))
            done += 1
            if done % 100 == 0 or done == len(todo):
                print(f"  {done:,}/{len(todo):,} files, {nbytes / 1e9:.1f} GB, "
                      f"{time.perf_counter() - t0:.0f} s", flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} downloads failed:\n" + "\n".join(errors[:20]))


# ---------------------------------------------------------------- stage choose


def tile_quality(tile, grid, tile_scenes, ref, raw):
    """Worker: clear fraction (SCL 4 or 5) of every stand in every candidate scene of one tile."""
    t0 = time.perf_counter()
    cells = pd.read_parquet(ref / f"cells_{tile}.parquet", columns=["stand_id", "row", "col"])
    codes, ids = pd.factorize(cells["stand_id"])
    n_cells = np.bincount(codes)
    rows, cols = cells["row"].to_numpy(), cells["col"].to_numpy()
    transform = (RES, 0.0, grid["grid_x0"], 0.0, -RES, grid["grid_y0"])
    parts = []
    for scene in tile_scenes.itertuples():
        path = raw / "scl" / tile / f"{scene.scene_id}.tif"
        assert path.exists(), f"{path} missing; run --stage scl first"
        with rasterio.open(path) as src:
            assert src.shape == (grid["grid_height"], grid["grid_width"]), f"{path}: shape {src.shape}"
            assert np.allclose(tuple(src.transform)[:6], transform), f"{path}: transform {src.transform}"
            scl = src.read(1)
        clear = np.isin(scl[rows, cols], CLEAR_SCL)
        parts.append(pd.DataFrame({"stand_id": ids, "scene_id": scene.scene_id, "window": np.int8(scene.window),
                                   "clear_fraction": (np.bincount(codes, clear) / n_cells).astype(np.float32)}))
    quality = pd.concat(parts, ignore_index=True)
    quality["scene_id"] = quality["scene_id"].astype("category")
    write_parquet(quality, ref / f"stand_scene_quality_{tile}.parquet")
    return tile, len(ids), len(tile_scenes), time.perf_counter() - t0


def choose_tile(tile, quality, tile_scenes):
    """Rank 1 and 2 scenes per window of one tile, plus per-stand usable-window flags."""
    tile_scenes = tile_scenes.sort_values(["datetime", "scene_id"]).reset_index(drop=True)
    stand_codes, stand_ids = pd.factorize(quality["stand_id"])
    scene_codes = pd.Index(tile_scenes["scene_id"]).get_indexer(quality["scene_id"].astype(str))
    assert (scene_codes >= 0).all() and len(np.unique(scene_codes)) == len(tile_scenes), f"{tile}: scenes missing"
    clear = np.zeros((len(stand_ids), len(tile_scenes)), dtype=bool)
    clear[stand_codes, scene_codes] = quality["clear_fraction"].to_numpy() >= CLEAR_FRACTION
    use1 = np.zeros((len(stand_ids), N_WINDOWS), dtype=bool)
    use12 = use1.copy()
    chosen = []
    for w in range(N_WINDOWS):
        columns = np.flatnonzero(tile_scenes["window"].to_numpy() == w)  # earliest first, so ties go early
        if len(columns) == 0:
            continue
        m = clear[:, columns]
        n_clear = m.sum(axis=0)
        i1 = int(np.argmax(n_clear))
        if n_clear[i1] == 0:
            continue  # no stand is clear in any scene of this window
        use1[:, w] = use12[:, w] = m[:, i1]
        gain = (m & ~m[:, [i1]]).sum(axis=0)
        i2 = int(np.argmax(gain))
        picks = [(1, i1, n_clear[i1])] + ([(2, i2, gain[i2])] if gain[i2] > 0 else [])
        if len(picks) == 2:
            use12[:, w] |= m[:, i2]
        for rank, i, n_gain in picks:
            scene = tile_scenes.iloc[columns[i]]
            chosen.append({"tile": tile, "window": w, "rank": rank, "scene_id": scene["scene_id"],
                           "date": scene["date"], "n_clear": int(n_clear[i]), "n_gain": int(n_gain),
                           "band_bytes": scene["band_bytes"]})
    return chosen, use1, use12


def gb(sizes):
    """Total GB, or NaN unless every size is known."""
    return float(sizes.sum()) / 1e9 if sizes.notna().all() else np.nan


def stage_choose(ref, raw, only_tile, workers, force):
    print("== choose")
    scenes = pd.read_parquet(ref / "scenes.parquet")
    scenes["band_bytes"] = scenes[[f"bytes_{b}" for b in BANDS]].sum(axis=1, min_count=len(BANDS))
    grids = tile_grids(scenes)
    todo = [t for t in cell_tiles(ref, only_tile)
            if force or not (ref / f"stand_scene_quality_{t}.parquet").exists()]
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(tile_quality, t, grids.loc[t], scenes[scenes["tile"] == t], ref, raw) for t in todo]
        for future in as_completed(futures):
            tile, n_stands, n_scenes, seconds = future.result()
            print(f"  {tile}: {n_stands:,} stands x {n_scenes} scenes, {seconds:.0f} s", flush=True)

    stand_tiles_path = ref / "stand_tiles.parquet"
    if not stand_tiles_path.exists():
        print("  stand_tiles.parquet missing; chosen.parquet and the report need the full cells stage")
        return
    stand_tiles = pd.read_parquet(stand_tiles_path)
    tiles = sorted(stand_tiles["tile"].unique())
    if not all((ref / f"stand_scene_quality_{t}.parquet").exists() for t in tiles):
        print("  not all tiles have quality files yet; chosen.parquet and the report are written once they do")
        return

    chosen, n1, n12, per_tile = [], np.zeros(N_WINDOWS, int), np.zeros(N_WINDOWS, int), []
    for tile in tiles:
        quality = pd.read_parquet(ref / f"stand_scene_quality_{tile}.parquet")
        tile_scenes = scenes[scenes["tile"] == tile]
        rows, use1, use12 = choose_tile(tile, quality, tile_scenes)
        assert len(use1) == (stand_tiles["tile"] == tile).sum(), f"{tile}: quality and stand_tiles disagree"
        chosen += rows
        n1 += use1.sum(axis=0)
        n12 += use12.sum(axis=0)
        per_tile.append({"tile": tile, "stands": len(use1), "candidate_scenes": len(tile_scenes),
                         "chosen_rank1": sum(r["rank"] == 1 for r in rows),
                         "chosen_rank2": sum(r["rank"] == 2 for r in rows),
                         f"stands_{MIN_WINDOWS}plus_windows_scene1": int((use1.sum(axis=1) >= MIN_WINDOWS).sum()),
                         f"stands_{MIN_WINDOWS}plus_windows_scene12": int((use12.sum(axis=1) >= MIN_WINDOWS).sum())})
    chosen = pd.DataFrame(chosen)
    chosen["band_bytes"] = chosen["band_bytes"].astype("Int64")
    assert chosen.groupby(["tile", "window"]).size().max() <= 2, "more than 2 scenes in a tile and window"
    assert not chosen.duplicated("scene_id").any(), "a scene chosen twice"
    write_parquet(chosen, ref / "chosen.parquet")

    n_stands = len(stand_tiles)
    by_window = pd.DataFrame({
        "window": range(N_WINDOWS),
        "start": [window_dates(w)[0] for w in range(N_WINDOWS)],
        "end": [window_dates(w)[1] for w in range(N_WINDOWS)],
        "share_clear_scene1": n1 / n_stands,
        "share_clear_scene12": n12 / n_stands,
        "rank1_scenes": chosen[chosen["rank"] == 1].groupby("window").size().reindex(range(N_WINDOWS), fill_value=0),
        "rank2_scenes": chosen[chosen["rank"] == 2].groupby("window").size().reindex(range(N_WINDOWS), fill_value=0),
    })
    summary = pd.DataFrame(per_tile)
    total = summary.drop(columns="tile").sum().to_frame().T.assign(tile="ALL")
    summary = pd.concat([summary, total[summary.columns]], ignore_index=True)
    for rank in (1, 2):
        groups = dict(list(chosen[chosen["rank"] == rank].groupby("tile")["band_bytes"])) | {
            "ALL": chosen.loc[chosen["rank"] == rank, "band_bytes"]}
        summary[f"gb_rank{rank}"] = [gb(groups.get(t, pd.Series(dtype="Int64"))) for t in summary["tile"]]
    write_csv(by_window, ref / "availability_by_window.csv")
    write_csv(summary, ref / "availability_summary.csv")

    pd.set_option("display.width", 200)
    print(f"\n{n_stands:,} stands. Share clear (clear_fraction >= {CLEAR_FRACTION}) per window:")
    print(by_window.round(3).to_string(index=False))
    print("\nPer tile:")
    print(summary.round(1).to_string(index=False))
    for rank in (1, 2):
        sizes = chosen.loc[chosen["rank"] == rank, "band_bytes"]
        size_text = f"{gb(sizes):,.1f} GB" if sizes.notna().all() else f"size known for {sizes.count()} of {len(sizes)}"
        print(f"rank {rank}: {len(sizes):,} scenes to download, 10 band files: {size_text}")
    s1, s12 = total.iloc[0][f"stands_{MIN_WINDOWS}plus_windows_scene1"], total.iloc[0][f"stands_{MIN_WINDOWS}plus_windows_scene12"]
    print(f"stands with >= {MIN_WINDOWS} usable windows: scene 1 only {s1:,}, scenes 1 and 2 {s12:,}")


# ---------------------------------------------------------------- main


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", required=True, choices=["scenes", "cells", "scl", "choose", "all"])
    parser.add_argument("--tile", help="restrict cells, scl and choose to one MGRS tile, e.g. 35VLF")
    parser.add_argument("--ref", default="/gpfs/helios/projects/sat2puu/data/reference")
    parser.add_argument("--raw", default="/gpfs/helios/projects/sat2puu/data/raw")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--force", action="store_true", help="rebuild outputs that already exist")
    args = parser.parse_args()
    ref, raw = Path(args.ref), Path(args.raw)
    raw.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    stages = ["scenes", "cells", "scl", "choose"] if args.stage == "all" else [args.stage]
    for stage in stages:
        if stage == "scenes":
            stage_scenes(ref, args.workers, args.force)
        elif stage == "cells":
            stage_cells(ref, args.tile, args.workers, args.force)
        elif stage == "scl":
            stage_scl(ref, raw, args.tile, args.workers, args.force)
        else:
            stage_choose(ref, raw, args.tile, args.workers, args.force)
    print(f"\ndone in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
