"""Download the chosen Sentinel-2 scenes of one tile and extract the band values of its 20 m cells.

Inputs come from 01_scenes.py: scenes.parquet (URLs, sizes, tile grid), chosen.parquet (rank 1 and
rank 2 scene per tile and 10-day window), cells_<tile>.parquet and the SCL files in
data/raw/scl/<tile>/. Scenes run rank 1 first, then rank 2, each in window order. Per scene:

    1. skip it if data/raw/cells/<tile>/<scene_id>.npz exists (the done marker)
    2. download the 10 band files to data/raw/tiles/<tile>/<scene_id>/<band>.tif
    3. check that every raster lies on the tile grid the cells stage used
    4. read the raw digital numbers of every cell, one band at a time
    5. write the .npz; for a rank 2 scene delete its band files afterwards
    6. append one line to logs/download_<tile>.csv

The .npz holds, in the row order of cells_<tile>.parquet:

    b10  uint16 [n_cells, 4, 4]  blue, green, red, nir x the sub-pixels
                                 (2r, 2c), (2r, 2c+1), (2r+1, 2c), (2r+1, 2c+1)
    b20  uint16 [n_cells, 6]     rededge1, rededge2, rededge3, nir08, swir16, swir22
    scl  uint8  [n_cells]

plus scene_id, tile, datetime, window, rank, b10_bands, b20_bands, n_cells and per band the
scale, offset and nodata value (NaN when the file does not say). Nothing is scaled or masked here.

Files are written to a .part name and renamed, so the job can be resubmitted after a time-out and
continues where it stopped. Run from the repository root:

    uv run --no-sync python scripts/02_download.py --tile 35VLG --limit 1
"""

import argparse
import csv
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Same values as scripts/01_scenes.py.
PROJECT = Path("/gpfs/helios/projects/sat2puu")
RES = 20  # metres, the SCL grid and the cells grid
GRID_COLS = ["epsg", "grid_x0", "grid_y0", "grid_height", "grid_width"]
B10 = ["blue", "green", "red", "nir"]
B20 = ["rededge1", "rededge2", "rededge3", "nir08", "swir16", "swir22"]
BANDS = B10 + B20
SUBPIXELS = [(0, 0), (0, 1), (1, 0), (1, 1)]  # (row, col) offsets inside a 20 m cell on the 10 m grid

N_CHECK = 1000  # cells whose x, y are compared with the raster transform
TOLERANCE = 0.01  # metres
LOG_COLUMNS = ["scene_id", "rank", "window", "bytes", "download_s", "extract_s", "status"]

http = requests.Session()
http.mount("https://", HTTPAdapter(pool_maxsize=64, max_retries=Retry(
    total=3, backoff_factor=5, status_forcelist=[502, 503, 504], allowed_methods=None)))


# ---------------------------------------------------------------- download


def download(url, path, expected):
    """HTTPS GET to path via a .part file, 3 attempts. expected is the size from scenes.parquet
    (None if unknown). Returns the bytes downloaded, 0 if the file was already complete."""
    if path.exists() and (expected is None or path.stat().st_size == expected):
        return 0
    tmp = path.with_name(path.name + ".part")
    for attempt in range(1, 4):
        try:
            with http.get(url, stream=True, timeout=120) as response:
                response.raise_for_status()
                length = int(response.headers.get("Content-Length", -1))
                with open(tmp, "wb") as f:
                    for chunk in response.iter_content(1 << 20):
                        f.write(chunk)
            size = tmp.stat().st_size
            if length >= 0 and size != length:
                raise OSError(f"got {size} of {length} bytes")
            if expected is not None and size != expected:
                raise OSError(f"got {size} bytes, scenes.parquet says {expected}")
            os.replace(tmp, path)
            return size
        except (requests.RequestException, OSError) as error:
            if attempt == 3:
                raise RuntimeError(f"{path.name}: {error}") from error
            time.sleep(5 * attempt)


def download_scene(scene, folder, workers):
    """All 10 band files of one scene, in parallel. Returns the bytes downloaded."""
    folder.mkdir(parents=True, exist_ok=True)
    jobs = []
    for band in BANDS:
        size = getattr(scene, f"bytes_{band}")
        expected = None if pd.isna(size) else int(size)
        jobs.append((getattr(scene, f"href_{band}"), folder / f"{band}.tif", expected))
    with ThreadPoolExecutor(workers) as pool:
        return sum(pool.map(lambda job: download(*job), jobs))


# ---------------------------------------------------------------- extract


def check_raster(src, grid, factor, dtype, name):
    """Raise unless src is the tile grid with pixels 1/factor the size (1 for 20 m, 2 for 10 m)."""
    res = RES / factor
    transform = (res, 0.0, grid["grid_x0"], 0.0, -res, grid["grid_y0"])
    shape = (grid["grid_height"] * factor, grid["grid_width"] * factor)
    if src.crs.to_epsg() != grid["epsg"]:
        raise ValueError(f"{name}: CRS {src.crs}, expected EPSG:{grid['epsg']}")
    if src.shape != shape:
        raise ValueError(f"{name}: shape {src.shape}, expected {shape}")
    if not np.allclose(tuple(src.transform)[:6], transform):
        raise ValueError(f"{name}: transform {tuple(src.transform)[:6]}, expected {transform}")
    if src.dtypes[0] != dtype:
        raise ValueError(f"{name}: data type {src.dtypes[0]}, expected {dtype}")


def check_cells(transform, cells):
    """Raise unless x, y of a sample of cells are the centres of pixel (row, col)."""
    pick = np.random.default_rng(0).choice(len(cells), min(N_CHECK, len(cells)), replace=False)
    sample = cells.iloc[pick]
    x = transform.c + (sample["col"].to_numpy() + 0.5) * transform.a
    y = transform.f + (sample["row"].to_numpy() + 0.5) * transform.e
    worst = max(np.abs(x - sample["x"].to_numpy()).max(), np.abs(y - sample["y"].to_numpy()).max())
    if worst > TOLERANCE:
        raise ValueError(f"cell x, y differ from the pixel centres by up to {worst:.3f} m")


def band_info(src):
    """Scale, offset and nodata as rasterio reports them. rasterio says scale 1 and offset 0 when
    the file sets none, so that pair is stored as NaN (unknown)."""
    scale, offset = src.scales[0], src.offsets[0]
    if (scale, offset) == (1.0, 0.0):
        scale = offset = np.nan
    nodata = np.nan if src.nodata is None else src.nodata
    return scale, offset, nodata


def extract(folder, scl_path, grid, cells):
    """Raw values of every cell, one band in memory at a time."""
    rows = cells["row"].to_numpy(np.int64)
    cols = cells["col"].to_numpy(np.int64)
    b10 = np.empty((len(cells), len(B10), len(SUBPIXELS)), np.uint16)
    b20 = np.empty((len(cells), len(B20)), np.uint16)
    info = {}

    for i, band in enumerate(B10):
        with rasterio.open(folder / f"{band}.tif") as src:
            check_raster(src, grid, 2, "uint16", band)
            info[band] = band_info(src)
            values = src.read(1)
        for k, (dr, dc) in enumerate(SUBPIXELS):
            b10[:, i, k] = values[2 * rows + dr, 2 * cols + dc]
        del values

    for i, band in enumerate(B20):
        with rasterio.open(folder / f"{band}.tif") as src:
            check_raster(src, grid, 1, "uint16", band)
            if i == 0:
                check_cells(src.transform, cells)
            info[band] = band_info(src)
            b20[:, i] = src.read(1)[rows, cols]

    with rasterio.open(scl_path) as src:
        check_raster(src, grid, 1, "uint8", "scl")
        info["scl"] = band_info(src)
        scl = src.read(1)[rows, cols]
    return b10, b20, scl, info


def write_npz(path, **arrays):
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def scene_arrays(scene, tile, b10, b20, scl, info):
    """Everything that goes into one .npz: the cell values and small metadata arrays."""
    arrays = {"b10": b10, "b20": b20, "scl": scl,
              "scene_id": np.array(scene.scene_id), "tile": np.array(tile),
              "datetime": np.array(scene.datetime.isoformat()),
              "window": np.array(scene.window, np.int16), "rank": np.array(scene.rank, np.int8),
              "b10_bands": np.array(B10), "b20_bands": np.array(B20), "n_cells": np.array(len(scl), np.int64)}
    for prefix, bands in [("b10", B10), ("b20", B20), ("scl", ["scl"])]:
        for j, field in enumerate(["scale", "offset", "nodata"]):
            arrays[f"{prefix}_{field}"] = np.array([info[b][j] for b in bands], np.float64)
    return arrays


# ---------------------------------------------------------------- main


def log_line(path, values):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(LOG_COLUMNS)
        writer.writerow(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tile", required=True, help="MGRS tile, e.g. 35VLG")
    parser.add_argument("--workers", type=int, default=8, help="download threads")
    parser.add_argument("--ranks", default="1,2", help="which scene ranks to process, e.g. 1 or 1,2")
    parser.add_argument("--limit", type=int, help="stop after this many processed (not skipped) scenes")
    parser.add_argument("--ref", default=str(PROJECT / "data/reference"))
    parser.add_argument("--raw", default=str(PROJECT / "data/raw"))
    parser.add_argument("--logs", default=str(PROJECT / "logs"))
    args = parser.parse_args()
    tile, ranks = args.tile, [int(r) for r in args.ranks.split(",")]
    ref, raw, logs = Path(args.ref), Path(args.raw), Path(args.logs)
    out = raw / "cells" / tile
    out.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    log_path = logs / f"download_{tile}.csv"

    chosen = pd.read_parquet(ref / "chosen.parquet", columns=["tile", "window", "rank", "scene_id"])
    chosen = chosen[(chosen["tile"] == tile) & chosen["rank"].isin(ranks)]
    if chosen.empty:
        raise SystemExit(f"no chosen scenes for tile {tile} and ranks {ranks}")
    scenes = pd.read_parquet(ref / "scenes.parquet")
    scenes = scenes[scenes["tile"] == tile]
    grids = scenes[GRID_COLS].drop_duplicates()
    assert len(grids) == 1, f"{tile}: scenes disagree on the grid"
    grid = grids.iloc[0]
    todo = (chosen[["scene_id", "rank", "window"]]
            .merge(scenes.drop(columns=["tile", "window"]), on="scene_id", how="left", validate="1:1")
            .sort_values(["rank", "window"]))
    assert todo["href_blue"].notna().all(), f"{tile}: chosen scenes missing from scenes.parquet"
    cells = pd.read_parquet(ref / f"cells_{tile}.parquet", columns=["row", "col", "x", "y"])
    print(f"== {tile}: {len(todo)} scenes (ranks {args.ranks}), {len(cells):,} cells", flush=True)

    t0 = time.perf_counter()
    done = skipped = failed = total_bytes = 0
    no_scale = False
    for scene in todo.itertuples():
        if args.limit and done + failed >= args.limit:
            break
        npz = out / f"{scene.scene_id}.npz"
        folder = raw / "tiles" / tile / scene.scene_id
        if npz.exists():
            skipped += 1
            if scene.rank == 2 and folder.exists():
                shutil.rmtree(folder)  # the job stopped between writing the .npz and cleaning up
            continue

        nbytes, download_s, extract_s = 0, 0.0, 0.0
        try:
            t = time.perf_counter()
            nbytes = download_scene(scene, folder, args.workers)
            download_s = time.perf_counter() - t

            t = time.perf_counter()
            b10, b20, scl, info = extract(folder, raw / "scl" / tile / f"{scene.scene_id}.tif", grid, cells)
            write_npz(npz, **scene_arrays(scene, tile, b10, b20, scl, info))
            extract_s = time.perf_counter() - t
            no_scale |= any(np.isnan(info[b][0]) for b in BANDS)

            if scene.rank == 2:
                shutil.rmtree(folder)
            status = "ok"
            done += 1
        except Exception as error:
            status = f"error: {error}".replace("\n", " ")
            failed += 1
        total_bytes += nbytes
        log_line(log_path, [scene.scene_id, scene.rank, scene.window, nbytes,
                            round(download_s, 1), round(extract_s, 1), status])
        print(f"  {done + failed}: {scene.scene_id} rank {scene.rank} window {scene.window}, "
              f"{nbytes / 1e9:.2f} GB, download {download_s:.0f} s, extract {extract_s:.0f} s, {status}", flush=True)

    print(f"\n{tile}: {done} done, {skipped} skipped (already done), {failed} failed, "
          f"{total_bytes / 1e9:.1f} GB downloaded, {(time.perf_counter() - t0) / 60:.1f} min")
    if no_scale:
        print("  note: some band files set no scale and offset; stored as NaN in the .npz")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
