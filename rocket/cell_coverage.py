#!/usr/bin/env python3
"""Share of each planned 20 m cell that lies inside its stand polygon.

Reads the stand polygons (stands_<county>.gpkg, EPSG:3301) and the cell tables
(cells_<tile>.parquet: stand_id, cell_idx, x, y of the cell center in the tile's UTM grid,
full_inside) from the reference folder and writes, per tile, a table with the same rows in the
same order plus `coverage` = area(cell square within the polygon) / 400 m2. A cell wholly inside
has coverage 1. train.py reads these tables with --cells-dir OUT --cell-coverage.

Needs shapely, pyproj, pandas and pyarrow; no geopandas (the GeoPackage is read through sqlite3).

    .venv/bin/python rocket/cell_coverage.py --reference /gpfs/helios/projects/sat2puu/data/reference --out OUT_FOLDER
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer

HALF = 10.0  # half the side of a 20 m cell


def read_polygons(reference):
    """stand_id -> WKB, from every stands_<county>.gpkg."""
    polygons, source = {}, {}
    for path in sorted(Path(reference).glob("stands_*.gpkg")):
        connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        table, column = connection.execute("select table_name, column_name from gpkg_geometry_columns").fetchone()
        for stand_id, blob in connection.execute(f'select stand_id, "{column}" from "{table}"'):
            # GeoPackage geometry: 8 header bytes, an optional envelope whose size is in the flags, then WKB
            envelope = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(blob[3] >> 1) & 7]
            if int(stand_id) in polygons:
                raise SystemExit(f"stand_id {stand_id} is in both {source[int(stand_id)]} and {path.name}")
            polygons[int(stand_id)] = bytes(blob[8 + envelope:])
            source[int(stand_id)] = path.name
        connection.close()
    return polygons


def tile_coverage(cells, polygons, epsg):
    stand_ids = cells["stand_id"].to_numpy()
    unique, index = np.unique(stand_ids, return_inverse=True)
    missing = [s for s in unique if int(s) not in polygons]
    if missing:
        raise SystemExit(f"{len(missing)} stands have no polygon, e.g. {missing[:3]}")
    to_tile = Transformer.from_crs(3301, epsg, always_xy=True)
    geoms = shapely.from_wkb([polygons[int(s)] for s in unique])
    geoms = shapely.transform(geoms, lambda xy: np.column_stack(to_tile.transform(xy[:, 0], xy[:, 1])))
    geoms = shapely.make_valid(geoms)
    x, y = cells["x"].to_numpy(), cells["y"].to_numpy()
    # the polygons must be the ones the cells were planned from: every cell center inside its polygon,
    # and the wholly-inside flag as planned
    shapely.prepare(geoms)
    outside = ~shapely.intersects_xy(geoms[index], x, y)
    whole = shapely.covers(geoms[index], shapely.box(x - HALF, y - HALF, x + HALF, y + HALF))
    differs = whole != cells["full_inside"].to_numpy(bool)
    if outside.any() or differs.any():
        raise SystemExit(f"polygons and cells disagree: {int(outside.sum())} cell centers outside their polygon, "
                         f"{int(differs.sum())} cells whose wholly-inside flag differs")
    coverage = np.ones(len(cells), dtype=np.float32)
    edge = np.flatnonzero(~cells["full_inside"].to_numpy(bool))
    for start in range(0, len(edge), 200_000):
        rows = edge[start:start + 200_000]
        squares = shapely.box(x[rows] - HALF, y[rows] - HALF, x[rows] + HALF, y[rows] + HALF)
        coverage[rows] = shapely.area(shapely.intersection(geoms[index[rows]], squares)) / (4 * HALF * HALF)
    if len(edge) and not (coverage[edge].min() > 0 and coverage[edge].max() <= 1 + 1e-6):
        raise SystemExit(f"edge-cell coverage outside (0, 1]: {coverage[edge].min()} to {coverage[edge].max()}")
    return np.clip(coverage, 0, 1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, help="folder with stands_<county>.gpkg, cells_<tile>.parquet and scenes.parquet")
    parser.add_argument("--out", required=True)
    parser.add_argument("--tiles", default="all", help="comma-separated tile names, or `all`")
    args = parser.parse_args(argv)
    reference, out = Path(args.reference), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    epsg = pd.read_parquet(reference / "scenes.parquet", columns=["tile", "epsg"]).drop_duplicates("tile").set_index("tile")["epsg"]
    tiles = sorted(p.stem.removeprefix("cells_") for p in reference.glob("cells_*.parquet"))
    if args.tiles != "all":
        tiles = [t.strip() for t in args.tiles.split(",") if t.strip()]
    polygons = read_polygons(reference)
    print(f"{len(polygons):,} polygons read in {time.perf_counter() - started:.0f} s", flush=True)
    for tile in tiles:
        tile_started = time.perf_counter()
        cells = pd.read_parquet(reference / f"cells_{tile}.parquet", columns=["stand_id", "cell_idx", "x", "y", "full_inside"])
        cells["coverage"] = tile_coverage(cells, polygons, int(epsg[tile]))
        edge = cells.loc[~cells["full_inside"], "coverage"]
        temporary = out / f"cells_{tile}.parquet.tmp"
        cells[["stand_id", "cell_idx", "full_inside", "coverage"]].to_parquet(temporary, index=False)
        temporary.replace(out / f"cells_{tile}.parquet")
        print(f"{tile}: {len(cells):,} cells, {len(edge):,} edge cells with coverage mean {edge.mean():.3f}, "
              f"quartiles {edge.quantile(0.25):.2f} / {edge.quantile(0.5):.2f} / {edge.quantile(0.75):.2f}, minimum {edge.min():.3f} "
              f"({time.perf_counter() - tile_started:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
