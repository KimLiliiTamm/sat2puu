"""Turn the dataset's reference tables into the small files the demo reads.

Needed only to make the demo's data bundle again. Copy from Rocket into data/final_ensemble/reference/:
/gpfs/helios/projects/sat2puu/data/reference/scenes.parquet, chosen.parquet and cells_35VLG.parquet, and
users/osvaldni/cell_coverage_2026-12-01/cells_35VLG.parquet as coverage_35VLG.parquet. Then run
(pyarrow is not in the project environment):

    uv run --no-project --with pyarrow --with pandas python demo/build_tables.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data/final_ensemble")
REFERENCE = DATA / "reference"
BANDS = ["blue", "green", "red", "nir", "rededge1", "rededge2", "rededge3", "nir08", "swir16", "swir22"]

scenes = pd.read_parquet(REFERENCE / "scenes.parquet")
chosen = pd.read_parquet(REFERENCE / "chosen.parquet")

# tile grids: the 20 m grid every scene of a tile shares
tiles = {}
for tile, rows in scenes.groupby("tile"):
    grid = rows[["epsg", "grid_x0", "grid_y0", "grid_height", "grid_width"]].drop_duplicates()
    assert len(grid) == 1, tile
    g = grid.iloc[0]
    tiles[tile] = {"epsg": int(g["epsg"]), "x0": float(g["grid_x0"]), "y0": float(g["grid_y0"]),
                   "height": int(g["grid_height"]), "width": int(g["grid_width"])}

# the scenes the national dataset was built from: rank 1 and 2 per tile and ten-day window
picked = chosen.merge(scenes, on=["tile", "scene_id"], how="left", validate="1:1", suffixes=("", "_scene"))
assert picked["href_scl"].notna().all()
by_tile = {}
for tile, rows in picked.sort_values(["tile", "datetime", "scene_id"]).groupby("tile"):
    by_tile[tile] = [{"scene_id": r.scene_id, "datetime": r.datetime.isoformat(), "window": int(r.window), "rank": int(r.rank),
                      "hrefs": {band: getattr(r, f"href_{band}") for band in BANDS + ["scl"]}}
                     for r in rows.itertuples()]

(DATA / "scenes_2025.json").write_text(json.dumps({"tiles": tiles, "chosen": by_tile}), encoding="utf-8")
print(f"scenes_2025.json: {len(tiles)} tiles, {sum(len(v) for v in by_tile.values())} chosen scenes")

# one small tile's planned cells and coverage, to check the demo's own cell planning against
cells = pd.read_parquet(REFERENCE / "cells_35VLG.parquet")
coverage = pd.read_parquet(REFERENCE / "coverage_35VLG.parquet")
assert (cells["stand_id"].to_numpy() == coverage["stand_id"].to_numpy()).all()
np.savez_compressed(DATA / "check_cells_35VLG.npz", stand_id=cells["stand_id"].to_numpy(), cell_idx=cells["cell_idx"].to_numpy(),
                    row=cells["row"].to_numpy(), col=cells["col"].to_numpy(), full_inside=cells["full_inside"].to_numpy(),
                    coverage=coverage["coverage"].to_numpy())
print(f"check_cells_35VLG.npz: {len(cells):,} cells of {cells['stand_id'].nunique():,} stands")
