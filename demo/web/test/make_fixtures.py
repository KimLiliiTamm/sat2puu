"""Reference cases for the JavaScript port: what demo/pipeline.py plans, reads and predicts for a few
polygons, written as JSON and raw arrays that the node tests compare with.

    .venv/bin/python -m demo.web.test.make_fixtures

Each case: fixtures/<name>.json (the polygon, the tile and its grid, the cells, the scenes kept with
their dates and counts, the model's outputs) and fixtures/<name>.x.bin (float32 [cells, dates, 14], the
inputs after the float16 rounding), <name>.mask.bin (uint8 [cells, dates]), <name>.raw.bin (uint16: for
every date the cells' b10 [cells, 4, 4] then b20 [cells, 6]) and <name>.scl.bin (uint8 [dates, cells])."""

import json
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import mapping

from demo import pipeline, store
from sat2puu import calibration

OUT = Path(__file__).resolve().parent / "fixtures"
CASES = [
    ("stand_2174770", {"stand_id": 2174770}),      # 6 cells, tile 35VLG
    ("stand_11119229", {"stand_id": 11119229}),    # 31 cells, a cloudy date
    ("stand_11977120", {"stand_id": 11977120}),    # 128 cells of more
    ("stand_11637708", {"stand_id": 11637708}),    # UTM zone 34 (tile 34VEK)
    ("drawn_finland", {"box": (24.518, 60.309, 24.522, 60.311)}),  # scenes searched and chosen, a dataset tile outside Estonia
    ("drawn_germany", {"box": (8.198, 48.549, 8.202, 48.551)}),    # a tile the dataset does not have (zone 32)
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ensemble = pipeline.Ensemble()
    for name, case in CASES:
        if "stand_id" in case:
            polygon, crs, own_list = store.snapshot_polygon(case["stand_id"]), 3301, True
        else:
            polygon, crs, own_list = shapely.box(*case["box"]), 4326, False
        prepared = pipeline.prepare(polygon, crs=crs, training_scene_list=own_list)
        cells, scenes = prepared["cells"], prepared["scenes"]
        result = ensemble.predict(prepared["x"], prepared["mask"], prepared["days"], cells["coverage"])
        spread = calibration.apply_correction(ensemble.correction, result["members"])
        grid = pipeline.TILES[prepared["tile"]]
        record = {
            "name": name, "crs": crs, "training_scene_list": own_list, "polygon": mapping(polygon),
            "tile": prepared["tile"], "epsg": prepared["epsg"], "grid": grid,
            "cells": {"row": cells["row"].tolist(), "col": cells["col"].tolist(), "x": cells["x"].tolist(), "y": cells["y"].tolist(),
                      "coverage": [float(v) for v in cells["coverage"]], "full_inside": [bool(v) for v in cells["full_inside"]],
                      "cells_total": int(cells["cells_total"])},
            "view": prepared["view"],
            "scenes": [{"scene_id": s["scene_id"], "datetime": s["datetime"], "window": s.get("window"), "rank": s.get("rank"),
                        "clear_cells": s["clear_cells"], "valid_cells": s["valid_cells"]} for s in scenes],
            "days": prepared["days"].tolist(),
            "shapes": {"x": [len(cells["row"]), len(scenes), 14], "mask": [len(cells["row"]), len(scenes)]},
            "outputs": {"members": result["members"].tolist(), "uncorrected": result["uncorrected"].tolist(),
                        "corrected": result["corrected"].tolist(), "spread": spread.tolist(),
                        "dominant_head": result["dominant_head"].tolist(), "purity_head": result["purity_head"],
                        "expected_error_pp": result["expected_error_pp"]},
        }
        if "stand_id" in case:
            stored = store.scored_record(case["stand_id"])
            record["stand_id"] = case["stand_id"]
            record["stored"] = {"corrected": stored["corrected"], "uncorrected": stored["uncorrected"], "error_pp": stored["error_pp"],
                                "expected_error_pp": stored["expected_error_pp"], "register_shares": stored["register_shares"]}
        (OUT / f"{name}.json").write_text(json.dumps(record), encoding="utf-8")
        prepared["x"][:, :, :14].astype("<f4").tofile(OUT / f"{name}.x.bin")
        prepared["mask"].astype(np.uint8).tofile(OUT / f"{name}.mask.bin")
        np.concatenate([np.concatenate([s["b10"].ravel(), s["b20"].ravel()]) for s in scenes]).astype("<u2").tofile(OUT / f"{name}.raw.bin")
        np.stack([s["scl"] for s in scenes]).astype(np.uint8).tofile(OUT / f"{name}.scl.bin")
        print(f"{name}: tile {prepared['tile']}, {len(cells['row'])} cells, {len(scenes)} dates, "
              f"shares {np.round(100 * result['corrected'], 1).tolist()}, expected error {result['expected_error_pp']:.2f}")


if __name__ == "__main__":
    main()
