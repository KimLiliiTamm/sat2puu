"""Check the demo's chain against the final run: for a few test stands, plan the cells, read the
Sentinel-2 values from the public files, run the model and compare with the predictions the
final evaluation stored (they are in the demo's store).

    .venv/bin/python -m demo.check_against_final --tile 35VLG --stands 3

Each stand that is not in the local cache yet downloads about 200 MB and takes 15-40 s.
"""

import argparse
import sqlite3
import time

import numpy as np

from demo import pipeline, store


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tile", default="35VLG")
    parser.add_argument("--stands", type=int, default=3)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    connection = sqlite3.connect(f"file:{store.STORE}?mode=ro", uri=True)
    ids = [row[0] for row in connection.execute(
        "select stand_id from scored where set_name = 'test' and tile = ? order by cells, stand_id", (args.tile,))]
    connection.close()
    if not ids:
        raise SystemExit(f"no test stands on tile {args.tile}")
    ids = [ids[k] for k in np.linspace(0, len(ids) - 1, args.stands).astype(int)]  # spread over cell counts

    # the cells the dataset planned for one small tile, to compare the demo's own planning with
    planned_file = pipeline.DATA / "check_cells_35VLG.npz"
    planned = np.load(planned_file) if args.tile == "35VLG" and planned_file.exists() else None
    ensemble = pipeline.Ensemble()

    worst = 0.0
    for stand_id in ids:
        stored = store.scored_record(stand_id)
        started = time.perf_counter()
        prepared = pipeline.prepare(store.snapshot_polygon(stand_id), use_cache=not args.no_cache)
        seconds = time.perf_counter() - started
        cells = prepared["cells"]
        result = ensemble.predict(prepared["x"], prepared["mask"], prepared["days"], cells["coverage"])

        notes = []
        if prepared["tile"] != args.tile:
            notes.append(f"tile {prepared['tile']}")
        if len(cells["row"]) != stored["cells"]:
            notes.append(f"cells {len(cells['row'])} vs {stored['cells']}")
        if planned is not None:
            own = planned["stand_id"] == stand_id
            same = (own.sum() == len(cells["row"]) and (planned["row"][own] == cells["row"]).all()
                    and (planned["col"][own] == cells["col"]).all())
            notes.append("cell plan identical" if same else "CELL PLAN DIFFERS")
            if same:
                notes.append(f"coverage differs by at most {np.abs(planned['coverage'][own] - cells['coverage']).max():.1e}")
        # the stored shares are those of the model before its final correction step, as the evaluation saved them
        difference = np.abs(result["uncorrected"] - np.array(stored["uncorrected"])).max()
        members = np.abs(result["members"] - np.array(stored["members"])).max()
        worst = max(worst, difference)
        print(f"{stand_id}: {len(cells['row'])} cells, {len(prepared['scenes'])} dates read in {seconds:.1f} s "
              f"({prepared['stats']['files_read']} files{', cached' if prepared['stats']['from_cache'] else ''}) | "
              f"shares differ by at most {100 * difference:.4f} pp, the four networks {100 * members:.4f} pp | " + "; ".join(notes))
    print(f"largest difference to the final run's stored prediction: {100 * worst:.4f} pp")


if __name__ == "__main__":
    main()
