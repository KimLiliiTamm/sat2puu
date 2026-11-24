"""Check the metadata of the raw cell files written by scripts/02_download.py.

Reads only the small arrays of every <tile>/<scene>.npz, so it runs on the Rocket login node
with the system python3 (numpy only):

    python3 rocket/check_cells.py /gpfs/helios/projects/sat2puu/data/raw/cells
"""

import sys
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

SEASON_START = date(2025, 3, 15)  # window w starts 10 * w days later and lasts ten days, as in scripts/01_scenes.py
B10 = ("blue", "green", "red", "nir")
B20 = ("rededge1", "rededge2", "rededge3", "nir08", "swir16", "swir22")


def main(root):
    problems = []
    scenes = 0
    for folder in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        n_cells = set()
        ranks = Counter()
        for path in sorted(folder.glob("*.npz")):
            with np.load(path, allow_pickle=False) as z:
                window, rank = int(z["window"]), int(z["rank"])
                day = datetime.fromisoformat(str(z["datetime"])).date()
                first = SEASON_START + timedelta(days=10 * window)
                checks = {
                    "scene_id is the file name": str(z["scene_id"]) == path.stem,
                    "tile is the folder name": str(z["tile"]) == folder.name,
                    "band order": tuple(z["b10_bands"]) == B10 and tuple(z["b20_bands"]) == B20,
                    "scale 0.0001, offset -0.1, nodata 0": all(
                        np.all(z[f"{b}_scale"] == 0.0001) and np.all(z[f"{b}_offset"] == -0.1)
                        and np.all(z[f"{b}_nodata"] == 0) for b in ("b10", "b20")),
                    "date inside its window": first <= day <= first + timedelta(days=9),
                }
                n_cells.add(int(z["n_cells"]))
            ranks[window, rank] += 1
            problems += [f"{path.name}: failed '{name}'" for name, ok in checks.items() if not ok]

        if len(n_cells) > 1:
            problems.append(f"{folder.name}: scenes disagree on n_cells: {sorted(n_cells)}")
        problems += [f"{folder.name}: window {w} rank {r} appears {c} times" for (w, r), c in ranks.items() if c > 1]
        problems += [f"{folder.name}: window {w} has rank 2 without rank 1" for w, r in ranks if r == 2 and (w, 1) not in ranks]
        rank1 = sum(r == 1 for _, r in ranks)
        scenes += len(ranks)
        cells = ", ".join(str(n) for n in sorted(n_cells))
        print(f"{folder.name}: {rank1} rank 1 and {len(ranks) - rank1} rank 2 scenes, {cells} cells")

    print(f"{scenes} scenes, {len(problems)} problems")
    for problem in problems:
        print("  " + problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
