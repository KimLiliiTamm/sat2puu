"""Timed download of one whole Sentinel-2 scene (10 bands + SCL). Plan section 5.

Usage: uv run --no-sync python scripts/speedtest_scene.py [TILE] [WORKERS]
Picks the largest June 2025 scene of the tile from Earth Search, downloads the
11 files to data/raw/speedtest/, prints seconds and MB/s, then deletes them.
Standard library only.
"""
import json
import shutil
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

STAC = "https://earth-search.aws.element84.com/v1/search"
OUT = Path("/gpfs/helios/projects/sat2puu/data/raw/speedtest")
BANDS = ["blue", "green", "red", "rededge1", "rededge2", "rededge3",
         "nir", "nir08", "swir16", "swir22", "scl"]


def main():
    tile = sys.argv[1] if len(sys.argv) > 1 else "35VMF"
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8

    body = {
        "collections": ["sentinel-2-c1-l2a"],
        "datetime": "2025-06-01T00:00:00Z/2025-06-30T23:59:59Z",
        "query": {"grid:code": {"eq": f"MGRS-{tile}"}},
        "limit": 50,
    }
    req = urllib.request.Request(STAC, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    items = json.load(urllib.request.urlopen(req, timeout=120))["features"]
    if not items:
        sys.exit(f"no items for tile {tile}")

    def listed_size(it):
        return sum(it["assets"].get(b, {}).get("file:size", 0) for b in BANDS)

    item = max(items, key=listed_size)  # largest = a full tile, not a swath edge
    missing = [b for b in BANDS if b not in item["assets"]]
    if missing:
        sys.exit(f"missing assets {missing}; available: {sorted(item['assets'])}")

    dest = OUT / item["id"]
    dest.mkdir(parents=True, exist_ok=True)
    print(f"scene {item['id']}, {workers} workers, to {dest}", flush=True)

    def get(band):
        url = item["assets"][band]["href"]
        if not url.startswith("http"):
            raise ValueError(f"{band}: not an http url: {url}")
        t0 = time.time()
        path = dest / f"{band}.tif"
        with urllib.request.urlopen(url, timeout=300) as r, open(path, "wb") as f:
            shutil.copyfileobj(r, f, 4 * 1024 * 1024)
        return band, path.stat().st_size, time.time() - t0

    t0 = time.time()
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(get, BANDS))
    wall = time.time() - t0

    for band, size, sec in results:
        print(f"  {band:9s} {size / 1e6:7.1f} MB  {sec:6.1f} s")
    total = sum(size for _, size, _ in results)
    bands_only = sum(size for b, size, _ in results if b != "scl")
    print(f"total {total / 1e9:.2f} GB (10 bands {bands_only / 1e9:.2f} GB) "
          f"in {wall:.1f} s = {total / 1e6 / wall:.0f} MB/s")
    print(f"599 scenes one after another: {599 * wall / 3600:.1f} h; "
          f"split over 14 tile jobs: {599 * wall / 3600 / 14:.1f} h")

    shutil.rmtree(dest)
    print("files deleted")


if __name__ == "__main__":
    main()