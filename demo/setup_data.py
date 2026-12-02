"""Get the demo's model and data: one 221 MB file from this repository's GitHub Release.

    .venv/bin/python -m demo.setup_data             # says what is there and what is missing
    .venv/bin/python -m demo.setup_data --download  # fetches the bundle with gh and unpacks it

The bundle holds the four trained networks, the correction and expected-error files, the list of
2025 scenes the dataset was built from, the store of stand polygons and stored results, and the
final run's metrics. It unpacks into data/final_ensemble/ (git-ignored, about 490 MB).
`gh` must be installed and signed in to an account that can read the repository.
"""

import argparse
import hashlib
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/final_ensemble"
REPOSITORY = "KimLiliiTamm/sat2puu"
TAG = "demo-model-2026-12-02"
ASSET = "final_ensemble_demo.zip"
SHA256 = "88e4bf4657841dcccced2d0bfb6d76656fda4995e8699da009a033fcc4bfb85e"
FILES = ["members/member_00_seed42/model_final.pt", "members/member_01_seed137/model_final.pt",
         "members/member_02_seed271/model_final.pt", "members/member_03_seed314/model_final.pt",
         "calibration.json", "confidence.joblib", "scenes_2025.json", "store.sqlite", "final_metrics.json",
         "check_cells_35VLG.npz"]


def missing():
    return [name for name in FILES if not (DATA / name).exists()]


def download():
    with tempfile.TemporaryDirectory() as folder:
        print(f"downloading {ASSET} from release {TAG} ...", flush=True)
        subprocess.run(["gh", "release", "download", TAG, "--repo", REPOSITORY, "--pattern", ASSET, "--dir", folder], check=True)
        archive = Path(folder) / ASSET
        digest = hashlib.sha256()
        with open(archive, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != SHA256:
            raise SystemExit(f"{ASSET} has checksum {digest.hexdigest()}, expected {SHA256}; nothing was unpacked")
        with zipfile.ZipFile(archive) as bundle:
            names = bundle.namelist()
            if sorted(names) != sorted(FILES):  # unpack only the files this script knows
                raise SystemExit(f"{ASSET} holds other files than expected: {sorted(set(names) ^ set(FILES))}")
            DATA.mkdir(parents=True, exist_ok=True)
            bundle.extractall(DATA)
    print(f"unpacked {len(FILES)} files into {DATA}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--download", action="store_true", help="fetch the bundle from the GitHub Release and unpack it")
    args = parser.parse_args()
    if args.download:
        download()
    absent = missing()
    if absent:
        print(f"missing under {DATA}:")
        for name in absent:
            print(f"  {name}")
        print("run: .venv/bin/python -m demo.setup_data --download")
        return 1
    print(f"all {len(FILES)} files are in {DATA}; start the demo with: .venv/bin/python -m demo.server")
    return 0


if __name__ == "__main__":
    sys.exit(main())
