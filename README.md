# sat2puu

Sentinel-2 tree-species and forest-composition project for UT Machine Learning (MTAT.03.227).

## Start here

```bash
git clone git@github.com:KimLiliiTamm/sat2puu.git
cd sat2puu
uv sync --locked --group notebook
uv run python tools/setup_demo_data.py --download
```

The private demo download uses GitHub CLI: install `gh` and run `gh auth login` first.
Alternatively, download the ZIP from **Releases → data-demo-2026-10-20** and use
`uv run python tools/setup_demo_data.py --archive /path/to/sat2puu-demo-data-2026-10-20.zip`.
Existing different data are never overwritten.

Open a notebook in VS Code, select the project **.venv** kernel, then **Run All**.
No continuously running notebook server is required.

| Notebook | Purpose |
|---|---|
| [05 — data to model](notebooks/05_data_to_first_model.ipynb) | Start here: real cached acquisition, preprocessing, geographic split, two small baselines and a progressive explanation of our NN. |
| [01 — data overview](notebooks/01_forest_data_exploration.ipynb) | Bands, native resolution, actual seasonal observations, quality masks and radar example. |
| [04 — geometry audit](notebooks/04_polygon_membership_audit.ipynb) | Why full-cell inclusion discards many boundary cells, especially in narrow stands. |

Notebook 05 uses `DATA_MODE="reuse"`: local verified cache, fetching only missing entries.
`check` also inspects remote metadata; `refresh` reacquires the small raw example.
Its Ridge/RF fits are teaching baselines, not a replacement for the existing NN.

## Code and data

- `notebooks/`: editable walkthroughs; helpers separate plotting and cache plumbing.
- `sat2puu/model.py`: actual existing mean48/temporal architecture definitions; no trained weights.
- `tools/setup_demo_data.py`: download, verify and install the versioned demo data.
- `docs/`: [data](docs/data.md), [model](docs/model.md), [research findings](docs/research.md).

The **26.6 MB data ZIP is a Release asset**, outside Git history. It contains 1,400 known
seen development stands, 1,624 year views and small native examples. Models, partner
archives, full datasets, run dumps and local environments are excluded. No Git LFS.
The lock preserves the existing project environment, including PyTorch for model work.

## Working together

Use a branch for a change, edit the notebook directly, and rerun affected cells before
sharing it. Keep useful small outputs; clear huge tables and transient debug output.
Do not commit data, credentials or trained models. Full historical research and its
Git branch remain in the original local working tree, not this clean team history.

Next work is a bounded denser-year data pilot and a matched NN comparison. Rocket can
reuse prepared datasets from `/gpfs/helios/projects/sat2puu`; this repository does not
claim that the demo has been uploaded there or that a Slurm training launcher is ready.
