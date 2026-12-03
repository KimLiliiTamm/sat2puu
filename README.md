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
- `scripts/`: the Rocket data pipeline. `00_labels.py` builds stand labels from the forest register, `01_scenes.py` chooses scenes and cells, `02_download.py` downloads the scenes and extracts cell values.
- `rocket/`: [dataset guide](rocket/README.md), package tool and data checks.
- `metsaregister_check/`: [checks of the forest register WFS](metsaregister_check/README.md).
- `figures/`: [charts of the final model](figures/README.md) for slides: 36 pictures (PNG and SVG) in `figures/out/`, a gallery in `figures/index.html`, one script per chart.
- `demo/`: [map demo of the final model](demo/README.md): a local web app with the register's stands, the test results, a live model run on any stand or drawn area, and a viewer for the satellite data. The same demo runs online at https://sat2puu.osvald.nigola.net ([how it is built](demo/web/README.md)).
- `docs/`: [final results](docs/results.md), [data](docs/data.md), [model](docs/model.md), [architecture choice](docs/architecture_choice.md), [SR2 comparison with Liis's recipe](docs/benchmark.md), [research findings](docs/research.md), [training on Rocket: setup, checks and results](docs/rocket_training.md), [experiment log](docs/experiments.md), [final evaluation: the protocol](docs/final_evaluation.md).

The **26.6 MB data ZIP is a Release asset**, outside Git history. It contains 1,400 known
seen development stands, 1,624 year views and small native examples. Models, partner
archives, full datasets, run dumps and local environments are excluded. No Git LFS.
The lock preserves the existing project environment, including PyTorch for model work.

The final model (four networks, 17 MB) and the map demo's data are a second Release asset
(`demo-model-2026-12-02`, 221 MB); `python -m demo.setup_data --download` fetches it.

## Working together

Use a branch for a change, edit the notebook directly, and rerun affected cells before
sharing it. Keep useful small outputs; clear huge tables and transient debug output.
Do not commit data, credentials or trained models. Full historical research and its
Git branch remain in the original local working tree, not this clean team history.

The [national training decisions](docs/national_training.md) and [Rocket dataset guide](rocket/README.md)
describe how to prepare and verify the national dataset on shared GPFS before training.
The final run was on 2 December 2026: 14.52 pp share error on 46,828 test stands,
against 19.93 pp for our best XGBoost ([final results](docs/results.md)).
