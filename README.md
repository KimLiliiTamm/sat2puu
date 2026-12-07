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
Alternatively, download the ZIP from Releases -> data-demo-2026-10-20 and use
`uv run python tools/setup_demo_data.py --archive /path/to/sat2puu-demo-data-2026-10-20.zip`.

| Notebook | Purpose |
|---|---|
| [05 – data to model](notebooks/05_data_to_first_model.ipynb) | Start here: real cached acquisition, preprocessing, geographic split, two small baselines and a progressive explanation of our NN. |
| [01 – data overview](notebooks/01_forest_data_exploration.ipynb) | Bands, native resolution, actual seasonal observations, quality masks and radar example. |
| [04 – geometry audit](notebooks/04_polygon_membership_audit.ipynb) | Why full-cell inclusion discards many boundary cells, especially in narrow stands. |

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
