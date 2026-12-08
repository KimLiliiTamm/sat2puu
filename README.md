# sat2puu

Team project for the University of Tartu Machine Learning course (MTAT.03.227, autumn 2026): predicting the tree-species composition of Estonian forest stands from Sentinel-2 images. For every stand the model gives the shares of pine, birch, spruce, grey alder, black alder, aspen and other species, and we compare them with the shares in the forest register.

Team: Kim Lilii Tamm, Mia Melanie Moor, Henri Einroos, Osvald Nigola.

The model can be tried on a map at https://sat2puu.osvald.nigola.net.

## Result

The final model is four neural networks averaged (1.05 M parameters each), trained on 259,847 register stands and their 2025 images. On 46,828 test stands:

| Model | Share error | Main species correct |
|---|---:|---:|
| Final model | 14.52 pp | 87.6 % |
| Our XGBoost | 19.93 pp | 81.3 % |
| XGBoost by Liis's recipe (Sentinel-2 part) | 22.75 pp | 79.5 % |
| Average composition for every stand | 56.92 pp | 33.9 % |

Share error is half the summed absolute difference between predicted and register shares, in percentage points, averaged over stands. Liis's recipe is the XGBoost setup of Liis Lille's master's thesis ([TreeSpecies](https://github.com/LiisL/TreeSpecies)), the reference work for this project. Here it has only its Sentinel-2 features and is trained on our data, so that row is not her thesis model. The rest is in [final results](docs/results.md).

## Who did what

- Mia: data preparation, checks, splits
- Henri: registry labels, final run
- Osvald: model architecture and tuning
- Kim: Rocket / HPC

## Run it

```bash
git clone https://github.com/KimLiliiTamm/sat2puu.git
cd sat2puu
uv sync --locked --group notebook
```

The map demo on your own machine ([more](demo/README.md)):

```bash
.venv/bin/python -m demo.setup_data --download
.venv/bin/python -m demo.server
```

Then open http://127.0.0.1:8848.

The notebooks need a small data sample:

```bash
uv run python tools/setup_demo_data.py --download
```

Both downloads fetch a ZIP from this repository's Releases with GitHub CLI: install `gh` and run `gh auth login` first.
Alternatively, download the sample ZIP from Releases -> data-demo-2026-10-20 and use
`uv run python tools/setup_demo_data.py --archive /path/to/sat2puu-demo-data-2026-10-20.zip`.

## Code and data

- `docs/`: [final results](docs/results.md), [the model](docs/model.md), [experiment log](docs/experiments.md), [final evaluation: the protocol](docs/final_evaluation.md), [training on Rocket: setup, checks and results](docs/rocket_training.md), [data](docs/data.md).
- `sat2puu/model.py`: the network. `sat2puu/calibration.py`: the correction fitted on the calibration stands.
- `rocket/`: what ran on Rocket, the university's HPC cluster: training (`train.py`), the final evaluation (`final_eval.py`), the XGBoost baselines (`xgb_baseline.py`), the Slurm jobs in `jobs/`, the [dataset guide](rocket/README.md) and data checks.
- `scripts/`: the Rocket data pipeline. `00_labels.py` builds stand labels from the forest register, `01_scenes.py` chooses scenes and cells, `02_download.py` downloads the scenes and extracts cell values.
- `metsaregister_check/`: [checks of the forest register WFS](metsaregister_check/README.md).
- `demo/`: [map demo of the final model](demo/README.md): a local web app with the register's stands, the test results, a live model run on any stand or drawn area, and a viewer for the satellite data. The same demo runs online at https://sat2puu.osvald.nigola.net ([how it is built](demo/web/README.md)).
- `figures/`: [charts of the final model](figures/README.md) for slides: 36 pictures (PNG and SVG) in `figures/out/`, a gallery in `figures/index.html`, one script per chart.
- `notebooks/`: editable walkthroughs; helpers separate plotting and cache plumbing.
- `tools/setup_demo_data.py`: download, verify and install the notebooks' data sample.

Data: Copernicus Sentinel-2 images of 2025, read through Earth Search, and the Estonian Forest Register (CC BY 4.0).
