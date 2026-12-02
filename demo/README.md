# Tree species from Sentinel-2: map demo

A local web app that shows what the final model does. It is a map of Estonia with the forest register's
stand boundaries and the stands from the final evaluation. For any stand, or any area you draw anywhere
in the world, it reads Sentinel-2 images of 2025, runs the model and shows the predicted tree-species
shares, with a confidence (high, medium or low), and lets you look at the satellite data itself.
Everything runs on this machine.

The same demo is also online at https://sat2puu.osvald.nigola.net, as a static site where the data
reading and the model run in the visitor's browser (no server; without the benchmark and
comparison-square sets). How it is built and updated: [web/README.md](web/README.md).

## Run it

Once, from the repository root: the environment, then the model and data (one 221 MB file from this
repository's GitHub Release; `gh` must be installed and signed in):

    uv sync --locked --group notebook
    .venv/bin/python -m demo.setup_data --download

Then:

    .venv/bin/python -m demo.server

and open http://127.0.0.1:8848 (another port: `.venv/bin/python -m demo.server 8849`). The model loads
in a few seconds and the server listens on localhost only. The page needs a network connection: map
library, base maps (OpenStreetMap, Land Board aerial photo, EOX Sentinel-2 mosaic), the register's stand
boundaries and, for a live run, the Sentinel-2 files.

## What you can do

- **Look at the map.** Squares of average error at low zoom, test stands from zoom 11, register stand
  boundaries from zoom 14. Base layers: Map, Aerial photo (the Land Board photo over Estonia, the satellite
  picture elsewhere) and Satellite (world). Stands can be coloured by error, main species or confidence;
  one switch shows every stand with a stored result instead of the test stands only.
- **Pick a stand.** Click one, type its id, or press Random test stand. The panel shows its facts, the
  register's species shares next to the model's, the error and the confidence. Hover over the dotted
  words for explanations. Below the chart, Register details (open) and Technical details (closed) fold
  to one line; after a run the satellite passes fold the same way and the Satellite data button stays
  visible. Two small switches beside the chart legend turn the model-spread ticks and the XGBoost bars
  on and off. Which blocks are open and the two switches are kept for the browser session only.
- **Run the model.** For a test stand the stored result is shown at once and Run model repeats it live (a
  check mark means the same numbers). For any other register stand, or an area drawn with the rectangle
  or polygon tool, the chart appears after the run. A new area downloads about 200 MB and takes 15 to 60
  s; one that was run before takes under a second.
- **Look at the satellite data.** After a run, Satellite data opens a viewer: every date as a small
  picture (true colour, false colour, NDVI, moisture, scene classification or a single band), one date
  large with the values under the cursor, and a season chart. By default it shows what the model reads:
  its cells in full colour, the surroundings faded, skipped cells (cloud, shadow) crossed, and each
  caption counting the cells used ("12 May · 31 of 31"). One switch turns this off for plain pictures.
  Arrow keys step through the dates, Esc closes it.
- **Change what is shown** in the View panel on the map's left edge (map layers, sets of stands, colouring,
  legend; it can be folded away). It holds map things only and the choices are remembered in the browser.
- **Hover texts** come from one small tooltip for the whole page, quick and also on keyboard focus.

## The data

`demo/setup_data.py` puts these under `data/final_ensemble/` (git-ignored, about 490 MB):

| File | What |
|---|---|
| `members/*/model_final.pt` (4 files), `calibration.json`, `confidence.joblib` | the trained model of the final run on Rocket (`runs/ensemble_2026-12_w384/`), with its correction and expected-error files |
| `final_metrics.json` | the final run's report |
| `scenes_2025.json` | the 2025 scenes the dataset was built from, per tile (made by `demo/build_tables.py`) |
| `store.sqlite` | every dataset stand's polygon and role, and the stored results of the 155,558 scored stands (made by `demo/build_store.py`) |

`data/final_ensemble/cache/` fills up by itself with the Sentinel-2 values of every area that was run.
The two build scripts are only needed to make the bundle again; they read the dataset's reference tables,
roster and stand polygons and the final run's prediction files, copied from Rocket (the paths are at the
top of each script).

## Check

    .venv/bin/python -m demo.check_against_final --tile 35VLG --stands 3

runs the chain on a few test stands and compares it with the stored predictions; the largest difference
should print as 0.0000 pp.

`demo/API.md` describes the code and the HTTP API. Change whatever you like: the page is three files in
`demo/static/` without a build step, the server is `demo/server.py` on the standard library.
