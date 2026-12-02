# The demo as a static site: what is built and how the parts fit

The local demo (`demo/server.py` + `demo/static/`) becomes a site without any server of ours, to be
hosted on Cloudflare Pages as `sat2puu.osvald.nigola.net` and kept up as a portfolio piece at no cost.
Everything the Python server did happens in the visitor's browser. The page files stay the same
(`demo/static/index.html`, `app.js`, `style.css`, `viewer.js`, `viewer.css`): the site adds a small
layer that answers the page's `/api/...` requests locally. The local Python demo keeps working as it is.

Checked on 2 December: the browser may call all three outside services directly (they send
`Access-Control-Allow-Origin: *`): the Metsaregister WFS, the Sentinel-2 catalogue (STAC search, also
POST) and the Sentinel-2 file bucket with range requests. The bucket answers under five host names,
each with its own six-connection limit in a browser (HTTP/1.1), so reads can be spread over them:
`e84-earth-search-sentinel-data.s3.us-west-2.amazonaws.com`, `e84-earth-search-sentinel-data.s3.amazonaws.com`,
`e84-earth-search-sentinel-data.s3.dualstack.us-west-2.amazonaws.com`, and path style
`s3.us-west-2.amazonaws.com/e84-earth-search-sentinel-data/` and `s3-us-west-2.amazonaws.com/e84-earth-search-sentinel-data/`.

## Layout

```
demo/web/
  SPEC.md             this file
  build_site.py       python: exports the data into dist/data/ (run: .venv/bin/python -m demo.web.build_site)
  assemble.py         python: copies the page, the scripts and vendor/ into dist/ (run: .venv/bin/python -m demo.web.assemble)
  pipeline.js         ES module: the port of demo/pipeline.py (tiles, cells, scenes, reading, features)
  model.js            ES module: the four networks, the correction, the expected error, confidence, peers
  static_api.js       ES module: answers the page's /api/... requests from the static data, the register and in-browser runs
  boot.js             classic script, loaded before app.js: patches window.fetch for /api/ paths and hands them to static_api.js
  vendor/             pinned copies of the libraries the site ships (leaflet, leaflet-geoman, geotiff, proj4) and their licence texts: no CDN at run time
  test/               node checks against test/fixtures (made by test/make_fixtures.py from the Python chain) and the store
  deploy.sh           assemble, check, wrangler pages deploy
  README.md           how to build, check and deploy
dist/                 (git-ignored, at the repository root) the site as deployed: index.html, *.js, *.css, vendor/, data/
```

All paths in the site are **relative** (no leading slash in `index.html`, the data URLs or the page's
static file references), so the site also works under a sub-path.

## What is public and what is not

The site is public. It carries the model, the stored results of the final evaluation and register-derived
polygons (public register data). It must NOT carry: the sets `benchmark` and `blocks` (they come from the
comparison with a partner's thesis data; only `test`, `validation`, `calibration` and `young` are
exported, and the page's switches for the other two disappear in the site), the role `protected` (exported
as `not used`), any local path, user name, e-mail address, cluster path or training configuration (the
exported model holds weights, the scaler and the priors only), the roster's ineligibility reasons.

What stays visible: the 5 km squares of the comparison are not in `meta.squares` and the overviews, so they
show as gaps in the map of stored results (about 76 of the 197 comparison squares lie wholly or partly outside
the occupied squares, and the other sets have gaps of their own). Only the stands' data is withheld; their places
are not secret, and a gap cannot be told from a square without forest. The site must not say what the gaps are:
`assemble.py` removes the page's lines about the two sets from `app.js` and the scan refuses their words.

## Data files (`dist/data/`), written by build_site.py

Read from `data/final_ensemble/` (store.sqlite, members, calibration.json, confidence.joblib,
final_metrics.json, scenes_2025.json). Every file under 25 MiB; the whole site under 20,000 files.

- `meta.json`: what `/api/meta` answers (species, about facts, confidence thresholds and groups), plus
  `sets` (the four public sets with stand counts) and `squares` (the list of `[x, y]` 5 km squares that hold scored stands).
- `overview_<set>.json`: the answer of `/api/overview?set=<set>` (5 km squares with stands, error_pp,
  expected_error_pp, main_species), for each public set, recomputed without the excluded sets.
- `squares/<x>_<y>.json`: the scored stands of one 5 km square (EPSG:3301 grid: x = floor(X / 5000),
  y = floor(Y / 5000) of the polygon's representative point, as in the store's `scored_geometry`):
  a list of stands sorted by id, each with everything `/api/scored` and `/api/scored/<id>` need: `id`,
  `sets`, `role`, `polygon` (the dataset's polygon in EPSG:3301 as MultiPolygon coordinates, rounded to the
  millimetre, which is how the register gives them: `[part][ring][[x, y]]`), `register` [7],
  `corrected` [7], `members` [4][7] (before the correction), `xgb_thesis` and `xgb_own` (the baselines:
  `{corrected [7], error_pp}`), `error_pp`, `expected_error_pp`, `dominant_register`, `dominant_predicted`,
  `cells`, `usable_dates`, `stage`, `area_ha`, `inventory_date`, `county`, `tile`. Shares to 6 decimals,
  `error_pp` to 6 (the "better than N %" of a stand near the correction's floor of 0.003 pp needs them).
  The page's WGS84 geometry, bbox and spread are computed in the browser (proj4). `index.bin` gives lon,
  lat and the square.
- `index.bin` + `index.json`: all scored stands sorted by id for `/api/find`, `/api/scored/<id>` and
  `/api/scored/random`: per stand id (uint32), square x and y (int16), cells (uint8), a bit mask of its sets
  (uint8), lon and lat of the point inside (float32), in column blocks. `index.json` gives the count and
  the field layout (`fields: [{name, type, offset}]`, `set_bits`).
- No file of the roster's roles (an earlier version had `roles.bin`). It gave every roster stand a role, and the
  stands of the comparison squares were the only ones in it that were all "not used": a square with no
  training, validation or test stand at all marked them. A register stand now has a role (badge) only when
  the site has its stored result, found by its bit in `index.bin`; the others show no badge.
- `peers.json`: per number of register species (1, 2, 3, 4, 5 = five or more) the test stands' count and
  1,001 quantiles of their share error, for "better than N % of stands like it" on a live run.
- `scenes_2025.json`: copied (tile grids and the dataset's scene list per tile).
- `model/model.json` + `model/member_<k>.bin`: per network the layer list (name, shape, offset into the
  float32 file) in the order of `OpticalCompositionModel` (`sat2puu/model.py`: observation 19-384-384-384,
  cell 385-384-384, stand 771-384-384, heads 7, 7, 1, `coverage_decay`), the scaler (mean, scale, clip),
  the priors; and once: the correction (thresholds in pp, power) and the species.
- `model/expected_error.json`: the expected-error estimator (scikit-learn HistGradientBoostingRegressor
  in `confidence.joblib`) as plain trees: baseline, and per tree its nodes (feature index, numeric
  threshold, left, right, missing-goes-left, leaf value). Its inputs are
  `sat2puu.calibration.confidence_features` (17 numbers, see that function).

## pipeline.js

`export async function prepare({polygon, crs, trainingSceneList, onProgress, signal, fetch})` with
`polygon` as rings per part in `crs` (3301 or 4326). It returns
`{tile, epsg, grid, cells: {row, col, x, y, coverage, cellsTotal}, scenes: [{datetime, clearCells,
validCells, ...}], x (Float32Array [cells, dates, 14], rounded through float16 exactly as numpy does),
mask (Uint8Array [cells, dates]), days (Float32Array), view: {row0, col0, rows, cols, step, xLeft, yTop},
pictures: {bands10 (Uint16Array [dates, 4, 2*rows', 2*cols']), bands20 (Uint16Array [dates, 6, rows',
cols']), scl (Uint8Array [dates, rows', cols'])}, polygonTile, stats: {filesRead, scenesLookedAt, seconds}}`
and follows `demo/pipeline.py` step for step: `pick_tile` (the dataset's tile grids first, then the
catalogue), `plan_cells` (cell centres covered by the polygon, the maximin order up to 128 cells, the
covered share of each cell), the scene list (the dataset's for a stand; searched and chosen by
`choose_scenes` for a drawn area), `read_scenes` (classification of all scenes first, then the ten bands
of the scenes kept; window with a 2-cell margin; the scaling check), `features` and `model_inputs`.
Errors are `Error`s with the same plain messages. Reading uses geotiff.js with range requests, spread
over the bucket's host names, with a bounded number of parallel reads, and reports progress as
`{stage, done, total}` with the stages `scene list`, `scene classification`, `bands`.

Must match the fixtures: tile, cells (row, col in order; coverage to 1e-6), the scenes kept and their
order, clear and valid counts, `x` exactly (bit for bit after the float16 rounding) and `mask` exactly
for the stand cases; for the drawn cases the chosen scenes too.

## model.js

`export async function loadModel(baseUrl)` fetches `model/*` once and returns an object with
`predict({x, mask, days, coverage, cells, dates})` -> `{shares (corrected, Float64Array 7), uncorrected,
members [4][7], spread [4][7] (each member through the same correction), dominantHead, purityHead,
expectedErrorPp, confidence}`, a plain-JavaScript forward pass of `OpticalCompositionModel.forward`
(arm `optical_mean`, compact inputs, `cell_inside="coverage"`, extra layers 1, 1, 1; exact GELU with erf;
the masked mean over dates, the coverage-weighted mean and spread over cells, the three summary inputs),
the scaler with its clip, `apply_correction`, `confidence_features` and the trees. It should run off the
main thread or yield, so that the page stays responsive (the largest stand is 128 cells x 48 dates).

Must match the fixtures' outputs from their `x`, `mask`, `days` and coverage: member shares and the
ensemble's within 1e-5, the corrected shares within 1e-5, the expected error within 0.01 pp.

## static_api.js and boot.js

`boot.js` replaces `window.fetch` for requests whose path starts with `api/` or `/api/` (everything else
goes to the real fetch) and answers with a `Response` holding the same JSON, status codes and error bodies
(`{error: text}`) as `demo/server.py` (the shapes are in `demo/API.md`): `meta`, `overview`, `scored`
(viewport: the squares that meet the box; the same stable sample at the limit), `scored/<id>`,
`scored/random`, `find`, `register` (the WFS directly, roles from `index.bin`, the same too-large rule),
`register/stand` (by id or by point; shares, layers, species names, scope, badge, as `demo/register.py`
builds them), `predict` (starts a run in the page), `jobs/<id>` (status and progress while it runs, the
result in the server's shape) and `jobs/<id>/pixels` (the pictures in the server's shape, including `valid`), and, only on the site, `POST jobs/<id>/stop`
(the visitor gives up on a run, also one that waits in the queue: its reads stop at once; the job ends as an error "stopped").
Runs go one at a time. A stand of the dataset runs on its dataset polygon with the dataset's scene list
and reports `matches_stored`; another register stand on its register polygon; a drawn area anywhere on
Earth with scenes chosen for the place (the server's limits: 2,000 vertices, 400 ha, 5 km across).
Results of finished runs are kept for the session, so a repeat is instant (IndexedDB is welcome if simple).

## Differences between the site and the local demo

- The page is the same files; `assemble.py` rewrites `index.html` (libraries from `vendor/`, then
  `vendor/proj4.js` and `boot.js` before `viewer.js`; `pipeline.js` loads `vendor/geotiff.js` when the first run needs it) and renames the page's baseline
  key `liis` (a person's name) to `thesis` in `app.js` and `style.css`. `static_api.js` answers
  `baselines.thesis`; the local server still answers `baselines.liis`.
- `app.js` takes the set switches from `meta.sets` (four sets on the site, six locally), has a credits line in About,
  and `assemble.py` removes its lines about the benchmark and blocks sets, the `protected` badge and their words.
  On the site only: a Stop link on a running run, a note on the Run model button about the download, a
  "Downloaded" row in Technical details.
- Register stands show a badge only when the site has their stored result (the local demo also knows the
  roster's training stands). Minor register species have English names on the site (`SPECIES_EN` in
  `static_api.js`); the server leaves them in Estonian.
- A drawn area where the catalogue has no Sentinel-2 tile at all (open sea, the poles) is told so ("no Sentinel-2
  tile covers this place"); the server still says the area lies across two tiles (`demo/pipeline.py` is unchanged).
- Every request to the catalogue and the bucket is given up after 30 s and tried again (`TIMEOUT_MS` in
  `pipeline.js`; the server uses 60 s with GDAL), so a stalled read cannot hold the queue.
- The page keeps the selected stand in the address (`#stand=<id>`) and opens it again on load.
- `assemble.py` also writes `_headers` (content security policy, HSTS, permissions policy, and
  `Cache-Control: private, no-cache` so that browsers check every file before using it), `404.html` (so that unknown paths are 404, not the page), `robots.txt` and
  `licenses.txt`, and adds a description, a canonical link and Open Graph tags to `index.html`.
- `scored/<id>` has `null` where the site has no data: `dominant_head`, `purity_head`, the baselines'
  `uncorrected`, `used_earlier`, `block`, `target_status`; `uncorrected` and `error_uncorrected_pp` are
  computed from the members (within 1e-5 of the stored values).
- A register stand that is not in the dataset runs on its register polygon (the server uses the dataset's
  snapshot); a drawn polygon that crosses itself is refused (the server repairs it with `make_valid`).
- "Better than N %" comes from the 1,001 quantiles of `peers.json` and can differ from the server's exact
  count by a point or two.
- Finished runs are kept in memory for the session (20 runs), not across reloads. The result's `stats`
  also carries `megabytes` (read from the satellite bucket).
- Progress stages: `scene list` (0/1 then 1/1), `scene classification`, `bands`.

## Checks

- `bash demo/web/deploy.sh`: assembles dist/, runs the privacy scan over all text files of dist/ (js, css,
  html, json: no local path, name, repository or e-mail address), `node --check` on the scripts, the three
  `node --test` files (pipeline and model against every fixture, static_api against the server's own
  code) and `run.mjs --stands 1`; it deploys only with `--deploy`.
- `node demo/web/test/run.mjs`: end to end for three test stands that are no fixture, one per tile (read
  from the bucket, predict, compare with the stored corrected shares; tolerance 0.01 pp, found 0.00006 pp).
- The site in a browser: the same walkthrough as the local demo (stored results, a live run with the
  check mark on a test stand, the viewer, a drawn area abroad), with no request to any server of ours
  except static files and none to a CDN.
