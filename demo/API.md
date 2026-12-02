# Map demo of the final model: code and API

A local web app (loopback only) for showing the final model: a map with the Metsaregister stand
boundaries, the scored stands of the final evaluation (test above all), and for any chosen stand or
drawn polygon a live prediction from Sentinel-2 values of 2025 read on demand, with a viewer for the
satellite data itself. How to run it and what it shows: `demo/README.md`.

Run from the repository root: `.venv/bin/python -m demo.server` (port 8848, or another port as the first
argument: `.venv/bin/python -m demo.server 8849`), then open `http://127.0.0.1:8848`. The page loads
Leaflet and Leaflet-Geoman from unpkg, OpenStreetMap tiles, the Land Board orthophoto and the EOX
Sentinel-2 cloudless mosaic, so it needs a network connection; everything else is local, nothing is hosted or billed. The project environment has torch, rasterio, shapely, pyproj, pandas,
numpy, requests, scikit-learn, joblib; it has **no** pyarrow, geopandas, flask or fastapi. One-off
build scripts that read Parquet run with `uv run --no-project --with pyarrow --with pandas python ...`.

## Files

| File | What |
|---|---|
| `demo/setup_data.py` | checks for the model and data, or downloads the bundle from the GitHub Release |
| `demo/pipeline.py` | polygon -> tile, cells, scenes, model inputs, prediction. `prepare(polygon, crs, training_scene_list, progress)` works on any Sentinel-2 tile in the world; the result carries the window's pictures (`view`, `polygon_tile`, per scene `view10`, `view20`, `view_scl`). `Ensemble().predict(x, mask, days, coverage)` runs the model. With the training scene list it reproduces the final run's stored predictions exactly. |
| `demo/check_against_final.py` | that check, for a few test stands |
| `demo/store.py` | read access to `store.sqlite` |
| `demo/register.py` | Metsaregister WFS client |
| `demo/server.py` | HTTP server, API, prediction jobs |
| `demo/static/index.html`, `app.js`, `style.css` | the page (served at `/`, `/app.js`, `/style.css`) |
| `demo/static/viewer.js`, `viewer.css` | the satellite data viewer, `window.openSatelliteViewer({jobId, title})` |
| `demo/build_tables.py`, `demo/build_store.py` | one-off: make `scenes_2025.json` and `store.sqlite` (469 MB, checked against `final_metrics.json`) for the bundle. They need pyarrow, which the project environment lacks; the commands are at the top of each script. |

Data, all under `data/final_ensemble/` (git-ignored): the bundle's files (see README.md) and `cache/`
(the Sentinel-2 values and pictures per polygon; the key is a hash of tile, cells, whether the training
list was used and, for a searched scene list, the `SCENE_RULE` string of `pipeline.py`; a broken file is
deleted and read again). The build scripts read `reference/` (the dataset's `scenes.parquet`,
`chosen.parquet`, `training_roster.parquet`, `stands/stands_<county>.gpkg`, the two ID lists of the
final evaluation, all copied from Rocket) and the final run's `<set>/predictions.npz` and baseline files
under `reports/final_run_2026-12-02/final/`.
Species order everywhere: MA, KS, KU, LV, LM, HB, OTHER (pine, birch, spruce, grey alder, black
alder, aspen, other). Shares are fractions 0-1 in the API; the page shows percent.

## Store (`demo/store.py`)

Read-only SQLite, every call opens its own connection (thread-safe). Shares are lists of 7 fractions
in species order. Tables: `roster` (481,050 stands: `stand_id, role, eligible, protected, stage,
county, area_ha, inventory_date, tile, held_out, used_earlier, benchmark, ineligibility_reason,
target_status`), `snapshot` (stand_id -> EPSG:3301 WKB of the dataset polygon, all roster stands),
`scored` (one row per stand and set, 155,558 rows), `scored_geometry` (WGS84 WKB, a point inside,
bounding box, 5 km square), `scored_index` (R-tree), `overview`, `meta`.

Functions:

- `role_of(role, eligible, protected, held_out)` and `roles(stand_ids) -> {id: role}`; IDs not in the
  roster are left out. Roles: `test` (the test set, including the 8,494 held-out earlier-used stands),
  `fit` (training), `validation`, `calibration`, `protected` (the Liis comparison squares),
  `not used`. The trainer and the evaluation use only eligible rows of a role, so a stand with a role
  but `eligible = 0` (256 stands) comes out as `protected` or `not used`.
- `roster_record(stand_id)` -> the roster row plus `final_role`, or None.
- `scored_in_bbox(west, south, east, north, sets, limit)` -> FeatureCollection, one feature per stand
  and set, properties `stand_id, set, error_pp, dominant_register, dominant_predicted, cells, stage,
  expected_error_pp`, plus `matched` and `truncated`. Rows are ordered by a fixed hash of the stand id, so a cut at `limit` is a stable, even sample (plain id order dropped mostly the newest inventories). `dominant_register` is null for the 2,518 rows whose largest
  register share is tied.
- `scored_record(stand_id)` -> `{stand_id, sets, species, role, register_shares, corrected,
  uncorrected, members [4][7], dominant_head, purity_head, error_pp, error_uncorrected_pp,
  expected_error_pp, dominant_register, dominant_predicted, baselines: {liis|own: {uncorrected,
  corrected, error_pp}}, cells, usable_dates, stage, area_ha, inventory_date, county, tile,
  used_earlier, block, target_status, lon, lat, bbox, square, geometry}` or None. A stand in two sets
  (benchmark and blocks) is given once. `usable_dates` is the dataset release's count of distinct
  calendar days with data (rank 1 and rank 2 scenes of the same day count once), which is why it is
  lower than the number of scenes of a live run.
- `confidence_groups(high_below, medium_below)` -> per level `{stands, percent, error_pp}` over the test stands.
- `scored_location(stand_id)` -> `{stand_id, lon, lat, bbox}` or None; `random_scored(set, min_cells)`
  -> stand_id or None; `snapshot_polygon(stand_id)` -> shapely in EPSG:3301 (made valid) or None;
  `summary()` -> per set counts and mean errors (equal to `final_metrics.json`);
  `overview(set)` -> FeatureCollection of the EPSG:3301 5 km squares (floor(x / 5000), floor(y / 5000)
  of each polygon's representative point) as WGS84 polygons, properties `square, stands, error_pp,
  error_uncorrected_pp, expected_error_pp` (mean) and `main_species` (the register's main species of most of the
  square's stands). `test_errors_by_species()` -> the test stands' sorted errors per number of register species
  (shares of at least 5 %; 5 stands for five or more).

## Register (`demo/register.py`)

WFS `https://gsavalik.envir.ee/geoserver/metsaregister/wfs`, layers `metsaregister:eraldis`,
`metsaregister:eraldis_element`, code lists `metsaregister:kl_puuliik` and `kl_rinne`. User-Agent
`forest-composition-demo`; no personal or project names in any request. Timeouts 15 s (bbox) and 20 s
(rest); a timeout or 5xx gets one retry; failures raise `RegisterError` with a short message. Measured:
a 2 x 1.5 km bbox query 0.1-0.5 s (284 stands, the box goes to the service as the EPSG:3301 envelope of
its corners), a point query 1.2-1.6 s, a stand record by id 1.5-4 s when the service is quick (the stand
row and its element rows are asked for at once, in two threads; the service was at times several times
slower).

- `stands_in_bbox(west, south, east, north, limit)` -> GeoJSON (WGS84) with `numberMatched` and
  `numberReturned`, properties `id, invent_kp, pindala, arengukl_kood, peapuuliik_kood, keskm_vanus`.
- `stand(stand_id)` and `stand_at(lon, lat)` -> None or `{properties, geometry_3301 (shapely),
  geometry (GeoJSON WGS84), area_ha (polygon area in EPSG:3301), elements, shares {MA..OTHER} or None,
  first_layer_sum, species_names,
  layer_names, stage {code, scope}, notes}`. Shares: first-layer rows (`rinne_kood == "1"`) with a
  species and `osakaal > 0`, summed per species, codes outside the six named species into OTHER,
  divided by the sum (as the dataset's labels were built). Repeated first-layer rows give a note.
- `stage_name(code)` -> clearing, regenerating, young, pole, middle-aged, maturing, mature or None.
- `in_scope(properties, area_ha, shares, first_layer_sum)` -> `(bool, reasons)`: polygon area in EPSG:3301
  at least 0.25 ha (as the dataset measured it; the register's `pindala` is rounded to 0.1 ha and is not
  used), stage L/K/V/Y, inventory date 2022-2025, usable shares whose first-layer sum is 100 (the dataset
  left such labels out). This is "within the trained conditions", not "would have been eligible" (the
  roster also used target status and the split rules). Invalid polygons are repaired with
  `make_valid(method="structure")`, as `scripts/01_scenes.py` does.

## HTTP API (`demo/server.py`, stdlib `http.server`, JSON, loopback only)

Errors are `{error: text}` with status 400, 404, 409, 410, 502 (register unreachable or refused) or 500.
One line per request on stdout, and one per finished job (`job <id> stand <id> | drawn done|error[: text]`).
The server exits at start with the command to run when the model or data is missing. Static files: `/`, `index.html`, `app.js`,
`style.css`, `viewer.js`, `viewer.css`. Imagery is always 2025.

Confidence comes from the expected error: below 10 pp `high`, below 20 `medium`, else `low`.

- `GET /api/meta` -> `{species: [{code, name_en, name_et}], about: {test_stands, share_error_pp,
  dominant_accuracy_percent}, confidence: {high_below_pp: 10, medium_below_pp: 20, test: [{level,
  stands, percent, error_pp}] (high, medium, low; counted from the store at start: 32 / 48 / 20 % of
  test stands, mean error 5.9 / 14.6 / 27.9 pp)}}`.
- `GET /api/scored?bbox=west,south,east,north&sets=test,validation&limit=3000` -> the store's
  FeatureCollection with `confidence` added to every feature (defaults: `sets=test`, limit 1-20000).
- `GET /api/scored/<stand_id>` -> the store's record plus `spread` (the four sub-networks through the final step, as in a job result), `ineligibility_reason`, `stage_name`
  (clearing, regenerating, young, pole, middle-aged, maturing, mature; null for an unknown code),
  `confidence`, `in_scope`, `scope_reasons` (plain texts), `badge`, `peers`; 404 when not scored.
- `GET /api/scored/random?set=test&min_cells=10` -> `{stand_id, lon, lat}`.
- `GET /api/overview?set=test` -> the store's 5 km squares.
- `GET /api/find?id=...` -> `{stand_id, lon, lat, bbox, source: "scored" | "register"}`; 404 when neither.
- `GET /api/register?bbox=west,south,east,north` -> the register's FeatureCollection (limit 5000) with
  `properties.role` (null outside the roster); above about 25 km2 400 `{error, too_large: true}`.
- `GET /api/register/stand?id=...` or `?lon=..&lat=..` (inside Estonia) -> the register record
  without `geometry_3301`, plus `role`, `ineligibility_reason`, `stage_name`, `in_scope`,
  `scope_reasons`, `badge`; 404 when no stand is there.

`peers` (also in a job result with a label): `{species, or_more, stands, better_than_percent, typical_error_pp}`: how the
stand's error compares with the test stands of as many register species (a stand of many species is harder than a pure one).

`badge`: `"test stand"`, `"training stand"` (role fit), `"validation stand"`, `"calibration stand"`,
`"not used"` (protected or not-used roster stands), null (not in the roster). A scored stand is in
scope when the run used it or, for the other scored stands, when its stage is pole to mature.

- `POST /api/predict` `{stand_id}` or `{geometry}` (other keys are ignored) -> `{job_id}`. A stand
  the dataset has uses the dataset's polygon, any other register stand its register polygon; both
  use the training scene list. `geometry` is a GeoJSON Polygon or MultiPolygon in WGS84, anywhere
  between 80 S and 84 N and 180 W and 180 E (a ring across the 180th meridian is refused), at most
  2000 vertices, 400 ha and 5 km across (measured in the UTM zone of its centroid); its scenes are chosen for the place. Bad requests get 400 at once; an unknown stand
  or a polygon without a tile, cell or clear scene fails in the job, with a plain sentence as `error`.
- `GET /api/jobs/<id>` -> `{status: "running" | "done" | "error", progress: {stage, done, total},
  error?, result?}`. Stages: waiting in the queue, polygon, scene list, scene classification, bands,
  model. Result:
  `{kind: "stand" | "drawn", tile, cells: {used, total, geojson (20 m squares, WGS84, properties
  index and coverage)}, dates: [{date, clear_cells, valid_cells}] (time order; two scenes of one day
  give two entries), shares [7], spread [4][7], expected_error_pp, confidence, label: {shares,
  inventoried} | null, error_pp | null, peers | null, matches_stored: true | false | null, outside_estonia,
  stats: {seconds, files_read, from_cache}}`.
  `shares` is the model's prediction; `spread` the four sub-networks, each through the same final
  step, for the ticks. `label`: a scored stand's stored register shares and inventory date, another
  register stand's live register shares (null without usable shares or for a drawn polygon).
  `error_pp` is half the summed absolute difference to the label. `matches_stored` (scored stands
  only): the live shares equal the stored ones within 0.01 pp. `outside_estonia`: the centroid is
  not in or next to (one square in every direction) a 5 km square that holds a stand of the dataset.
- `GET /api/jobs/<id>/pixels` -> the window read around the polygon, for the viewer: `{rows, cols
  (of the 20 m picture), step, dates (as in the result), band_names (Blue, Green, Red, Near infrared,
  Red edge 1-3, Narrow NIR, SWIR 1, SWIR 2), bands10: base64 little-endian uint16 [dates, 4, 2*rows,
  2*cols] (blue, green, red, nir), bands20: base64 uint16 [dates, 6, rows, cols], scl: base64 uint8
  [dates, rows, cols], scl_names: {code: name}, outline: [ring: [[x, y], ...]] (exterior and holes of
  every part), cells: [[x, y]] (top-left corners of the cells the model read), valid: base64 uint8
  [dates, cells] (1 where that cell went into the model on that date), scale: 0.0001, offset: -0.1}`. Reflectance = value * scale + offset; 0 is no data. Picture coordinates: x right,
  y down, in units of 20 m * step from the top-left corner. `step` is 1 except for windows above
  about 10,000 cells, which are thinned; a thinned 10 m picture is padded with 0 to 2*rows x 2*cols.
  The pictures of the last 20 finished jobs are kept: an older job answers 410, a running one 409,
  a failed or unknown one 404.

One job runs at a time (the reads use 48 threads); others wait in a queue; the last 200 finished
jobs are kept. Measured on 2 Dec: a cached stand 0.1 s; a new register stand 17-18 s; a drawn
polygon 32-33 s (the catalogue search and the scene classification of all scenes of the season).
The live prediction of a scored stand equals the stored one to float rounding (stand 11119229: error
0.673854 against the stored 0.673845 pp).
