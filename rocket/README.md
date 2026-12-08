# Preparing the national dataset on Rocket

Written in November 2026 as the guide for preparing the dataset. The release that came out of it and the training on it are in [Training on Rocket](../docs/rocket_training.md).

The first deliverable is a versioned dataset that independent model runs can read from shared storage. The CPU-only [package tool](dataset.py) seals a private roster and its artifacts, then rechecks the package at its destination. It can be run on a workstation with the same Python standard library. The raw cell values of all chosen scenes are already on Rocket. Packing them into per-stand tensors, CUDA training and restart are the next steps.

## Start with the project data

The team's Rocket project is `/gpfs/helios/projects/sat2puu`. On 24 November 2026 it holds:

| Path | Content | Written by |
|---|---|---|
| `data/reference/` | County stand tables with seven shares (`stands_<county>.gpkg`), cell tables (`cells_<tile>.parquet`), cell counts, candidate and chosen scenes, per-stand scene quality and the availability summaries | `scripts/00_labels.py`, `scripts/01_scenes.py` |
| `data/raw/scl/` | SCL rasters of all 1,697 candidate scenes | `scripts/01_scenes.py` |
| `data/raw/cells/<tile>/<scene>.npz` | Raw cell values of all 599 chosen scenes, 23.8 GB | `scripts/02_download.py` |
| `data/raw/tiles/` | Source band files of the 323 rank 1 scenes, 328 GB. Rank 2 files were deleted after extraction. | `scripts/02_download.py` |
| `data/processed/`, `data/splits/` | Empty. No roster, roles or packed release exist yet. | |

Reuse the existing snapshot and polygon-to-cell work. Record the actual source filenames, versions, hashes, CRS and filter settings in the private release provenance. An available SCL window still needs an accepted finite spectral observation before it qualifies as optical support.

### Raw cell files

One file per chosen scene, written in the row order of `cells_<tile>.parquet`:

- `b10`: `uint16 [n_cells, 4, 4]`. Bands blue, green, red, nir (B02, B03, B04, B08), then the four 10 m sub-pixels of the cell in the order NW, NE, SW, SE.
- `b20`: `uint16 [n_cells, 6]`. rededge1, rededge2, rededge3, nir08, swir16, swir22 (B05, B06, B07, B8A, B11, B12).
- `scl`: `uint8 [n_cells]`.
- `scene_id`, `tile`, `datetime`, `window`, `rank`, `n_cells`, and the scale, offset and nodata value of every band.

Values are raw digital numbers. Reflectance is `DN * 0.0001 - 0.1` and nodata is 0 in all 599 files.

The files hold no cell or stand IDs. Row `i` belongs to row `i` of `cells_<tile>.parquet` (`stand_id, cell_idx, row, col, x, y, full_inside`). **Do not regenerate the cell tables in place**, and record their SHA-256 in the release provenance. A stand's cells are contiguous and capped at 128. The tables are not sorted by `stand_id`.

The 18 model channels (`FEATURE_NAMES` in `sat2puu/model.py`) follow from one file:

1. Convert DN to reflectance. Keep negative values.
2. A cell and date is valid when SCL is 4 or 5 and none of its 22 values is nodata.
3. Ten band values in the order B02, B03, B04, B08, B05, B06, B07, B8A, B11, B12. A 10 m band is the mean of its four sub-pixels.
4. Four standard deviations of the 10 m bands over the four sub-pixels (divide by 4, not 3).
5. Four finite fractions of the 10 m bands. Under rule 2 they equal 1 for every valid cell and date.
6. The date is the day of year of `datetime`.

### Checks on 24 November

- All 599 files have the same keys, band order, scale, offset and nodata. Scene and tile match the path, a tile's files agree on `n_cells`, every date lies in its window and no window repeats a rank. `python3 rocket/check_cells.py /gpfs/helios/projects/sat2puu/data/raw/cells` repeats this on Rocket.
- 24 cells of one scene (`S2A_T35VLG_20250408T095121_L2A`) were read again from the source band files with `gdallocationinfo`. All ten bands and all sub-pixels matched exactly, which also confirms the positional link to the cell table for that scene.
- In a sample of two scenes per tile, 67% of the cell readings have SCL 4 or 5 and 0.003% of those have a nodata value, so rule 2 costs almost nothing.
- Not checked: the values of other scenes, any rank 2 scene against its source (those files are gone), and the national number of valid observations per stand from the real band values. The coverage numbers in the [training decisions](../docs/national_training.md#dates-per-stand) come from the SCL planning tables. On tile 34VEL the real band values gave the same median.

### Running on Rocket

The jobs so far ran under Slurm account `lt` on partition `main`. A GPU request needs a subtype, for example `--gres=gpu:tesla:1`; `sinfo -o "%P %G"` lists them. The system `python3` has numpy but no pyarrow or rasterio, so anything that reads Parquet or rasters needs the project environment (`uv run --no-sync`, as in `scripts/`).

The [national training decisions](../docs/national_training.md) record the measured roster counts, label cross-checks and pending young-stand training choice. To reconstruct a label from a complete group of raw WFS elements, use `first_layer_percentages(stand_id, features, known_species=codebook)` from [registry_targets.py](../sat2puu/registry_targets.py). The result is a dictionary in percent. In the roster store `[percent[s] / 100 for s in species_order]`. An absent layer or a quarantined group has null shares.

From the repository checkout on Rocket, inspect the existing shared reference inventory first:

```bash
python3 rocket/check_reference.py /gpfs/helios/projects/sat2puu/data/reference
```

1. Build the roster for the 2025 imagery cohort from inventory dates **2022-01-01 to 2025-12-31 inclusive** and **projected polygon area ≥0.25 ha**. Retain registry area, inventory and registration dates, county, growth stage and imagery year. Count missing geometry, conflicting parents and other exclusions in a separate ledger, including rows that cannot enter the roster. Keep join keys, raw sources and the ledger on project storage.
2. Construct physical groups before splitting. Link every history of a stand, equal physical polygons under different IDs, and documented aliases or version/lineage relationships. Use a canonical projected geometry representation, check geometric equality, and resolve disputed remappings. Use connected components of these links as group IDs. Preserve grouping version, link evidence and geometry keys. A hash of the stand ID alone misses physical duplicates. Assign whole groups randomly to roles, keeping previously used groups out of fresh outer calibration/test. Freeze split membership before model selection. During source preparation `unassigned` is a valid role.
3. Derive labels from **all** valid first-layer records. Keep source row IDs, raw species codes, layers, coefficients, raw sum and snapshot. Distinct elements can repeat a species. Aggregate their coefficients to MA, KS, KU, LV, LM, HB and OTHER in this order. Use raw totals of 100 for complete percentage records. Quarantine contradictions or incomplete sums. For genuinely single-species cases, retain the explicit, authoritative evidence of a 100% composition before encoding one-hot. A leading-species code alone gives no percentage. An unavailable label has null shares. OTHER covers other trees. The auxiliary named-pure label uses ≥80% in one of the six named groups.
4. Retain growth stage independently of label availability. Young stands (N) are left out of primary training (decided 24 November 2026) and reported separately. Preserve S/A and missing or unsupported cases for coverage accounting. Maintain the documented stage/domain decision separately from the coefficient rules. Track disturbance, inventory-to-image lag and coverage by county, stage and size.
5. Produce the registry package first. Then pack `data/raw/cells/` into a separate optical version with actual scene dates. The cell tables already hold at most 128 physical 20 m cell centers inside or on each polygon: all eligible cells up to the cap and a spatially spread selection above it. Preserve cell and acquisition identifiers, the 18-channel recipe, QA/masks and reasons for absent support. Record and version the date-selection/calendar policy. Store observations in bounded shards for streaming. Keep the old cap49 results reproducible under their existing contract.

## Package format v1

Prepare a new private directory per version. The layout is `contract.json`, `roster.jsonl`, optional files under `provenance/`, and (for an optical package) data files under `optical/`. A sealed release adds `manifest.json`. Supply one roster row per stand-year view, including candidates with unavailable labels or imagery. Provenance can reference immutable upstream data using paths and SHA-256 digests to avoid duplicating the shared source. Use opaque project-local identifiers.

Example registry contract and illustrative roster row, with synthetic identifiers:

```json
{"dataset_id":"example-registry-01","stage":"registry","registry_snapshot":"example-snapshot-01","target_recipe":"example-first-layer-v1","grouping_recipe":"example-physical-groups-v1","split_recipe":"unassigned","species_order":["MA","KS","KU","LV","LM","HB","OTHER"]}
```

```json
{"view_id":"example-2025","stand_id":"example","geometry_key":"geom-1","group_id":"group-1","role":"unassigned","inventory_date":"2024-05-06","area_ha":0.41,"growth_stage":"N","target_status":"usable","shares":[0.65,0.35,0,0,0,0,0],"optical_status":"pending"}
```

| Field | Representation |
|---|---|
| Contract recipe fields | Identifiers of the actual versioned source snapshot and target, grouping and split procedures. Optical packages also require `optical_recipe`. |
| Role | `unassigned`, `fit`, `validation`, `calibration` or `test`. Repeated history/geometry keys share one group, and each group has one role. |
| Target | `usable` has seven shares in [0,1] summing to one. `missing`, `quarantined` and `out_of_scope` have absent/null shares. Put evidence and detailed reasons in the row or its linked provenance. |
| Optical | Registry rows use `pending`. In an `optical` package a `supported` row supplies `optical_shard` (a relative path under `optical/`) and a zero-based `optical_row`. `unsupported` and `out_of_scope` rows have absent/null locations. |
| Manifest | Schema, dataset ID, stage, view count, role/target/optical counts and every artifact's relative path, byte size and SHA-256. |

## Seal and verify

Close the producer and finish all writes before sealing. Use a new version directory for any change. Keep a separate record of the printed manifest SHA-256. The commands below run locally on prepared files or at the shared destination. Replace paths and the digest with those for the release.

```bash
python3 rocket/dataset.py seal /path/to/prepared-version
python3 rocket/dataset.py verify /path/to/prepared-version --expected-sha256 "$MANIFEST_SHA256"
```

Stage the sealed directory once under a **new**, access-controlled GPFS project directory, for example `/gpfs/helios/projects/sat2puu/data/processed/<dataset-id>/`. Transfer all files including the manifest. Run the second command on Rocket with the GPFS path and the independently saved digest before pointing any compute job at it. For large releases run verification on allocated CPU resources and use sufficient private temporary disk for the SQLite uniqueness/group index (`TMPDIR`). Distribute the version/path and digest to the team. Keep private labels, group and split membership, polygons and shard bytes out of Git.

The verifier reads files in 1 MiB blocks, checks the roster one line at a time, detects repeated views or optical indices, and requires every shard to be referenced at contiguous indices starting at zero. It checks the supplied geometry/history keys and reported support. Independently audit grouping against source polygons and inspect the shard contents (view ordering, row counts, channels, finite accepted values, masks, dates and cap) before using a release for training. A CPU package check alone establishes neither scientific label validity nor tensor readiness.

## Training on Rocket

`train.py` trains one mean48-style component from the packed tile shards on one GPU. The model is `sat2puu/model.py`, unchanged. Scripts:

| File | What it does |
|---|---|
| `train.py` | Selects stands, builds or reuses the training cache, fits the train-only scaler, trains, validates each epoch, keeps `best.pt` and `last.pt`, resumes exactly after an interruption |
| `check_tiles.py` | Read-only check of packed tiles: checksums, shapes, calendar dates, roster-to-shard links, NaN versus mask, padding, shares |
| `gpu_check.py` | torch/CUDA/GPU info, model on the GPU against CPU, synthetic worst-case speed and memory |
| `fake_tiles.py` | Small synthetic tiles in the same layout, for tests without real data |
| `compare_runs.py` | Compares the final weights and epoch metrics of two runs, e.g. after a restart test |
| `jobs/*.sbatch` | Slurm jobs for the three steps above (`-A lt`, `--gres=gpu:a100-40g:1`) |

### Environment

Code and venv live in your own folder under `users/<user>/`, because a venv only works for the user who created it. uv is not installed on Rocket. Put the cache on the project disk with `export UV_CACHE_DIR=/gpfs/helios/projects/sat2puu/.uv-cache`, and use `umask 002` so the team can read results. From the repository root:

```bash
python3 -m pip install --user uv==0.13.10   # once per person, into ~/.local/bin
uv python install 3.12                      # uv-managed Python works inside jobs without modules
UV_CONCURRENT_INSTALLS=2 uv sync --locked --exclude-newer P7D --python-preference only-managed
uv pip install --python .venv/bin/python pyarrow==26.0.1   # Parquet support; not in uv.lock
mkdir -p /gpfs/helios/projects/sat2puu/runs/slurm_logs
```

- Installing is allowed on the login node (UT HPC docs show `pip install` there). Computation is not. `UV_CONCURRENT_INSTALLS=2` keeps the sync within the login node's 2 cores.
- `--exclude-newer P7D` reproduces the lock's relative cutoff. Without it `--locked` reports that the lock needs updating.
- `uv sync` removes packages that are not in the lock, including pyarrow. Run the `uv pip install` line again after any sync.
- Jobs call `.venv/bin/python` directly.

### Selection and roles

Training reads the **national training roster** (`--roster training_roster.parquet`). Shard files come from its `x_path`/`mask_path`/`dates_path` columns plus `optical_row` and `optical_cell_count`. Relative paths resolve against `--data-root`, or else the package root above the roster's `provenance/` folder.

- **Rows used:** only rows with `eligible == True`, always together with the role. Role alone is never a filter (the split README says so).
  - A **normal run** fits on eligible `fit` rows and selects the epoch on eligible `validation` rows.
  - A **technical run** (`--technical-split`) uses only eligible `fit` rows, split 90/10 by `group_id` into technical fit and validation. The roster's real validation rows stay unused, and the run is marked `technical_only`; it is not a result.
- **Never loaded:** `calibration`, `test` and `unassigned` rows. Rows with `fit_validation_blocked` or a `target_status` of missing, quarantined or out_of_scope are dropped.
- **Refused:** a run stops if a `group_id` spans two roles, or if an eligible selected row has NaN shares.
- **Stages** default to L/K/V/Y (`--stage-column`, `--allowed-stages`), which is already implied by `eligible`. `--exclude-ids` drops listed stand IDs. `--tiles` restricts to some tiles.
- **Per-tile `pilot_roster.parquet` files** have no assigned roles. Without `--roster` they are accepted only with `--allow-pilot-roster` plus `--protected-column`, for synthetic test data. Filtering on Liis flags alone would not protect the national calibration and test sets.

### Data path

The shards hold one padded row per stand, so reading them stand by stand took about 8 minutes per run. `train.py` now does that once:

- **Training cache.** The first run on a set of stands writes their own cells as flat float16 arrays per tile (`x_<tile>.npy`, `mask_<tile>.npy`, `stands.npz`) under `--cache-root` (default: `cache/` next to the run folders, so `runs/cache/<key>/` on Rocket). The key covers the roster file, the stand list and the shard rows read. Build it on a CPU job with `--prepare-only` before starting several GPU jobs, otherwise each of them builds its own copy first.
- **Data on the GPU.** A run loads the cache onto the GPU (about 19 GB for the national fit and validation stands) and cuts every batch there, so the job needs little RAM and no CPU batching.
- **float16.** Stored reflectance is rounded by at most 0.024 % of its value (about one raw digital number at reflectance 0.4). Predictions for new stands must go through the same rounding, or accept that difference.
- **`--bucket-batches N`** (off by default) sorts stands by cell count within shuffled chunks of N batches. With random batches three quarters of every batch is padding; with N = 50 about a tenth is.

### Recipe

The defaults follow the historical mean48 recipe:
- AdamW: LR 1e-3 constant, weight decay 1e-3, grad clip 1.0, batch 128, float32.
- Per-stand loss: `composition + 0.25·class_balance·dominant + 0.1·purity`, with the class balance scaled to mean 1 over the fit stands.
- Model selection: the objective `half-L1 + 0.1·(1 − dominant fixed-7 macro-F1)` on validation, with an epoch cap of 40 and patience 10.
- Optional, off by default: `--lr-schedule cosine` (one cosine from `--lr` to zero over `--max-epochs`; pass `--patience` equal to `--max-epochs`) and `--ema-decay D` (a running average of the weights, validated every epoch as `validation_average`; training and `best.pt` are unaffected).

The scaler uses mean and std over the fit stands' `mask=True` observations. Constant channels (the four finite fractions) get scale 1, and scaled values are clipped to ±8. It is stored in every checkpoint and in `scaler.json`.

How the recipe was checked against the archive is listed in each run's `run_history.json` and in [Training on Rocket](../docs/rocket_training.md#recipe).

### Outputs (in `--run-dir`)

| File | Content |
|---|---|
| `config.json` | Run settings |
| `selection.json` | How many rows each rule removed, plus fit and validation counts |
| `stands_used.csv` | The stands that were used |
| `scaler.json` | The fitted scaler |
| `metrics.jsonl` | Training-loss windows and one validation record per epoch. After a resume, re-done steps appear twice; the last record wins. |
| `run_history.json` | One record per session: code version, data checksums, GPU, timings, peak memory |
| `last.pt`, `best.pt` | Model, optimizer, progress, RNG, scaler, priors and config |
| `best_average.pt` | Only with `--ema-decay`: the best epoch of the averaged weights, stored as `model` |

### Restart test

Kill a run mid-epoch with `scancel`, then submit the same command with `--resume`. Compare it with an uninterrupted run in a small job on the `testing` partition, not on the login node:

```bash
srun -A lt -p testing --time=00:10:00 --cpus-per-task=1 --mem=2G \
    .venv/bin/python rocket/compare_runs.py <uninterrupted run dir> <resumed run dir>
```

On CPU the two are bitwise identical.

### UT HPC rules that shape these jobs

From docs.hpc.ut.ee:
- **Login nodes:** no computation. Real work goes through `sbatch` or `srun`.
- **Resources:** request what you use (aim for 90–100%). GPUs are exclusive while allocated, so don't keep one idle.
- **Temporary data:** goes in the node's `/tmp` and is deleted before the job ends. `gpu_check.sbatch` does this.
- **Project data:** never copy project data into a home directory.
- **GPU types:** `a100-40g` (pegasus), `a100-80g` (pegasus2), `h200-141g` (firefly1–3) and `b200-180g` (shepard2–3). `tesla` (V100) is not supported by this torch build.
- **Watching GPU use of a running job:** `srun --jobid <id> --pty bash`, then `nvidia-smi`.
