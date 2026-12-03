# Training on Rocket: setup, checks and results

1 December 2026 (Henri). This covers the CUDA loader, the training job and the checks before the first real run. The model is the unchanged mean48 in [`sat2puu/model.py`](../sat2puu/model.py). Data come from Mia's verified national release. Data preparation is described in [national training decisions](national_training.md) and the [Rocket guide](../rocket/README.md).

**Status:**
- **Loader and checkpoint acceptance passed** on the final release (`national_release_vB6GKJlB`, manifest SHA-256 `54e67a6f202e8360322f414cc1fccb2e3c4a9fb0b47bad0ed005c4c559f29fab`). Mia verified the release.
- Training on the A100 is bit-for-bit reproducible, and a mid-epoch cancel followed by `--resume` continues exactly.
- **The final run is done** (2 December, Henri; members job 4206123, evaluation job 4206124): [final results](results.md). How it was launched: [The final run](#the-final-run). The comparison runs behind the recipe, with choices and reasons, are in the [experiment log](experiments.md).
- Since commit `9c10db88` the trainer reads a training cache and keeps the data on the GPU; see [Data path since the first run](#data-path-since-the-first-run). The measurements further down describe the first version.
- **Calibration and test have been read once, by the final run.** No further choice may be made on them.

## What was built

| File | Purpose |
|---|---|
| [`rocket/train.py`](../rocket/train.py) | Selects stands from the training roster, fits the train-only scaler, trains, validates every epoch, keeps `best.pt` and `last.pt`, and resumes exactly |
| [`rocket/check_tiles.py`](../rocket/check_tiles.py) | Read-only check of packed tiles: checksums, shapes, calendar dates, roster-to-shard rows, NaN versus mask, padding, shares |
| [`rocket/gpu_check.py`](../rocket/gpu_check.py) | torch, CUDA and GPU info; model on GPU versus CPU; synthetic worst-case speed and memory |
| [`rocket/compare_runs.py`](../rocket/compare_runs.py) | Compares the final weights and epoch metrics of two runs |
| [`rocket/fake_tiles.py`](../rocket/fake_tiles.py) | Synthetic tiles and a national-style roster, for tests without real data |
| [`rocket/predict.py`](../rocket/predict.py) | Validation predictions and metrics of finished runs, alone and averaged as an ensemble |
| [`rocket/cell_coverage.py`](../rocket/cell_coverage.py) | Share of every 20 m cell inside its stand polygon (the per-cell input of the current models) |
| [`rocket/final_eval.py`](../rocket/final_eval.py) | The final evaluation: stand sets, validation gate, correction fitted on calibration, the one scoring of test and the other held-out sets, the report |
| [`rocket/stand_features.py`](../rocket/stand_features.py), [`rocket/xgb_baseline.py`](../rocket/xgb_baseline.py) | The gradient-boosting baselines: per-stand features from the same inputs, Liis's recipe and our own |
| [`rocket/jobs/`](../rocket/jobs/) | Slurm jobs: `gpu_check` (GPU), `check_tiles` (CPU), `train` (GPU), `ensemble` (GPU array), `predict` (GPU), `final_prepare` (CPU), `final_eval` (GPU); `final_run.sh` submits the whole final run, settings in `ensemble_settings.sh`, checks in `ensemble_check.sh` |

Setup, flags and outputs are in the [Rocket guide](../rocket/README.md#training-on-rocket).

## Data selection

Training reads `package/provenance/training_roster.parquet`. Each stand's cells are read from its `x_path`, `mask_path` and `dates_path` at `optical_row`, trimmed to `optical_cell_count`.

- **Always `eligible == True` together with the role.** Role alone is never a training filter.
- **Normal run:** fits on eligible `fit` stands (268,341 nationally) and selects the epoch on eligible `validation` stands (38,335).
- **Technical run (`--technical-split`):** uses only eligible `fit` stands, split 90/10 by `group_id`. The real validation set stays untouched. These runs are marked `technical_only` and are not results.
- **Never loaded:** `calibration`, `test` and `unassigned` rows. The run stops if a group spans two roles or if an eligible row has NaN shares.
- **Scaler:** per-channel mean and std over `mask=True` observations of the eligible fit stands. The four finite-fraction channels are constant, so they get scale 1. The scaler is stored in every checkpoint and in `scaler.json`.
- **Split seed:** do not change it after looking at held-out results.

## Recipe

These are the defaults, following Osvald's historical mean48 recipe:
- AdamW: LR 1e-3 constant, weight decay 1e-3, gradient clip 1.0, batch 128, float32.
- Loss: `composition + 0.25·class_balance·dominant + 0.1·purity`. Class balance is `sqrt(median/count)` of the tie-split fit-set dominant counts, clipped to 0.5–3 and then scaled so the per-stand weight averages 1 over the fit stands, as in the archived trainer. Without that scaling the effective dominant weight on the national fit set would be about 0.17 instead of 0.25.
- Inputs: after the scaler, values are clipped to ±8, as in the archive.
- Model selection: validation every epoch on `half-L1 + 0.1·(1 − fixed-7 macro-F1 of the dominant head)`, with half-L1 as a fraction. The epoch cap is 40 (`--max-epochs`) and patience is 10 (`--patience`). The archive used 20 and 128 at about 240 steps per epoch; here an epoch is about 2,100 steps, so 10 and 40 allow more optimizer steps than before.
- The `log(50)` coverage feature is kept, as Osvald advised.
- `strict_mixed_false_pure_rate` is the old tables' "false-pure in mixed stands": stands whose largest share of all seven is below 0.6, where the composition head gives one named species at least 0.8. `false_pure_rate_mixed` is a different purity-head diagnostic (purity > 0.5 where the largest named share is below 0.8) and is not comparable with the old tables.

These points were checked against the archived trainer on 1 December; the check is written into every run's `run_history.json`. Runs before that (the technical runs A–D) used the unscaled class balance and no clipping.

## Checks on 1 December 2026

Unless noted, every run used 1 × A100-40g on `pegasus` under account `lt`. Logs are in `runs/slurm_logs/` and results in `runs/2026-12-01_*`.

| Check | Job(s) | Result |
|---|---|---|
| GPU check | 4160655 | **Passed.** torch `2.14.0+cu130` with CUDA 13.0 on an A100-PCIE-40GB. GPU and CPU outputs differ by at most 3e-8. Synthetic worst-case batch (128 × 128 cells × 48 dates): 12.9 ms per step and 1.1 GiB at hidden 48, 16.9 ms and 1.9 GiB at hidden 96. A 2-epoch synthetic run worked, and the temporary files were removed. |
| Tile check, 14 tiles | 4160660 (CPU) | **14 of 14 passed.** 481,050 roster rows, 0 stands without a valid observation, 33–48 date slots per tile. |
| Loader, 3 tiles (34VEK, 34VEL, 34VFK), split roster | 4161422 (A) | 24,625 eligible fit stands → 22,246 technical fit and 2,379 technical validation. Loading took 44 s, 174 steps per epoch, 4–7 s per epoch. |
| Reproducibility | 4161423 (B) | B is **bit-for-bit identical** to A (weights and every epoch's metrics). |
| Restart (real `scancel` mid-epoch) | 4161748 → 4161781 (C) | Resumed at epoch 1, step 146 of 174. **Identical** to A. |
| Final release, stop and resume | 4161947 → 4161962 → 4161979 (D) | The final roster selects the same 24,625 stands. Resumed at epoch 1, step 87, and the run is **identical** to A, so the final package holds the same data and split. |

Run D first stopped again right after its resume, because the resume repeated `--stop-after-steps`. `train.py` now fires that flag only when the current session crosses the step.

## Measurements and full-scale estimate

The estimate scales the 3-tile runs linearly to all eligible fit and validation stands (about 307,000).

| | Measured (3 tiles) | Estimated full run |
|---|---|---|
| Loading | 13–44 s | about 9 min |
| Steps per epoch | 174 | about 2,100 |
| Time per epoch | 4 s | about 1 min including validation |
| Whole run (40-epoch cap) | | about 1 h, so **about 1 GPU-hour per mean48 model** |
| Peak RAM (MaxRSS) | 3.3–4.3 GiB | about 30–35 GiB, so **request about 40 GB** |
| CPU use | about 10% of 4 cores | 2–4 cores are enough |

GPU utilisation is not measured yet, because the test runs were too short. Comparing about 23 ms per real step with about 13 ms of pure GPU time, it is probably near 50%. Check it in the first long run with `srun --jobid=<id> --overlap nvidia-smi`. If it is below about 50%, prepare batches in a background thread (UT HPC asks for this). Width 96 and a 4–8 member ensemble together come to roughly 10 GPU-hours.

## Data path since the first run

The first run (job 4162250) took 48 minutes, of which 8 were spent reading 307,000 stands one by one from the shards, and three quarters of every batch was padding. Commit `9c10db88` changes how the data are read; the recipe is unchanged.

| | First version | Since `9c10db88` |
|---|---|---|
| Loading | 455 s | 23–51 s from the cache (built once, 12 min on a CPU node, 17 GB in `runs/cache/`) |
| Time per epoch, width 48 | 58 s | 29 s with random batches, 17 s with `--bucket-batches 50` |
| Whole run | 48 min for 40 epochs | 19 min for 60 epochs |
| RAM (MaxRSS) | 36 GiB | 3–8 GiB |
| GPU memory | 1.1 GiB | 18 GiB resident (the data), 22 GiB peak |

Checks on Rocket (jobs 4166978 and 4168100, 1 × A100-40g, `runs/2026-12-01_technical_v2_*`):
- Two identical runs and a stop/resume run are bit-identical, with default options and with bucketed batches, cosine decay and averaged weights together.
- The first run's best checkpoint scores 17.8567 pp through the new path against 17.8566 pp logged; the refitted scaler matches to 1e-8.

Commit `26a56958` removes about 19 waits for the GPU from every training step (padding sizes read back, fixed targets re-checked, loss terms converted for a log written every 50 steps). Results are bit-identical to the previous code on an A100 and an H200, also after stop and resume (jobs 4189490 and 4189491); an epoch at width 192 with compact inputs and cell coverage takes 19 s instead of 27 s on an A100-40g and 9.3 s instead of 11.7 s on an H200.

Before starting several GPU jobs on a new set of stands, build the cache once on a CPU node:

```bash
sbatch -p main --gres=none --cpus-per-task=1 --mem=8G --time=00:30:00 rocket/jobs/train.sbatch --prepare-only \
    --roster <training_roster.parquet> --cache-root /gpfs/helios/projects/sat2puu/runs/cache --run-dir /gpfs/helios/projects/sat2puu/runs/unused
```

A run with the current settings (width 192: about 15 minutes on an A100-40g, `--mem=16G` is enough). It stops eight epochs after the best epoch of the averaged weights and keeps that epoch in `model_final.pt`:

```bash
sbatch --time=00:50:00 rocket/jobs/train.sbatch \
    --roster /gpfs/helios/projects/sat2puu/users/miamelan/prepared/national_release_vB6GKJlB/package/provenance/training_roster.parquet \
    --cache-root /gpfs/helios/projects/sat2puu/runs/cache --compact-inputs \
    --cells-dir /gpfs/helios/projects/sat2puu/users/osvaldni/cell_coverage_2026-12-01 --cell-coverage \
    --bucket-batches 50 --ema-decay 0.9998 --stop-on-average --patience 8 --max-epochs 80 \
    --hidden 192 --seed 42 --run-dir /gpfs/helios/projects/sat2puu/runs/<date>_<name>
```

`--cells-dir` with `--cell-coverage` gives every cell the share of its area inside the stand polygon (tables written by `rocket/cell_coverage.py`); with `--cells-dir /gpfs/helios/projects/sat2puu/data/reference` alone the cell gets the yes/no flag "wholly inside". What each option bought is in the [experiment log](experiments.md).

## Rocket rules followed

From docs.hpc.ut.ee:
- **Login node:** no computation there. Only looking around, uploads, installs and Slurm commands. Small checks run as `srun -p testing` jobs.
- **Resources:** every job is sized at submission, and `sacct` was checked afterwards against the 90–100% guidance.
- **Temporary files:** in the node's `/tmp`, deleted at job end.
- **Data:** Mia's data are only read, and nothing is copied into home directories.
- **Outputs:** in `runs/`, group-readable (`umask 002`).

## Set up on Rocket (each person, once)

Work in your own folder `/gpfs/helios/projects/sat2puu/users/<your-user>/`, through an OnDemand terminal or SSH to `rocket.hpc.ut.ee`. These are light commands, allowed on the login node; anything heavier runs as a job.

1. **Get the code at this commit or later.** Use one of these:
   - In an existing clone: `git pull`.
   - Fresh clone: `git clone git@github.com:KimLiliiTamm/sat2puu.git`. This needs an SSH key added to GitHub. Over HTTPS, use a personal access token as the password.
   - Without GitHub access on Rocket: download the repository ZIP from GitHub, upload it with the OnDemand Files app, then `unzip -n` it.
2. **Session settings** (every new terminal):
   ```bash
   export UV_CACHE_DIR=/gpfs/helios/projects/sat2puu/.uv-cache; umask 002
   ```
3. **uv and Python,** once per person. They are installed into your home:
   ```bash
   python3 -m pip install --user uv==0.13.10
   uv python install 3.12
   ```
4. **The environment,** in the code folder. It takes about 20 s from the shared cache:
   ```bash
   UV_CONCURRENT_INSTALLS=2 uv sync --locked --exclude-newer P7D --python-preference only-managed
   uv pip install --python .venv/bin/python pyarrow==26.0.1
   ```
5. **Submit jobs from that code folder** (`sbatch rocket/jobs/...`). The jobs use `.venv/bin/python` from the folder they are submitted from, and their logs go to `/gpfs/helios/projects/sat2puu/runs/slurm_logs/`, which already exists.
6. **Optional:** a `gpu_check` job (about 1 min) confirms your setup before the first real run:
   ```bash
   sbatch --time=00:20:00 rocket/jobs/gpu_check.sbatch
   ```

Anyone in the project group can follow a running job without any setup:
- `tail -n 20 /gpfs/helios/projects/sat2puu/runs/slurm_logs/sat2puu-train-<jobid>.out`
- `squeue -u <user>`
- the run folder under `runs/`

## Practical notes

- **Environment:**
  - Each person needs their own code folder and venv under `users/<user>/`, because a venv points into its owner's home.
  - Python 3.12 comes from `uv python install 3.12`; no 3.12 module was seen.
  - `uv sync --locked` needs `--exclude-newer P7D` to match the lock's relative cutoff.
  - **pyarrow is not in `uv.lock`.** Install it with `uv pip install --python .venv/bin/python pyarrow==26.0.1`.
- **The OnDemand web terminal disconnects after idle time.** This never affects submitted jobs, but rerun the session settings (`export UV_CACHE_DIR=...; umask 002`) in a new tab.
- **GPU types:** `pegasus` has 4 × `a100-40g`. Alternatives are `a100-80g`, `h200-141g` and `b200-180g`. `tesla` (V100) is not supported by this torch build.

## The final run

It ran on 2 December 2026; the numbers are in [final results](results.md). One command trains the final ensemble and evaluates it. What the evaluation measures, and what has to be decided before it runs, is in [final evaluation](final_evaluation.md); the settings are in [`rocket/jobs/ensemble_settings.sh`](../rocket/jobs/ensemble_settings.sh): four members of width 384 with one extra hidden layer per stage, compact inputs and cell coverage, each stopping eight epochs after the best epoch of its averaged weights. The members leave 8,494 listed fit stands out of training; those are part of the test set.

From your code folder on Rocket, with the code at the current `main` and the environment set up as above:

```bash
bash rocket/jobs/final_run.sh
```

It first checks everything it needs (code, environment, roster, caches, coverage tables, baselines, the benchmark list, and whether Slurm accepts the jobs) and submits nothing if a check fails. Then it submits three things:

- **The members:** one GPU job each (A100-40g), about 30 minutes and €0.27 per member (74 s per epoch, about 23 epochs, 24 GiB of GPU memory). Folders `runs/ensemble_2026-12_w384/member_NN_seedS/`, logs `runs/slurm_logs/sat2puu-member-<job>_<member>.out`.
- **A CPU job** that prepares the inputs of the evaluation stands while the members train (about 45 minutes).
- **The evaluation,** which starts when every member has finished and runs for about 15 minutes: validation and its gate, the correction fitted on the calibration stands, the one scoring of the test stands, the benchmark and the two other held-out sets, the baselines, the report. Log `runs/slurm_logs/sat2puu-final-<job>.out`.

Results are in `runs/ensemble_2026-12_w384/final/`: `final_metrics.json` (every number of the report), `calibration.json` (the frozen correction), and per stand set `predictions.npz` with every member's and the ensemble's shares.

If something goes wrong:

- **A member fails or runs out of time:** the evaluation is cancelled. Run `bash rocket/jobs/final_run.sh` again: finished members exit within a minute and the failed one continues from its last checkpoint.
- **The evaluation is interrupted:** `sbatch rocket/jobs/final_eval.sbatch` continues where it stopped. No stand set is scored twice.
- **The gate does not pass** (validation worse than expected): the reserved stands are not read and the log says so. Stop there and look at the members' validation curves; do not change the limits.
- **Run the script twice by accident:** it refuses while jobs of the final run are queued or running, and when the run is complete.

The reserved stands are read once. Everything can be rehearsed without them: `sbatch rocket/jobs/final_eval.sbatch rehearsal` runs the same steps on validation stands only and writes to `rehearsal/` next to `final/`; it was last run in the night to 2 December with two finished models (job 4197665): on the stands standing in for the test the two-model ensemble scored 14.93 pp, and 14.62 after the correction fitted on the stand-in calibration stands.

More members later: `sbatch --array=4-7 rocket/jobs/ensemble.sbatch` trains them; scoring a larger ensemble on validation is `sbatch rocket/jobs/predict.sbatch /gpfs/helios/projects/sat2puu/runs/ensemble_2026-12_w384 8`. The final evaluation is for the four-member ensemble and is not repeated.

## Next steps

The current list is in the [experiment log](experiments.md#open-decisions-and-next-steps). The steps below are the plan as written before the first run.

1. **First real run, mean48 with seed 42.** Submit from the code folder:
   ```bash
   sbatch --mem=40G --time=03:00:00 rocket/jobs/train.sbatch \
       --roster /gpfs/helios/projects/sat2puu/users/miamelan/prepared/national_release_vB6GKJlB/package/provenance/training_roster.parquet \
       --seed 42 --hidden 48 --run-dir /gpfs/helios/projects/sat2puu/runs/<date>_mean48_s42
   ```
   - Check it once near epoch 10 and once near the end. Check GPU utilisation once while it trains.
   - Afterwards, right-size `--mem`/`--time` from `sacct` and `run_history.json`.
2. **Width 96** (`--hidden 96`) on the same data and seed. Repeat with seed 137 only if 96 looks better.
3. **Date-policy comparison** (all dates versus one per window). This needs a small loader option that is not built yet.
4. **4–8 ensemble members,** then calibration on the reserved calibration role, fitted to the chosen ensemble.
