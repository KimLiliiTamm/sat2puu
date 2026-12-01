# National training: experiment log

What has been run on the national release, what came out, and which choices follow from it with their reasons. Newest state first; update it after each batch of runs. The design itself is in [national training decisions](national_training.md), the setup and commands in [Training on Rocket](rocket_training.md).

All numbers are on the 38,335 eligible **validation** stands of `national_release_vB6GKJlB`. The reserved calibration and test stands have not been read by any run or analysis. "Share error" is half the summed absolute difference between predicted and registry shares (half-L1), in percentage points, averaged over stands. Predicting the fit-set average composition for every stand gives 56.9 pp.

## State on 1 December 2026, evening

| | Share error | Dominant species correct | False-pure in strict-mixed stands |
|---|---:|---:|---:|
| Old 26-member ensemble (on 25,163 stands unseen by earlier work) | 22.56 pp | 80.5 % | 2.9 % |
| First national run, width 48, on those same stands | 18.11 pp | 83.9 % | 2.9 % |
| First national run, width 48, all validation | 17.86 pp | 84.5 % | 2.7 % |
| Width 48, 60 epochs, averaged weights | 17.31 pp | 85.4 % | 2.6 % |
| Width 120, 60 epochs, averaged weights | 16.18 pp | 86.2 % | 2.5 % |
| Widths 96 + 120 averaged (two members) | 16.06 pp | 86.5 % | 2.3 % |
| Width 256 at its best epoch (26) | 15.94 pp | 86.4 % | 2.6 % |
| Width 120 with the inside-cell flag, 60 epochs | 15.75 pp | 86.8 % | 2.5 % |

"Dominant species correct" uses the largest predicted share, on stands with a unique largest registry share. "False-pure" counts stands whose largest registry share is below 0.6 but where one named species is predicted at 0.8 or more.

## Working choices so far

These are what the next runs use. The final width, ensemble size and correction settings are for the team to decide.

- **Recipe as archived, with three fixes** (commit `bbd7a821`): class-balance weights scaled to mean 1 over the fit stands, scaled inputs clipped to ±8, and the old tables' strict-mixed false-pure metric logged. Reason: these were in the archived trainer and had been lost in the description of the recipe.
- **Training cache and data on the GPU** (commit `9c10db88`). Reason: a run now takes 13–31 minutes instead of 48 and needs 3–8 GB of RAM instead of 36. The first run's best model scores 17.8567 pp through the new path against 17.8566 pp logged; repeat and stop/resume runs stay bit-identical. Inputs are stored as float16.
- **Size-bucketed batches** (`--bucket-batches 50`). Reason: random batches are 74 % padding. At seed 137 the bucketed and the random-batch run end at 17.25 and 17.28 pp, and they agree in every stand-size class.
- **Averaged weights** (`--ema-decay 0.9998`). Reason: validation error of the plain weights jumps by 0.3–0.5 pp between epochs; the averaged weights are smooth and end 0.2–0.3 pp below the best plain-weight epoch in every constant-rate run.
- **Stop when the averaged weights stop improving and keep their best epoch** (`--stop-on-average`, commit `6c12aaaa`). Reason: wider models reach their best error earlier (width 256 at epoch 26, width 120 at epoch 53) and then drift up by 0.2–0.3 pp, so a fixed 60 epochs is unfair to them. The averaged curve is smooth, so choosing its best epoch on validation costs little.
- **The inside-cell flag** (`--cells-dir`, commit `f067ced8`): every cell tells the model whether it lies wholly inside the polygon; edge cells are pooled with a learned weight. Reason: at width 120 and seed 42 it lowers the error from 16.18 to 15.75 pp, while the two baseline seeds differ by 0.01 pp. It changes the model's inputs: predicting a stand needs its polygon to flag the cells.
- **No cosine decay for now.** At the same 40-epoch budget it ended at 18.14 pp, against 17.64 pp for constant rate with averaged weights.
- **Width 192 as the working width, not settled.** Rule: the smallest width within about 0.15 pp of the best. See the width table below; 256 and 384 are being run with the inside-cell flag.
- **No extra regularization at width 120 or below.** A sample of fit stands scores within 0.3 pp of validation there, so the model is not overfitting; dropout, label smoothing or mixup would add to the shrinkage toward the average that is already the main error. From width 144 up the error rises again after the best epoch, so one run with stronger weight decay (0.05 instead of 0.001) is being tried at width 256.

## Runs

Batch 1 (commit `9c10db88`; run folders `runs/2026-12-01_b1_*` on Rocket; plan and analysis scripts in Osvald's local `reports/next_runs_2026-12-01/`). Seed 42 unless noted, epoch cap 60, patience 10 on the plain weights.

| Run | Epochs | Plain weights, best epoch | Averaged weights, last epoch |
|---|---:|---:|---:|
| Width 48, bucketed | 60 | 17.50 | 17.31 |
| Width 48, bucketed, seed 137 | 58 | 17.53 | 17.25 |
| Width 48, random batches, seed 137 | 60 | 17.44 | 17.28 |
| Width 48, bucketed, cosine, 40 epochs | 40 | 18.14 | 18.14 |
| Width 72 | 60 | 16.94 | 16.64 |
| Width 96 | 44 | 16.70 | 16.44 |
| Width 120 | 60 | 16.44 | 16.18 |

- The two width-48 seeds differ by 0.06 pp. With two seeds this is a rough yardstick, not an interval.
- Width 96 stopped at epoch 44 because the patience rule watches the plain weights; its averaged weights were still improving. It is being rerun for the full 60 epochs together with widths 144 and 192 (`runs/2026-12-01_b2_*`).
- An epoch takes 17–20 s at every width, so width costs almost nothing in training time.
- Averaging the predictions of two width-48 seeds gives 17.08 pp, about 0.2 pp better than either. This is the first measurement of what an ensemble of new members adds.

The first run (`runs/2026-12-01_mean48_s42`, random batches, cap 40) reached 17.86 pp at its best epoch 35.

Batch 2, widths (`runs/2026-12-01_b2_*`; seed 42, 60 epochs, no early stopping). Averaged weights at each width's best epoch, and the same model after the correction described below (penalty 1):

| Width | Best epoch | Share error at the best epoch | After the correction | At epoch 60 |
|---:|---:|---:|---:|---:|
| 48 | 60 | 17.31 | 16.86 | 17.31 |
| 72 | 60 | 16.64 | 16.20 | 16.64 |
| 96 | 58 | 16.33 | 15.96 | 16.33 |
| 120 | 53 | 16.18 | 15.81 | 16.18 |
| 144 | 45 | 16.13 | 15.79 | 16.18 |
| 192 | 32 | 16.01 | 15.67 | 16.20 |
| 256 | 26 | 15.94 | 15.58 | 16.3 (epoch 56) |

- Each step in width buys less: 0.67 pp from 48 to 72, 0.17 pp from 120 to 192, 0.07 pp from 192 to 256.
- At epoch 60 widths 120 to 256 all sit at 16.2–16.3 pp, which is why the first comparison (at the last epoch) made 120 look as good as the wider models.
- An epoch takes 20 s at width 120, 29 s at 192 and 35 s at 256; the wider models need fewer epochs, so a run costs about the same.

Batch 3, input options at width 120 (`runs/2026-12-01_b3_*`; 60 epochs):

| Run | Share error | Dominant species correct |
|---|---:|---:|
| Baseline, seed 42 (from batch 1) | 16.18 | 86.2 % |
| Baseline, seed 137 | 16.19 | 86.2 % |
| Inside-cell flag, seed 42 | 15.75 | 86.8 % |
| Inside-cell flag, seed 137 | running; 15.92 at epoch 30, baseline 16.39 there | |
| One date per ten-day window, seed 42 | running | |
| Both options, seed 42 | running | |

## What the first run's errors look like

From the saved validation predictions (scripts and results in `reports/mean48_s42_run_analysis_2026-12-01/` and `reports/uplift_ideas_2026-12-01/`, local).

- **Stand size dominates.** 23.5 pp for stands of 6–10 cells, 11.0 pp at the 128-cell cap. Half of the validation stands are under 1 ha. The extra error of small stands is scatter from less information, not a bias that a size-aware correction could remove (such a correction gains about 0.05 pp).
- **Edge cells carry worse signal.** On 29,379 stands with at least four cells wholly inside the polygon and four edge cells, the model scores 19.2 pp from four inside cells alone and 27.7 pp from four edge cells alone. Hiding edge cells at prediction time helps slightly where at least six inside cells remain (−0.09 pp overall) and hurts where few remain; 4.6 % of stands have no inside cell at all. So edge cells should stay, and the model should know which they are.
- **Predictions are pulled toward the average.** Where the registry's dominant share averages 0.97 the model predicts 0.87, and 3.2 of the 17.9 pp are shares given to species the registry lists as absent.
- **Mature stands and rare groups.** Stage Y: 20.8 pp against 15.2 for stage K. Dominant-species recall: pine 90 %, birch 88 %, spruce 81 %, grey alder 81 %, black alder 66 %, aspen 63 %, other 48 %; missed broadleaves mostly go to birch. Reweighting classes only moves errors between birch, grey alder and the rarer groups.
- **Labels age.** Stands inventoried in 2022 score about 2.8 pp worse than those of 2025 after controls, with three times as many very large errors, as expected if some stands changed since the inventory.
- **The random split does not flatter the numbers.** Within a stand-size class, having a fit stand nearby does not lower the error.

## A correction after training

One threshold per species plus one global power applied to the predicted shares (subtract, clip at zero, renormalize, raise to the power, renormalize), fitted for share error plus a penalty on false-pure calls. Cross-fitted in five folds on the first run's validation predictions; it uses no stand features.

| Penalty | Share error | False-pure | Largest share < 0.4 | 0.4–0.6 | 0.6–0.8 | ≥ 0.8 |
|---|---:|---:|---:|---:|---:|---:|
| Uncorrected | 17.86 | 2.65 % | 24.8 | 22.4 | 19.9 | 13.9 |
| 0 | 17.10 | 5.20 % | 26.1 | 22.7 | 19.7 | 12.2 |
| 0.5 | 17.18 | 3.64 % | 24.9 | 22.0 | 19.6 | 12.9 |
| 1 | 17.31 | 3.07 % | 24.2 | 21.6 | 19.6 | 13.4 |
| 2 | 17.66 | 2.01 % | 23.2 | 21.1 | 19.7 | 14.4 |

At penalty 1 every purity class improves. The price is that small real admixtures are trimmed: registry shares of 5–20 % still predicted at 2 % or more drop from 86 % to 80 %. The gains of wider models survive this correction (width 48: 16.86 pp, width 120: 15.82 pp, widths 96 + 120: 15.60 pp, each with its own cross-fitted fit). The final fit belongs on the calibration stands, on the final model or ensemble, with the false-pure budget chosen by the team.

A per-stand confidence is also feasible: an expected-error estimate from the model's own outputs ranks stands with Spearman 0.74 and is calibrated across deciles. Stand size adds nothing to it.

## Being tested next

1. Widths 192, 256 and 384 with the inside-cell flag and the new stopping rule, and width 256 with stronger weight decay (`runs/2026-12-01_b4_*`).
2. One date per ten-day window per stand (`--one-date-per-window`, at most 24 dates instead of every chosen scene), at width 120.
3. The ensemble study at the settled width: how much 1, 2, 4 and 8 members with different seeds add; four widths against four seeds; four members that each leave out the fit stands of one county against four that do not. Judged after the correction; a setting replaces "same width, seeds only" only if it is better by more than 0.1 pp.
4. A one-command launcher for the final ensemble (`rocket/jobs/ensemble.sbatch`, scoring with `rocket/predict.py`).

## Caveats

- Validation chose the epoch in the first run and has been used for every comparison above, so these numbers are somewhat optimistic. The test stands give the unbiased figure once, at the end.
- The old ensemble was trained on about 30,000 stands with at most 49 inside cells and 17 dates; the comparison is between the products as trained, not between architectures.
- Most comparisons rest on one seed per setting.
