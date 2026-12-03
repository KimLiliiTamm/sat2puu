# National training: experiment log

What has been run on the national release, what came out, and which choices follow from it with their reasons. Newest state first; update it after each batch of runs. The design itself is in [national training decisions](national_training.md), the setup and commands in [Training on Rocket](rocket_training.md).

All numbers are on the 38,335 eligible **validation** stands of `national_release_vB6GKJlB`. The reserved calibration and test stands have not been read by any run or analysis on this page; the final run of 2 December read them once, and its numbers are in [final results](results.md). "Share error" is half the summed absolute difference between predicted and registry shares (half-L1), in percentage points, averaged over stands. Predicting the fit-set average composition for every stand gives 56.9 pp.

## State on 1 December 2026, late evening

| | Share error | Dominant species correct | False-pure in strict-mixed stands |
|---|---:|---:|---:|
| Old 26-member ensemble (on 25,163 stands unseen by earlier work) | 22.56 pp | 80.5 % | 2.9 % |
| First national run, width 48, on those same stands | 18.11 pp | 83.9 % | 2.9 % |
| First national run, width 48, all validation | 17.86 pp | 84.5 % | 2.7 % |
| Width 120, 60 epochs, averaged weights | 16.18 pp | 86.2 % | 2.5 % |
| Width 192 with the inside-cell flag (eight seeds: 15.59–15.64) | 15.60 pp | 87.0 % | 2.3 % |
| Width 192 with cell coverage instead of the flag (four seeds) | 15.46–15.52 pp | 87.0 % | 2.1–2.5 % |
| Width 512 with the flag (one seed) | 15.42 pp | 87.0 % | 2.6 % |
| Width 192 with coverage and one extra layer per stage (two seeds) | 15.20 pp | 87.1 % | 2.5 % |
| Width 384 with coverage and one extra layer per stage (one seed) | 15.04 pp | 87.3 % | 2.6 % |
| Four seeds of width 192 with the flag, averaged | 15.26 pp | 87.3 % | 1.9 % |
| Eight seeds averaged | 15.20 pp | 87.4 % | 1.9 % |
| Eight seeds averaged, after the correction (penalty 1) | 14.74 pp | | 2.2 % |
| Two seeds of the deeper width 192 with coverage, averaged | 14.99 pp | 87.4 % | 2.2 % |
| The same two, after the correction | 14.62 pp | | |

"Dominant species correct" uses the largest predicted share, on stands with a unique largest registry share. "False-pure" counts stands whose largest registry share is below 0.6 but where one named species is predicted at 0.8 or more. Single models are scored at the best epoch of their averaged weights.

## Working choices so far

These are what the next runs use. The final width, ensemble size and correction settings are for the team to decide.

- **Recipe as archived, with three fixes** (commit `bbd7a821`): class-balance weights scaled to mean 1 over the fit stands, scaled inputs clipped to ±8, and the old tables' strict-mixed false-pure metric logged. Reason: these were in the archived trainer and had been lost in the description of the recipe.
- **Training cache and data on the GPU** (commit `9c10db88`). Reason: a run now takes 13–31 minutes instead of 48 and needs 3–8 GB of RAM instead of 36. The first run's best model scores 17.8567 pp through the new path against 17.8566 pp logged; repeat and stop/resume runs stay bit-identical. Inputs are stored as float16.
- **Size-bucketed batches** (`--bucket-batches 50`). Reason: random batches are 74 % padding. At seed 137 the bucketed and the random-batch run end at 17.25 and 17.28 pp, and they agree in every stand-size class.
- **Averaged weights** (`--ema-decay 0.9998`). Reason: validation error of the plain weights jumps by 0.3–0.5 pp between epochs; the averaged weights are smooth and end 0.2–0.3 pp below the best plain-weight epoch in every constant-rate run. What the average is: early in a run the trainer averages with a growing window (the weight of a step grows as the ninth power of its number), and the fixed decay of 0.9998 only takes over after step 49,990, about 24 epochs. The final recipe stops before that, so its kept model has about two thirds of its weight on the last tenth of the steps (the last one and a half epochs at the kept epoch) and nine tenths on the last fifth.
- **Stop when the averaged weights stop improving and keep their best epoch** (`--stop-on-average`, commit `6c12aaaa`). Reason: wider models reach their best error earlier (width 256 at epoch 26, width 120 at epoch 53) and then drift up by 0.2–0.3 pp, so a fixed 60 epochs is unfair to them. The averaged curve is smooth, so choosing its best epoch on validation costs little.
- **A per-cell input from the polygon** (`--cells-dir`, commit `f067ced8`): every cell tells the model whether it lies wholly inside the polygon, and edge cells are pooled with a learned weight. At width 120 it lowers the error from 16.18 to 15.75 pp (seed 42) and from 16.19 to 15.76 (seed 137). It changes the model's inputs: predicting a stand needs its polygon.
- **Cell coverage instead of the yes/no flag** (`--cell-coverage`, commit `0b1eddaf`): the share of each 20 m cell that lies inside the polygon (edge cells average 0.78), computed by `rocket/cell_coverage.py`; partly covered cells are pooled with a weight that falls with the uncovered share. On four seeds it beats the flag by 0.07–0.15 pp (0.11 on average), mostly in stands of 6–25 cells. It needs the polygon at prediction time, as the flag does.
- **Compact inputs** (`--compact-inputs`, commit `0b1eddaf`): 14 optical values and 5 date features per observation. The other 22 of the original 41 inputs never varied: four 10 m finite-fraction channels are 1 for every accepted observation, and the 18 visibility flags only mattered in the old masked pretraining. With and without them the error is the same (15.60 pp both, difference −0.00 [−0.06, +0.05]).
- **All chosen dates, not one per ten-day window.** `--one-date-per-window` (at most 24 dates per stand) is worse by 0.26 pp [0.19, 0.32] at width 120, in every stand-size class.
- **No cosine decay, no stronger weight decay.** Cosine at the same 40-epoch budget ended at 18.14 pp against 17.64 for constant rate with averaged weights. Weight decay 0.05 instead of 0.001 at width 256 reached 15.67 pp after 80 epochs against 15.53 after 26.
- **One more hidden layer in every stage** (`--extra-layers 1,1,1`, commit `bd2c1afb`). The network had two layers per observation, then one per cell and one per stand after the dates are averaged. With one more in each, width 192 goes from 15.52 to 15.20 pp, the same on a second seed, and the gain stays when two seeds are averaged (15.26 to 14.99). Two or three more layers add nothing.
- **Width is not settled; 384 looks like the end of the gains.** With the extra layers: 192: 15.20, 256: 15.12, 384: 15.04, 512: 15.05. Without them width 512 reaches 15.35, so depth buys more than width. Wider and deeper models reach their best epoch sooner and then get worse, so the training time of a run grows less than the epoch time.
- **No extra regularization at width 120 or below.** A sample of fit stands scores within 0.3 pp of validation there, so the model is not overfitting; dropout, label smoothing or mixup would add to the shrinkage toward the average that is already the main error.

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
| Inside-cell flag, seed 137 | 15.76 | 86.6 % |
| One date per ten-day window, seed 42 | 16.43 | 85.9 % |
| Both options, seed 42 | 15.98 | 86.5 % |

The flag helps in every stand-size class, most for stands of 11–20 cells (−0.5 to −0.6 pp).

Batches 4 and 5, widths with the inside-cell flag and the new stopping rule (`runs/2026-12-01_b4_*`, `b5_*`; commit `6c12aaaa`). Averaged weights at their best epoch; "after the correction" is the cross-fitted correction below with penalty 1:

| Width | Seed 42 | Seed 137 | After the correction | Best epoch | Seconds per epoch, A100 / H200 |
|---:|---:|---:|---:|---:|---:|
| 192 | 15.60 | 15.62 | 15.24 / 15.27 | 30 / 32 | 30 / 11.4 |
| 256 | 15.53 | 15.53 | 15.19 / 15.18 | 26 / 23 | 36 / 14.4 |
| 384 | 15.48 | 15.47 | 15.17 / 15.16 | 19 / 20 | 53 / 21.9 |
| 512 | 15.42 | | 15.07 | 17 | – / 30.4 |

- Eight seeds at width 192 span 15.59–15.64 (standard deviation 0.018), so differences of 0.05 pp between widths are real but small. From 192 to 512 the gain is 0.18 pp [0.13, 0.24] for seven times the parameters.
- A run stops eight epochs after its best one. Width 192 trains for about 39 epochs, width 512 for 25, so a width-512 run takes about 1.7 times as long as a width-192 run.

Batch 6, compact inputs and cell coverage at width 192 (`runs/2026-12-01_b6_*`; commit `0b1eddaf`):

| Seed | Yes/no flag | Cell coverage | Difference |
|---:|---:|---:|---:|
| 42 | 15.60 | 15.52 | −0.08 |
| 137 | 15.59 | 15.46 | −0.13 |
| 271 | 15.58 | 15.51 | −0.07 |
| 314 | 15.62 | 15.47 | −0.15 |

- With compact inputs the flag runs score the same as the earlier full-input runs (15.60 against 15.60 at seed 42).
- At seed 42 the gain from coverage sits in stands of 6–10 cells (−0.13 pp) and 11–25 cells (−0.21 pp); larger stands are unchanged. The 164 validation stands with at most five cells got worse (+1.4 pp), too few stands to judge from one seed.
- Seeds 137, 271 and 314 of this table were trained five at a time on one H200 (see Cards and cost).

Batches 7 and 8, deeper networks and width (`runs/2026-12-01_b7_*`, `b8_*`; compact inputs and cell coverage, seed 42 unless noted). "Extra layers" are more hidden layers in the per-observation, per-cell and per-stand stage; 0, 0, 0 is the network used until now:

| Width | Extra layers | Parameters | Share error | After the correction | Best epoch | Seconds per epoch, A100 |
|---:|---|---:|---:|---:|---:|---:|
| 192 | 0, 0, 0 (seeds 42, 137) | 156 k | 15.52 / 15.46 | 15.16 / 15.10 | 29 / 32 | 19 |
| 192 | 1, 0, 0 | 193 k | 15.36 | 14.99 | 24 | |
| 192 | 0, 1, 1 | 230 k | 15.38 | 15.07 | 24 | |
| 192 | 1, 1, 1 (seeds 42, 137) | 267 k | 15.20 / 15.20 | 14.86 / 14.89 | 21 / 22 | 29 |
| 192 | 2, 2, 2 | 378 k | 15.21 | 14.87 | 20 | 38 |
| 192 | 3, 3, 3 | 489 k | 15.21 | 14.88 | 23 | 47 |
| 256 | 1, 1, 1 | 470 k | 15.12 | 14.80 | 18 | 43 |
| 384 | 1, 1, 1 | 1.05 M | 15.04 | 14.74 | 15 | |
| 512 | 0, 0, 0 | 1.07 M | 15.35 | 14.94 | 13 | |
| 512 | 0, 1, 1 | 1.60 M | 15.18 | 14.79 | 12 | |
| 512 | 1, 1, 1 | 1.86 M | 15.05 | 14.71 | 12 | |

- **One extra layer per stage is worth about 0.3 pp** at width 192 (−0.32 [−0.38, −0.26] at seed 42, −0.26 at seed 137) and at width 512 (−0.30). The per-observation layer and the cell and stand layers each bring about half. It helps in every stand-size class, most in stands of 6–10 cells (−0.47 pp).
- **More than one extra layer adds nothing** (+0.02 [−0.04, +0.07] for two, the same for three).
- **Width with the deeper network:** 256 is 0.08 pp better than 192 [0.04, 0.13], 384 a further 0.07 [0.02, 0.12], and 512 equals 384 (0.00 [−0.04, +0.05]).
- **The gain survives averaging:** two seeds of the deeper width 192 average to 14.99 pp (14.62 after the correction), against 15.26 (14.85) for two seeds without the extra layers.
- The extra per-observation layer is what costs time (about 10 s per epoch on an A100 at width 192); the cell and stand layers see few inputs and are almost free. Widths 384 and 512 were trained two at a time on an H200 and have no A100 timing.

## The ensemble study

Plan with decision rules written before the runs finished: Osvald's local `reports/ensemble_study_2026-12-01/plan.md`. All members have width 192 and the inside-cell flag (`runs/study_w192_inside*`). Numbers are share error on validation; "corrected" applies the correction below (penalty 1), cross-fitted with one fixed fold assignment.

| Setting | Uncorrected | Corrected |
|---|---:|---:|
| One member (mean of eight seeds) | 15.61 | 15.26 |
| Two seeds averaged (mean over all pairs) | 15.38 | 14.97 |
| Four seeds averaged (mean over all subsets) | 15.26 | 14.82 |
| Eight seeds averaged | 15.20 | 14.74 |
| Four widths averaged (120, 192, 256, 384; seed 42) | 15.20 | 14.77 |
| Four county-fold members averaged | 15.31 | 14.89 |
| Eight seeds, geometric instead of arithmetic mean | 15.08 | 14.71 |

- **Size.** After the correction the error follows 14.67 + 0.59 / members: the second member brings 0.29 pp, members 3–4 together 0.15, members 5–8 together 0.07. Projected, not measured: 26 members would be about 0.05 below eight.
- **County folds do not help.** Each member left out the fit stands of one county (Harju, Pärnu, Tartu, Ida-Viru). Their average is 0.05 pp [0.02, 0.08] worse than the same four seeds trained on everything (0.08 after the correction). The loss is the missing local data: outside those four counties the two ensembles are level (+0.02 [−0.02, +0.05]), and fold members disagree hardly more than seed members do.
- **A county's own fit stands matter.** Without them the error on that county's validation stands rises by about 0.6 pp relative to the other counties (0.3 to 0.75 by county; the single-county figures are noisy). The model is tied to the region and season it was trained on, so these validation numbers hold for stands inside the trained area.
- **Mixed widths** (one draw, one seed per width) are 0.05 pp better than four seeds of width 192 after the correction. About a third of that comes from better members; the rest comes from the width-120 member, which disagrees more with the others. Widths 192 to 384 are no more diverse among themselves than seeds are.
- **Averaging rule.** The geometric mean is sharper before the correction and 0.03 pp better after it. Averaging first and correcting once (14.81) beats correcting each member and then averaging (14.87).
- **What the plan's rules give:** same width, different seeds, arithmetic mean, one correction fitted on the average, and four members. Eight members are a further 0.07 pp better [0.05, 0.09]: a real difference, below the 0.1 pp bar that the plan set as worth a doubling. Size and setting remain the team's decision.
- **Limits.** Everything here is at width 192 with the yes/no flag, on validation, with the correction cross-fitted inside validation. The correction lowers the share error by 0.36–0.46 pp and raises the false-pure rate (eight seeds: 1.9 % to 2.2 %). An independent recomputation and two reviews of the analysis confirmed the numbers and the outcome of the rules (Osvald's local `reports/ensemble_study_2026-12-01/`).

## Cards and cost

- **The training step no longer waits for the GPU** (commit `26a56958`). The trainer used to read values back from the GPU about 19 times per step. Without that an epoch at width 192 (compact inputs, coverage) takes 19 s instead of 27 s on an A100-40g and 9.3 s instead of 11.7 s on an H200, with bit-identical weights and metrics. All timings in the tables above are from before this change.
- **One run per card:** an H200 or B200 is about twice as fast as an A100 and costs four times as much per hour, so a width-192 run costs about €0.12 on an A100 and €0.22 on an H200.
- **Several runs on one large card** only pay with NVIDIA MPS started inside the job, and only for small models (two deeper runs of width 384 and 512 at once took as long as one after the other): five runs at once took 33–37 s per epoch each with the old step (1.6 times the throughput of one run alone, about €0.19 per run). Without MPS the processes take turns and four at once took 65 s per epoch each. Each process holds its own copy of the data on the card (about 24 GiB), so five fit on an H200.
- **Scoring belongs on a GPU:** one job that loads the data once scores six finished runs in a minute (2–6 s per model); on eight CPU cores a wide model takes two minutes.
- `sbatch` wants the GPU type named: `--gres=gpu:a100-40g:1`, `gpu:h200-141g:1`, `gpu:b200-180g:1`.
- All runs of 1 December together cost about €17.

## A clean look before the final run

On the evening of 1 December seven independent reviewers went through the whole pipeline (labels and split, imagery and extraction, inputs and architecture, loss and model selection, the trainer, the evaluation design, the standing assumptions), each challenged by a second reviewer. Their full findings are in Osvald's local `reports/clean_look_2026-12-01/`.

**Checked and found sound:** the conversion from digital numbers to reflectance; the training cache against the raw cell files (every cell and observation of one tile rebuilt exactly); the 20 m cell grid against the Sentinel-2 grid; the scaler, priors and class weights (fit stands only); every fit stand appears once per epoch; padding and masked dates do not leak into the pooled values; the order of the coverage tables; label construction and the species mapping; the split counts against the policy; no remaining dead inputs; the correction reaches the same optimum from four starting points.

**Validation is easier than the test will be.** Stands that earlier work had used could be assigned to fit or validation, but not to calibration or test. They are 22.7 % of validation, and they are larger and purer. Every validation number in this log therefore runs about 0.75 pp below what the same model scores on stands like the test stands. Rankings and differences between settings are the same on both.

| | All validation | Stands like the test stands | Stands used in earlier work |
|---|---:|---:|---:|
| Final recipe, one model | 15.04 | 15.79 | 12.51 |
| The same, after the correction (penalty 1) | 14.74 | 15.47 | 12.26 |
| Width 192 deeper, two seeds averaged | 14.99 | 15.73 | 12.49 |
| Size study (width 192, flag), one seed | 15.60 | 16.38 | 12.94 |
| Size study, four seeds | 15.26 | 16.00 | 12.72 |

Mixed in their real proportion (18.1 % of the eligible stands were used in earlier work) one model of the final recipe is at about 15.2 pp. So that the final test reflects all eligible stands and not only the harder ones, 8,494 earlier-used fit stands are left out of the final members' training and added to the test set (Osvald's decision of 1 December); the test then has 46,828 stands. The forecast for four members is about 14.8 pp on the test (14.5 after the correction) ([final evaluation](final_evaluation.md)).

**A decaying learning rate does not help the final recipe** (`runs/2026-12-01_b9_*`, seed 42). The final model starts to get worse after epoch 14, so two runs with a cosine decay were tried:

| Learning rate | Best epoch | Share error |
|---|---:|---:|
| Constant (the recipe) | 15 | 15.05 |
| Cosine to zero over 16 epochs | 11 | 15.07 |
| Cosine to zero over 24 epochs | 13 | 15.01 |

All within the seed noise of about 0.03 pp. The averaged weights already give what a decay would.

**Gradient-boosting baselines on the same fit stands** (`rocket/stand_features.py`, `rocket/xgb_baseline.py`; validation, all stands):

| Model | Share error | Dominant species correct | False-pure |
|---|---:|---:|---:|
| The fit-set average for every stand | 56.9 | | |
| XGBoost, Liis's recipe (Sentinel-2 part) | 24.38 | 79.8 % | 1.3 % |
| XGBoost, our own (best of four settings) | 19.87 | 81.6 % | 4.8 % |
| The network, final recipe, one model | 15.04 | 87.3 % | 2.6 % |

- Liis's recipe here means her features that come from Sentinel-2 (per stand and ten-day window the mean of ten bands and four indices, and her seasonal signature features) with her model settings (seven regressors, 400 trees, depth 6). Her lidar-height and soil features are not available for the national stands.
- Our own version adds statistics over a stand's dates and between its cells and the cell coverage. Of the settings tried, one model trained on the shares through a softmax (depth 8) was best; seven independent regressors reached 22.4 pp. It stopped at its cap of 3,000 rounds, so a little more is possible.
- Both baselines go through the final evaluation on the same stands as the network, each with its own correction.

**The calibration phase cannot do more than the current correction** (a panel of three explorations and a skeptic, about sixty variants on validation predictions, cross-fitted by 5 km square; Osvald's local `reports/calibration_ideas_2026-12-01/`). Other ways of reshaping the shares, using the network's purity and dominant outputs, small models on all outputs and separate corrections by stand size gain at most 0.03 pp, which is what picking the best of many variants produces by itself. The purity output knows almost nothing about mixed stands that the shares do not already show. Rules that seemed to halve the false-pure rate only parked stands at 0.79, just under the 0.8 line. What would help is information the outputs do not hold: knowing which species are present in a stand would be worth 2.5 pp.

**Stated as limits, not changed:** what the scene classification calls clear still contains some haze and cloud edge (no effect on the error was measurable in two tiles after controls); the network cannot tell the satellite and orbit of an image; each tile's calendar of dates identifies the tile, so the network can learn regional habits although no coordinates enter; attention over dates has not been retried at this data size; the label-age effect (stands inventoried in 2022 score worse than those of 2025, mostly in the older stages) is reported by stage and year, not removed.

## What the first run's errors look like

From the saved validation predictions (scripts and results in `reports/mean48_s42_run_analysis_2026-12-01/` and `reports/uplift_ideas_2026-12-01/`, local).

- **Stand size dominates.** 23.5 pp for stands of 6–10 cells, 11.0 pp at the 128-cell cap. Half of the validation stands are under 1 ha. The extra error of small stands is scatter from less information, not a bias that a size-aware correction could remove (such a correction gains about 0.05 pp).
- **Edge cells carry worse signal.** On 29,379 stands with at least four cells wholly inside the polygon and four edge cells, the model scores 19.2 pp from four inside cells alone and 27.7 pp from four edge cells alone. Hiding edge cells at prediction time helps slightly where at least six inside cells remain (−0.09 pp overall) and hurts where few remain; 4.6 % of stands have no inside cell at all. So edge cells should stay, and the model should know which they are.
- **Predictions are pulled toward the average.** Where the registry's dominant share averages 0.97 the model predicts 0.87, and 3.2 of the 17.9 pp are shares given to species the registry lists as absent.
- **Mature stands and rare groups.** Stage Y: 20.8 pp against 15.2 for stage K. Dominant-species recall: pine 90 %, birch 88 %, spruce 81 %, grey alder 81 %, black alder 66 %, aspen 63 %, other 48 %; missed broadleaves mostly go to birch. Reweighting classes only moves errors between birch, grey alder and the rarer groups.
- **Labels age.** Stands inventoried in 2022 score about 2.8 pp worse than those of 2025 after controls, with three times as many very large errors, as expected if some stands changed since the inventory.
- **A fit stand next door does not help.** Within a stand-size class, having a fit stand nearby does not lower the error. A whole county of fit stands does: see the ensemble study above.

## A correction after training

One threshold per species plus one global power applied to the predicted shares (subtract, clip at zero, renormalize, raise to the power, renormalize), fitted for share error plus a penalty on false-pure calls. "Penalty 1" charges one percentage point of share error for every percent of all stands that is a false-pure call; strict-mixed stands are 24 % of validation, so on the false-pure rate reported here the weight is about 0.24. Cross-fitted in five folds on the first run's validation predictions; it uses no stand features.

| Penalty | Share error | False-pure | Largest share < 0.4 | 0.4–0.6 | 0.6–0.8 | ≥ 0.8 |
|---|---:|---:|---:|---:|---:|---:|
| Uncorrected | 17.86 | 2.65 % | 24.8 | 22.4 | 19.9 | 13.9 |
| 0 | 17.10 | 5.20 % | 26.1 | 22.7 | 19.7 | 12.2 |
| 0.5 | 17.18 | 3.64 % | 24.9 | 22.0 | 19.6 | 12.9 |
| 1 | 17.31 | 3.07 % | 24.2 | 21.6 | 19.6 | 13.4 |
| 2 | 17.66 | 2.01 % | 23.2 | 21.1 | 19.7 | 14.4 |

At penalty 1 every purity class improves. The price is that small real admixtures are trimmed: registry shares of 5–20 % still predicted at 2 % or more drop from 86 % to 80 %. The gains of wider models survive this correction (width 48: 16.86 pp, width 120: 15.82 pp, widths 96 + 120: 15.60 pp, each with its own cross-fitted fit). The final fit belongs on the calibration stands, on the final model or ensemble, with the false-pure budget chosen by the team.

A per-stand confidence is also feasible: an expected-error estimate from the model's own outputs ranks stands with Spearman 0.74 and is calibrated across deciles. Stand size adds nothing to it.

## Open decisions and next steps

1. The final run was done on 2 December: [final results](results.md). It is one command: four members of width 384 with one extra hidden layer per stage, then the evaluation ([Training on Rocket, the final run](rocket_training.md#the-final-run)). What it measures and how the numbers are to be read is fixed in [final evaluation](final_evaluation.md), written before any reserved stand was read.
2. Ensemble size four was chosen by Osvald: eight would be about 0.07 pp better in the size study. Members can be added later without retraining the first ones.
3. The correction's primary penalty is 1 (Osvald, 1 December); the table in [final evaluation](final_evaluation.md) shows what each value costs. Penalties 0, 0.5 and 2 are reported next to it.

## Caveats

- Validation has been used for every comparison above, and it is an easier set of stands than the test (see "A clean look before the final run"). The test stands give the unbiased figure once, at the end.
- The model is for stands of at least 0.25 ha in stages L, K, V and Y with a 2022–2025 inventory, seen in 2025 imagery. It has not been tested on another year, and a county left out of training scores about 0.6 pp worse.
- The old ensemble was trained on about 30,000 stands with at most 49 inside cells and 17 dates; the comparison is between the products as trained, not between architectures.
- Most single-model comparisons rest on one or two seeds per setting; eight seeds at width 192 differ by at most 0.05 pp.
