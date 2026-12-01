# Final evaluation: what is fixed before the reserved stands are read

Written on 1 December 2026, before any calibration, test, held-out or protected stand has been scored by any model of the final recipe. The run itself is one command, `bash rocket/jobs/final_run.sh` ([Training on Rocket](rocket_training.md#the-final-run)); this page says what it does and how its numbers are to be read. The choices behind the model are in the [experiment log](experiments.md).

## What runs, in this order

1. Four members are trained: width 384, one extra hidden layer per stage, compact inputs, cell coverage, seeds 42, 137, 271 and 314 (`rocket/jobs/ensemble_settings.sh`). Their shares are averaged. They do not train on 8,494 fit stands that are set aside for the test (see "Which stands the test is").
2. One evaluation job then runs without a human step in between (`rocket/jobs/final_eval.sbatch`, code in `rocket/final_eval.py`):
   - **Validation and a gate.** The reserved stands are read only if the ensemble scores at most 15.0 pp and every member at most 15.3 pp on all validation stands, uncorrected. The one run of this recipe scored 15.04 pp and four members are expected near 14.7; the gate only checks that training went as expected.
   - **Calibration.** The correction (one threshold per species, then one power) is fitted once on the calibration stands and frozen (`calibration.json`). An estimate of each stand's expected error is fitted on the same stands.
   - **Test,** the stands set aside from fitting, then the three other held-out sets below. Each set is scored once; the code refuses a second time.
   - **Baselines** on the same stands, and the report (`final_metrics.json`).

## Which stands the test is

The split kept every stand that earlier work had used (18.1 % of the eligible stands, mostly stands whose predictions were looked at in the autumn experiments) out of calibration and test. Those stands were picked non-randomly at the time and are larger and purer than the rest: median 1.49 ha against 0.84 ha, and one model of the final recipe scores 12.5 pp on them against 15.8 pp on the others. A test without them is harder than the eligible stands as a whole, by about 0.6 pp.

So that the test reflects all eligible stands, 8,494 of the earlier-used fit stands (a fixed pseudo-random sample, whole physical groups, `held_out_used_stands.txt`) are left out of the final members' training and scored once, together with the test stands. 38,334 test stands and 8,494 of these give the eligible stands' own mix (18.1 %). The earlier work that used them chose between old models; none of its models or settings is in the final recipe, and no label of a held-out stand reaches the model that predicts it.

## The primary number

The share error of the corrected four-member ensemble on **all eligible stands**: the test stands together with the held-out earlier-used stands (`all_eligible` in the report). Share error is half the summed absolute difference between predicted and register shares, in percentage points, averaged over stands. The test stands alone (stands no earlier work touched) are reported next to it as the strict figure.

- **The correction's penalty** on false-pure calls is 1 (Osvald, 1 December). It charges one percentage point of share error for every percent of all stands that is a false-pure call. Penalties 0, 0.5 and 2 and the uncorrected ensemble are reported next to it. On the validation stands that no earlier work used, one model of the final recipe gives:

  | Penalty | Share error | False-pure |
  |---|---:|---:|
  | Uncorrected | 15.79 | 2.74 % |
  | 0 | 15.38 | 4.03 % |
  | 0.5 | 15.40 | 3.26 % |
  | 1 | 15.47 | 2.67 % |
  | 2 | 15.70 | 2.01 % |

  Penalty 1 keeps the false-pure rate at about its uncorrected level; penalty 0 is the best share error and raises false-pure calls by half.
- **One model:** member 0 (seed 42) with its own correction, as the light option.
- **Also reported:** the false-pure rate, how often the largest predicted share is the register's largest species, the area-weighted share error (small stands are half of the stands and a fifth of the area), and per species the RMSE, bias and R².
- **Subgroups:** cell count, largest register share, county, development stage, inventory year, stage by inventory year, and whether earlier work had used the stand.
- **Uncertainty:** bootstrap intervals (1,000 resamples, fixed seed) over stands, over 5 km squares, and over counties where a set has at least ten. Neighbouring stands share images and species, so the interval over squares is the one to quote. All of them describe this set of stands in 2025 and say nothing about another year or region.

## What to expect

Written before any of these stands is read. Validation mixes the two kinds of stands in a slightly different proportion (22.7 % earlier-used), so its numbers are not the forecast.

| Four members | Uncorrected | Corrected |
|---|---:|---:|
| All eligible stands (the primary number) | about 14.8 | about 14.5 |
| Test stands alone | about 15.4 | about 15.1 |
| Held-out earlier-used stands alone | about 12.3 | about 12.0 |

A test-alone result 0.7–0.8 pp above the validation figures of the experiment log is this difference in the stands, not overfitting.

## The other held-out sets

- **Benchmark:** the 1,696 held stands of the earlier comparison with Liis's recipe ([benchmark](benchmark.md)). 1,655 are in the roster, all in the protected 5 km squares, so no national model was fitted on them or on their neighbours. The primary benchmark figure is on the 1,364 later-stage stands with a usable label; the 291 young stands are reported separately; 41 are no longer in the register. Labels are the roster's (all first-layer records), not the five-largest-record labels of the earlier comparison, and every benchmark stand has a 2022 inventory. The new numbers are therefore not comparable with the 26.33 and 21.24 pp of the earlier comparison.
- **Blocks:** every later-stage stand with a usable label in the protected squares, about 15,400. This is a spatial hold-out: whole squares, not single stands, were kept out. About a quarter of these stands appeared in earlier prediction files.
- **Young:** a fixed sample of 15,000 young stands (stage N) outside the protected squares. The models never train on young stands, so this is a result from outside the training domain, reported uncorrected and corrected.

None of these sets is used for any choice.

## Baselines

Scored on the same stands, each with its own correction fitted on the calibration stands with the same penalty; differences to the ensemble are paired, with intervals. Both are fitted without the 8,494 held-out stands, like the network.

- **The fit-set average composition** for every stand.
- **XGBoost, Liis's recipe (Sentinel-2 part):** per stand and ten-day window the mean of ten bands and of NDVI, NDRE, NDMI and NBR, and her seasonal signature features; seven regressors with her settings (400 trees, depth 6, learning rate 0.1). Her lidar-height and soil features are not available for the national stands. Trained on the same fit stands as the network.
- **XGBoost, our own:** the same kind of model with more features (statistics over a stand's dates and between its cells, cell coverage) and settings chosen on validation.

Both are trained and frozen before the run (`rocket/xgb_baseline.py`, features from `rocket/stand_features.py`). On all validation stands they score 24.38 pp (Liis's recipe) and 19.87 pp (our own), against 15.04 pp for one model of the network.

## What the numbers do not say

- **Scope.** Stands of at least 0.25 ha in development stages L, K, V and Y with an inventory in 2022–2025: about a fifth of the register's stands, with more company-owned forest than the register as a whole.
- **Agreement with the register, not with the ground.** Labels are inventory estimates up to three years older than the imagery. Stands inventoried in 2022 score worse than those of 2025, mostly in the older stages, as expected where stands were cut or thinned after the inventory.
- **One year, one area.** Imagery is from 2025 and the split is random by stand, so the test result is for stands inside the mapped area and year. Leaving a whole county out of training costs about 0.6 pp there; nothing has been tested on another year.
- **Observations are those the scene classification calls clear,** not checked further for haze or cloud edges.
