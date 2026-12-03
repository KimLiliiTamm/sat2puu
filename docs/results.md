# Final results

The final run took place on 2 December 2026 (Henri): the four networks trained within an hour on A100-40g cards (job 4206123) and one evaluation job of nine minutes followed (job 4206124). It kept to the protocol written the day before, [final evaluation](final_evaluation.md). Every number on this page is from that run's `final_metrics.json` unless another source is named.

The reserved stands have now been read, once. No further choice may be made on the test stands, the benchmark, the held-out squares or the young stands.

"Share error" is half the summed absolute difference between predicted and register shares, in percentage points (pp), averaged over stands. It measures agreement with the forest register, whose shares are inventory estimates up to three years older than the imagery.

## The test

46,828 stands that none of the four networks trained on.

| Model | Share error | Dominant species correct | False-pure in strict-mixed stands |
|---|---:|---:|---:|
| **Four networks averaged, corrected** | **14.52 pp** | 87.6 % | 1.89 % |
| Four networks averaged, uncorrected | 14.91 pp | 87.6 % | 1.82 % |
| One network (seed 42) with its own correction | 14.84 pp | 87.3 % | 1.99 % |
| XGBoost, our own, corrected | 19.93 pp | 81.3 % | 3.06 % |
| XGBoost, Liis's recipe (Sentinel-2 part), corrected | 22.75 pp | 79.5 % | 3.52 % |
| Fit-set average composition for every stand | 56.92 pp | 33.9 % | 0.00 % |

<img src="../figures/out/models_headline.png" width="680" alt="Test share error of the five models">

- **Interval.** The 95 % bootstrap interval of the headline figure over 1,948 squares of 5 km is 14.34–14.71 pp.
- **Lead over the baselines,** paired by stand: 5.41 pp over our own XGBoost (5.29–5.54) and 8.23 pp over Liis's recipe (8.08–8.37). Her recipe is here without its lidar-height and soil features, so this is not a comparison with her thesis model.
- **Four networks against one:** averaging gains 0.32 pp (0.29–0.34). Alone and uncorrected the four score 15.12–15.18 pp.
- **By area** the corrected error is 12.13 pp: small stands are the hardest and weigh less.
- **The validation gate passed:** ensemble 14.81 pp (limit 15.0), worst member 15.09 (limit 15.3).

"Dominant species correct" uses the largest predicted share, on stands with a unique largest register share. "False-pure" counts the stands whose largest register share is below 0.6 (11,604 test stands) but where one named species is predicted at 0.8 or more.

### Against the forecast

The forecast was written before any of these stands was read.

| | Forecast, uncorrected / corrected | Result |
|---|---:|---:|
| Test stands | about 14.8 / 14.5 | 14.91 / 14.52 |
| Of these, the 38,334 stands no earlier work used | about 15.4 / 15.1 | 15.50 / 15.10 |
| Of these, the 8,494 earlier-used stands | about 12.3 / 12.0 | 12.23 / 11.89 |

### The correction

Fitted once on the 38,334 calibration stands and frozen before the test was read. Penalty 1 was fixed as the primary one beforehand.

| Penalty | Share error | False-pure |
|---|---:|---:|
| Uncorrected | 14.91 | 1.82 % |
| 0 | 14.40 | 2.90 % |
| 0.5 | 14.45 | 2.22 % |
| **1 (primary)** | 14.52 | 1.89 % |
| 2 | 14.69 | 1.45 % |

At penalty 1 the correction takes 0.39 pp off and leaves false-pure calls where they were (211 stands before, 219 after).

### By species

The corrected ensemble on the test stands.

| Species | RMSE, pp | Bias, pp | R² |
|---|---:|---:|---:|
| Pine | 9.07 | −0.15 | 0.94 |
| Spruce | 10.84 | +0.35 | 0.85 |
| Birch | 12.53 | +0.87 | 0.84 |
| Aspen | 6.87 | −0.34 | 0.81 |
| Black alder | 5.71 | −0.21 | 0.82 |
| Grey alder | 8.67 | −0.18 | 0.84 |
| Other | 5.08 | −0.35 | 0.64 |

## Where the error is

Corrected ensemble, test stands, mean share error in pp.

| Development stage | Inventory 2022 | 2023 | 2024 | 2025 | All years |
|---|---:|---:|---:|---:|---:|
| Pole (L) | 15.53 | 14.79 | 15.15 | 15.26 | 15.18 |
| Middle-aged (K) | 12.83 | 12.47 | 12.58 | 12.04 | 12.46 |
| Maturing (V) | 15.53 | 14.35 | 14.64 | 12.73 | 14.26 |
| Mature (Y) | 18.85 | 17.50 | 16.20 | 15.02 | 16.88 |
| All stages | 15.69 | 14.71 | 14.39 | 13.47 | 14.52 |

Mature stands with an old register entry fit worst. An older entry has had more seasons of cutting, storms and growth before the 2025 images, so part of that gap is the register being out of date.

| Stand size, cells of 20 m | Stands | Share error |
|---|---:|---:|
| 1–5 | 218 | 20.67 |
| 6–10 | 7,155 | 18.96 |
| 11–25 | 17,530 | 15.74 |
| 26–60 | 14,810 | 12.83 |
| 61–127 | 5,859 | 10.71 |
| 128 (the cap) | 1,256 | 8.98 |

| Largest register share | Stands | Share error |
|---|---:|---:|
| below 0.4 | 1,266 | 21.01 |
| 0.4–0.6 | 10,338 | 18.83 |
| 0.6–0.8 | 14,141 | 16.47 |
| 0.8 and above | 21,083 | 10.71 |

No county stands out: the county means run from 13.35 pp (Saare) to 15.59 pp (Rapla).

<img src="../figures/out/map_error_and_confidence.png" width="760" alt="Mean share error and mean expected error per 10 km square">

## The expected error of a stand

An estimate fitted on the calibration stands from the networks' own outputs. On the test stands it ranks the actual error with a Spearman correlation of 0.71 and holds in every tenth: the most confident tenth expects 2.5 pp and has 2.4, the least confident expects 32.8 and has 33.2. The most confident quarter of the stands has a mean error of 4.95 pp, the most confident half 8.02 pp.

The demo's three levels (computed from the stored predictions, `figures/out/captions.json`): high, expected error below 10 pp, is 32 % of the test stands with a mean error of 5.9 pp; medium, 10–20 pp, is 48 % with 14.6 pp; low, above 20 pp, is 20 % with 27.9 pp.

<img src="../figures/out/confidence_curves.png" width="680" alt="Share error of the test stands by confidence level">

## The other held-out sets

Each was scored once, after the test. None was used for any choice. Share error in pp; the interval is over 5 km squares.

| Set | Stands | Four networks, uncorrected | Corrected | XGBoost, our own, corrected | Liis's recipe, corrected |
|---|---:|---:|---:|---:|---:|
| Held-out 5 km squares | 15,406 | 15.85 | 15.43 (14.92–15.95) | 21.71 | 24.54 |
| Benchmark, all stands in the roster | 1,655 | 17.85 | 17.46 (15.93–19.29) | 22.97 | 25.96 |
| Young stands | 15,000 | 30.33 | 29.88 (29.49–30.26) | 34.97 | 37.25 |

- **Held-out squares:** whole squares that no network saw, 209 of them. Leaving out the neighbourhood costs about one pp against the test.
- **Benchmark:** the primary benchmark figure is on the 1,364 later-stage stands with a usable label: 15.05 pp uncorrected, 14.69 corrected (13.46–16.05); the two XGBoosts score 20.51 and 24.99 uncorrected there. These numbers are not comparable with the 26.33 and 21.24 pp of the [earlier comparison](benchmark.md), which used other labels.
- **Young stands:** a stage the networks never trained on. The error doubles, the dominant species is right for 67.7 % and false-pure calls rise to 7.99 %.

<img src="../figures/out/held_out_sets.png" width="680" alt="The network against XGBoost on the held-out sets">

For reference, the two sets that were used: validation 14.81 pp uncorrected and 14.42 corrected, calibration 15.40 and 14.99.

## Measured after the run

- **Other years.** On 17 random test stands the 2025-trained model scores 13.2 pp with the 2025 imagery and 21.9, 25.6 and 20.9 pp with the imagery of 2023, 2024 and 2026. Its expected error stays at 14.4–15.7 pp there, so it does not notice. 17 stands give the size of the effect and no more, but the model as trained is for 2025 imagery only. Data in `figures/data/year_transfer/`.
- **Published work.** We found no study that tests the way we do, on held-out stands of the same register that supplied the training labels. Studies that test against field plots, which is harder, report for example an overall share RMSE of 19 pp over nine classes in Wallonia ([Bolyn et al. 2022](https://doi.org/10.1016/j.rse.2022.113205)) and 75.5 % dominant-species accuracy on all German inventory plots, 87.1 % on pure ones ([Blickensdörfer et al. 2024](https://doi.org/10.1016/j.rse.2024.114069)). Our numbers are agreement with the register and should be reported as that.

## What the numbers do not say

The limits written down before the run stand: [final evaluation, the last section](final_evaluation.md#what-the-numbers-do-not-say). In short, the result is for stands of at least 0.25 ha in the pole to mature stages with an inventory in 2022–2025, seen in 2025 imagery, and it is agreement with register estimates.

## Where things are

- **On Rocket:** `/gpfs/helios/projects/sat2puu/runs/ensemble_2026-12_w384/final/` holds `final_metrics.json`, the frozen `calibration.json`, the expected-error model and, per stand set, `predictions.npz` with every network's and the ensemble's shares.
- **The model:** the four networks (17 MB), the correction and the report are in the Release `demo-model-2026-12-02`; `python -m demo.setup_data --download` fetches them.
- **Charts:** 36 pictures of these results in [`figures/`](../figures/README.md).
- **Map demo:** [`demo/`](../demo/README.md), online at https://sat2puu.osvald.nigola.net.
