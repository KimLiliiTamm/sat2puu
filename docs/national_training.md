# National dataset and training decisions

17 November 2026. The first deliverable on Rocket is a versioned registry and optical dataset shared by every model. The working scale is 400–500k stands. Use the team's existing county tables, native cell plans and scene-quality files on GPFS as the starting point. Count the stands that actually pass source, geometry and optical checks when publishing a dataset version. The packaging instructions are in the [Rocket guide](../rocket/README.md).

## Status on 24 November 2026

| Topic | State |
|---|---|
| Stands and labels | 481,050 stands with cells are in `data/reference/` on Rocket. Labels sum all first-layer records. Development stage is not in the tables yet. |
| Satellite data | All 599 chosen scenes are downloaded and their cell values extracted to `data/raw/cells/`. Format and checks are in the [Rocket guide](../rocket/README.md#raw-cell-files). |
| Young stands | **Decided 24 November: stage N is left out of primary training.** The stands stay in the dataset with their stage. |
| Dates per stand | Working default: every chosen scene is its own date and training uses all valid observations. One matched run compares this with one date per window. See [Dates per stand](#dates-per-stand). |
| Model | Working default: mean48 first, width 96 as the challenger, 4–8 ensemble members before more. |
| Outer split | Open. This document says random by physical stand group. The county tables carry a county `fold` and an `in_test_cells` flag for stands that intersect the 5 km cells of `data/reference/test_cells.csv`. Settle which one defines the roles before they are assigned. |
| Not built in the 24 November snapshot | The roster and registry package, physical groups and roles, the per-stand optical release, the CUDA loader and the training job. |
| Update 1 December | Mia's verified release (`national_release_vB6GKJlB`) retains all 481,050 stands; 383,344 eligible stands have a frozen 70/10/10/10 national split, seed 42. The ratio is a project choice, not a prescribed repository default. See the [national training data guide](training_data.md) for paths, grouping scope, protection flags and counts. The CUDA loader and training job passed loader, reproducibility and restart checks on that release; see [Training on Rocket](rocket_training.md). The first real run comes next. |

## Who gets a composition label?

Use stands with at least 0.25 ha and an inventory in 2022–2025. The proposed national default follows the existing Rocket tables: projected polygon area (`area_ha`) ≥0.25 and both calendar endpoints included (1 January 2022 through 31 December 2025). Preserve the separate registry-reported area (`pindala`) as well. The earlier 1,500-stand audit sampled by registry area and began on 2 January 2022.

On 17 November the 15 Rocket county GeoPackages held 549,336 distinct IDs with seven composition columns. Measured area admits 481,053; the registry area threshold would admit 481,664. The cell-planning summary retains 481,050 and the SCL-based scene summary counts 480,231 with at least 12 qualifying windows when both scene ranks are considered. These are source and planning counts. The current [data guide](training_data.md) gives the eligible counts after raw-label, optical and group/role checks.

For the December release, the full register audit found 479,400 stands with first-layer raw total 100 and matching saved shares, inventory date and reported area. All observed species codes were checked against the official codebook. The quarantine ledger contains 1,650 stands: 313 with raw total 200, 1,321 absent from the current register, and 16 without a current first layer. Quarantined targets are null in the release and excluded from supervised fitting and scoring; original records and optical data are retained. Current absence alone does not establish that a historical label is wrong.

The independent raw-record comparison matched the existing Rocket shares on all 1,335 valid sampled vectors, including 65 that distinguish the full-record result from keeping the largest five. Two sampled stands (11979657, 11979728) have first-layer coefficients summing to 200 because every record appears twice in the register. The Rocket tables divide by the sum, so their shares are the correct halved values, but the raw sum is not stored. Quarantine such cases when preparing the release. In the 1,500-stand sample this was 2 of the 1,337 stands with a first layer. A test on all 9,484 Hiiu stands found 10 more, all registered on 10 November 2025. A further 34 IDs had two parent rows in the register pull of 13 November. On 30 November each had one row again, and its Rocket shares and polygon area matched the register, so they need no exclusion. The ID lists, that recheck and a script that runs the same check on any set of stands are in `/gpfs/helios/projects/sat2puu/users/osvaldni/quarantine_ids_2026-11-30/`. Other source anomalies may still be present: the Hiiu test also found 38 stands that are no longer in the public register. The shared tables' `purity` stores the maximum across all seven groups, while the NN's auxiliary target uses the maximum across the six named groups. The reference `clearcut_flag` is null throughout this snapshot, so any disturbance filter needs its own evidence.

- Sum **all** first-layer species coefficients for one physical stand and inventory, retaining the raw records, species codes, record IDs and versions. A complete layer totals 100%. Map to MA, KS, KU, LV, LM, HB and OTHER after summing. Distinct source records for the same species can represent real cohorts. Ambiguous parents, duplicate source identities and incomplete or contradictory totals require an explicit exclusion reason.
- A single species with a documented 100% share gives a valid one-species vector. The species name alone supplies no percentage. The source adapter consumes integer WFS percentages and returns all seven percentages, or an absent-layer result. A record from another source claiming 100% needs a matching stand, inventory, layer and explicit coefficient. [Registry target implementation](../sat2puu/registry_targets.py)
- Keep the five-largest-record recipe for the historical SR2 comparison. Both methods used it there. In 151 of the 1,696 test stands those five records omit some mass. Among 21,414 added training stands, 1,386 labels change when reconstructed using all records. The national rule above is the agreed replacement.

## Young stands

**Decided 24 November 2026: young stands (stage N) are left out of the primary model's training.** They stay in the prepared dataset with their stage, so the same release can report N separately and support a matched experiment later.

The stage is not in the Rocket county tables, and the roster needs it before roles are assigned. The public `metsaregister:eraldis` layer has an `arengukl_kood` field. `scripts/00_labels.py` downloads that layer and does not keep the field.

N is a young stand (*noorendik*), S is a regenerating area (*selguseta ala*) and A is open land (*lage ala*). The inventory rule for a first-layer composition share uses the fraction of trees by count in a young stand and generally uses the fraction of standing volume in later stages. Both can be valid inventory targets. They differ scientifically even if both are expressed in percent. Record the stage as metadata; using it as a predictor would require it to be available at inference. [Inventory instructions, §12(2)](https://www.riigiteataja.ee/akt/131052024011) · [Stage definitions](https://www.riigiteataja.ee/aktilisa/1130/7202/3033/KKM_16012009_m2_Lisa3.pdf)

The Rocket county tables omit development stage. The initial archive-only match of their 481,050 stands by ID, inventory date, county and reported area identified 80,556 young stands (16.75%), 398,669 later-stage stands and 112 open areas, with 1,713 unresolved. These were preliminary counts before the live follow-up and raw-target/optical quality checks.

The follow-up resolved 1,683 more stages. The December roster contains 400,097 confirmed later-stage stands (L/K/V/Y), 80,807 N, 116 A and 30 unresolved. The primary model uses confirmed L/K/V/Y only; N, A and unresolved rows remain in the prepared dataset but are ineligible for primary fitting and scoring. Stage sources are retained. Label, optical and protection checks subsequently reduce the national eligible cohort to 383,344; see the [data guide](training_data.md).

| Historical held cohort | Young N | Later L/K/V/Y | What the metric measures |
|---|---:|---:|---|
| Single 30k NN, 1,696 SR2 stands | 29.69 pp on 294 | 19.38 pp on 1,380 | Equal-stand mean composition half-L1 |
| Same NN and cohort | 72.45% | 81.38% | Largest predicted share versus official dominant species |
| Old ensemble, 614 paired EXP038 pure stands | 82/89 correct | 447/462 correct | Dedicated dominant head |
| Supplied EXP038, same 614 stands | 76/89 correct | 416/462 correct | Liis's dedicated classifier |

The first two rows include another 22 held stands with unmatched stage in the overall results. The latter two include 59 S stands and four A stands. On S alone the correct counts were 27/59 for the NN and 36/59 for EXP038. These historical pure cohorts use EXP038's own eligibility rules. The region, stage, target mixtures and sample sizes affect comparisons.

With N left out of training, the later-stage result is primary and an N result is a separate number from outside the training domain. For a registry-composition product, report overall error and separate N and later-stage errors. For a product evaluating standing-volume shares specifically, make the later-stage result primary. To test whether including N changes predictions for older stands, train two otherwise matched models on the same later-stage training data, adding the N training rows to one fit, and evaluate both on the same reserved validation groups. Deleting N from an existing score only changes the denominator.

## Dates per stand

The 2025 calendar has 24 ten-day windows from 15 March to 9 November. For each tile and window `scripts/01_scenes.py` chose a rank 1 scene (the most stands with at least half of their cells clear by SCL) and a rank 2 scene (the most additional clear stands). The raw cell files hold both scenes for every cell, so the policy is chosen when the release is packed or loaded.

| Policy | Median per stand | Stands with fewer than 12 |
|---|---:|---:|
| Rank 1 only | 16 dates | 14,186 (2.95%) |
| One date per window, rank 2 where rank 1 is not usable | 18 windows | 819 (0.17%) |
| All usable dates of both ranks | 27 dates | 32 (0.01%) |

These numbers come from the SCL planning tables over all 481,050 stands, counting a date when at least half of the stand's cells are clear. Autumn is the thinnest season: of the seven windows from 1 September the median stand has four. The earlier models saw at most 17 dates.

Working default: the optical release keeps every chosen scene as its own date with per-cell masks, and training uses all valid observations. Rank 2 scenes are the cloudier ones, so compare this once against one date per window on the same groups and seed before training the ensemble.

## First national training decisions

1. Stage and verify a complete optical release on shared storage. Count observations that have usable spectral values, masks and dates. Candidate scenes and cloud masks support acquisition planning. Keep each physical stand and its histories together across train, validation, calibration and test. The primary outer split is random by this group. Once the dataset is ready, run one representative shard through a streaming CUDA loader and training checkpoint. Verify that restarting restores the model, optimizer and training position. Measure throughput and peak memory on the allocated hardware. The historical local trainer used MPS, a 49-cell cap and inputs with at most 17 dates. Exercise the intended 128-cell cap and versioned national calendar explicitly.
2. Start with **mean48**, the existing dated mean-pooling model with 48 hidden features (12,207 active parameters). Its width is independent of the agreed maximum of 128 physical 20 m cells per stand. The old paired 13-region study found mean66's equal-region composition error changed from 24.47 to 24.78 pp at seed 42 and from 24.63 to 24.43 pp at seed 137. Its dominant macro-F1 was lower at both seeds. Those fits used approximately 33–34k stands each.
3. Scale provides a reason to retest capacity. One proposed challenger is width 96 (42,831 active parameters). Compare it to 48 on the same national training and validation groups, with the same folds, seed, preprocessing and input budget. Compare validation composition error, dominant macro-F1, false high-purity calls on mixed stands, subgroup results and measured GPU-hours. Confirm a worthwhile gain with a second matched seed before paying for the full ensemble. The width choice can be made with the final test still reserved.
4. Train **4–8 ensemble members first** and measure their incremental value on validation before expanding toward 30. The previous model bank gained 0.20 pp in pure dominant accuracy and 0.084 pp in composition half-L1 going from eight to 26 members. The national data can yield a different curve. If all 15 county-withheld folds are wanted for out-of-fold reporting, that determines fold coverage independently of the deployment ensemble size. Fit calibration to the exact ensemble selected for deployment.
