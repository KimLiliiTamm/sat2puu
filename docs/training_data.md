# National training data guide

This describes the 2025 optical cohort prepared on Rocket. It supplements
[`rocket/README.md`](../rocket/README.md) and
[`docs/national_training.md`](national_training.md), with the file locations and
input conventions needed by the training loader. Training commands, scaler
implementation and GPU test results are in [Training on Rocket](rocket_training.md).

## Status on 1 December 2026

The verified release contains 481,050 stands across 14 tiles, stored in 3,763
shards using 51.179 GiB of array storage. Checks confirmed source array
checksums, feature/mask/date associations and consistency with the frozen split.

The package was sealed and verified using the repository's
[`rocket/dataset.py`](../rocket/dataset.py). The manifest SHA-256 is recorded below:

```text
54e67a6f202e8360322f414cc1fccb2e3c4a9fb0b47bad0ed005c4c559f29fab
```

**The data release is verified.**
Save this checksum with the training configuration or model checkpoint to record
which dataset release was used. The verification result is saved in
`national_release_vB6GKJlB/VERIFIED.json`, alongside the package directory.

Henri's [training guide](rocket_training.md#checks-on-1-december-2026) reports
passed loader, reproducibility and checkpoint/restart tests on this exact release
using three tiles. It also reports an independent check of all 14 packed tiles.
Those are technical test results; the full national training run is the next step.

Completed split roster, usable for read-only loader development:

```text
/gpfs/helios/projects/sat2puu/users/miamelan/prepared/national_split_rWfIfTOH/results/training_roster.parquet
```

Completed optical preparation:

```text
/gpfs/helios/projects/sat2puu/users/miamelan/prepared/optical_sorted_71F22DoN/
```

Verified release:

```text
/gpfs/helios/projects/sat2puu/users/miamelan/prepared/national_release_vB6GKJlB/package/
```

The loader should now use that package's
`provenance/training_roster.parquet`. Its explicit array paths point into the
release. The completed split roster above points to the original packed files.
The role assignments and array values are the same in both locations.

## Selecting stands

Use **both** `eligible == True` and the desired `role`. `fit` means training.
The first technical training test uses eligible `fit` rows only. Normal model
development uses fit and validation; calibration and test remain reserved for
their subsequent evaluation stages.

| Role | Eligible stands |
|---|---:|
| `fit` | 268,341 |
| `validation` | 38,335 |
| `calibration` | 38,334 |
| `test` | 38,334 |
| Total | 383,344 |

The 70/10/10/10 target and seed 42 are the chosen split configuration, not a
ratio mandated by the repository. Whole groups share roles. Ineligible members
can inherit their group's role, so selecting `role` alone admits unwanted rows.
All 481,050 rows remain available for provenance and coverage accounting.

Primary eligibility combines supported stages L/K/V/Y, accepted labels,
optical support, and the absence of Liis/group protection. In this cohort all
stands have at least one usable optical observation. This is coverage evidence,
not a claim that every stand has equally strong seasonal coverage.

- `fit_validation_blocked` protects Liis-held-out stands and connected group
  members from development, as described below.
- `fresh_holdout_blocked` prevents previously used groups from entering the
  fresh national calibration/test sets. Such a flag alone does not prohibit fit
  or validation membership.
- `label_quarantined` identifies 1,650 stands excluded from supervised fitting
  and scoring in this release. Their original records and optical data remain
  preserved.

Do not create a new random split in the loader or use the pilot roster's
all-`unassigned` roles as a fallback now that the national split exists.

## Liis benchmark and protected stands

The Liis-protected data remains in the same packed arrays and final roster.
Select `protected_pool == True` to inspect the protected pool: **18,698 stands**,
consisting of the original 18,696 protected stands plus two connected group
members. Their national `eligible` value is false and their `role` is
`unassigned`. They are outside fit, validation, calibration and test in the
national split above.

This protection covers the recorded Liis holdouts and related area/group
restrictions. It does not exclude all stands from Liis's original training set.

**The protected pool is broader than the official Liis test set.** It must not
be scored wholesale as the Liis benchmark. The exact official benchmark
membership has not yet been assembled as a separate evaluation cohort. Its
source split file is:

```text
/gpfs/helios/projects/sat2puu/data/external/liis/TU_masinope/minu_loputoo_data/raw_inputs/5_split/final_split_clean.gpkg
```

That separate comparison needs its own explicit membership and scoring rules,
including the label-quarantine policy. The national `eligible` flag is for the
national model cohort and should not be repurposed as a Liis benchmark flag.
Defining this benchmark does not require changing the frozen national split or
repacking the arrays, and does not delay the national training-script test.

## Roster and target fields

The Parquet roster supplies `stand_id`, `view_id`, `group_id`, `county`,
`inventory_date`, `imagery_year`, `growth_stage`, `role`, `eligible`,
`target_status`, protection and quarantine flags, and optical locations.

Targets are **fractions in [0,1]**, in this order:

```text
share_MA, share_KS, share_KU, share_LV, share_LM, share_HB, share_OTHER
```

Usable vectors sum to one. Quarantined targets are NaN in Parquet and null in
the package JSONL. Valid targets on otherwise ineligible stands may remain for
provenance: `target_status == "usable"` alone does not grant training eligibility.

Missing growth stage remains null in Parquet. Package JSONL uses the explicit
sentinel `UNRESOLVED` with `growth_stage_available=false` to satisfy the existing
package schema; this does not infer a stage or change eligibility.

## Array locations and shapes

Use `x_path`, `mask_path` and `dates_path` from the selected roster row. These
are absolute paths. In the final package, `x_relpath`, `mask_relpath` and
`dates_relpath` are also available relative to the package root.
`optical_row` is the zero-based stand index within all three corresponding
arrays. Roster order is not a substitute for this index.

| Array | dtype | Shape | Meaning |
|---|---|---|---|
| `x` | float32 | `[N, P, T, 18]` | Prepared optical channels |
| `mask` | bool | `[N, P, T]` | Valid cell/scene observations |
| `dates` | float32 | `[N, T]` | Acquisition day of year |

`N` is at most 128 stands per shard. `P` is the maximum selected cell count in
that shard, at most 128. `T` is the number of chosen scenes in the tile; there
is no global padding to 48 dates. Stand ordering is ascending cell count, with
ties by stand ID, to reduce padding. The mapping retains the source cell order.

Invalid and padded feature positions contain NaN and have `mask=False`. Dates
retain the tile's scene calendar for each stand; a scene is not removed merely
because one stand has no valid observations in it. All chosen scene ranks are
retained, including multiple scenes on the same day. Acquisition IDs, dates,
window and rank are in the tile's `scene_calendar.csv`.

The release layout is:

```text
package/
  contract.json
  roster.jsonl
  manifest.json
  optical/<tile>/shard_NNN_x.npy
  provenance/
    training_roster.parquet
    optical_support/<tile>/shard_NNN_mask.npy
    optical_support/<tile>/shard_NNN_dates.npy
    optical_index.json
    tiles/<tile>/scene_calendar.csv
    split_snapshot/
```

**Use the explicit `mask_path` and `dates_path` columns.** These files are under
`provenance/optical_support/`, separate from the feature files under `optical/`.
All three array types are included in the manifest; their associations,
dimensions and row mappings have been checked.

The Parquet `optical_shard` retains the original shard prefix. Package JSONL
uses the relative feature-file path for `optical_shard` as the package schema
requires. Prefer the explicit Parquet paths for this loader.

## Feature recipe and scaling

The 18 channels follow the repository's order:

1. Four 10 m band means: B02, B03, B04, B08.
2. Six 20 m bands: B05, B06, B07, B8A, B11, B12.
3. Four population standard deviations across the 10 m subpixels, in the same
   B02/B03/B04/B08 order.
4. Four finite-subpixel fractions in that same order.

Reflectance conversion is already applied to the band inputs:
`DN * 0.0001 - 0.1`. Negative valid reflectances are retained. The standard
deviations and finite fractions are derived features; do not apply the DN
conversion to the 18 prepared channels again.

The mask requires SCL 4 or 5 and all 22 underlying DN values to be non-nodata.
Under this strict recipe the four finite-fraction channels are always one on
valid observations. No learned mean/std normalization has been applied.

The training script fits its scaler using only `eligible` fit rows and
`mask=True` observations, saves it with the checkpoint, and applies the same
parameters elsewhere. Handle constant channels without division by zero.
Masked NaNs and padded cells must not enter the statistics or contaminate
model calculations. Copy read-only mapped input data into working arrays before
any in-place normalization.

Arrays are regular-file hard links to the completed preparation snapshot. They
reuse the existing bytes without a second full data copy. Treat both original
and release arrays as read-only: writing through either name changes the same
data and invalidates the release checksum. Training outputs belong elsewhere.

## Grouping scope and training check

The accepted split constraints preserve equal-geometry and recorded historical
links, shared native selected cells, and the measured cross-CRS cell-footprint
links. They replace the earlier draft that grouped every positive current-polygon
overlap. There are no added national 5 km blocks. Historical Liis grid protection
is retained separately.

Shared inputs are co-assignment constraints, not proof of stand identity. The
cross-CRS footprint audit covers the 22 flagged polygon-overlap pairs, not all
national cell-footprint neighbours. Unrecorded historical remappings and spatial
dependence are not resolved by package verification. The private provenance
retains the evidence and limitations used for this split.

The loader and checkpoint checks for this release are documented in
[Training on Rocket](rocket_training.md#checks-on-1-december-2026). Use that guide
for the first national mean48 run and its resource settings. Keep calibration
and test reserved. Repeat relevant technical checks when the loader, input
contract or checkpoint format changes. Run data processing and model tests
within Slurm allocations.

Only code, synthetic tests and format/policy documentation belong in Git.
Private source rows, stand memberships, polygons, labels and array files stay
on Rocket. Save the training-test results with the model run.
