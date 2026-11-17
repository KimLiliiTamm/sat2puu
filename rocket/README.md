# Preparing the national dataset on Rocket

The first deliverable is a versioned dataset that independent model runs can read from shared storage. The CPU-only [package tool](dataset.py) seals a private roster and its artifacts, then rechecks the package at its destination. It can be run on a workstation with the same Python standard library. National signal extraction, tensor decoding, CUDA training and restart are subsequent steps.

## Start with the project data

The team's Rocket project is `/gpfs/helios/projects/sat2puu`. Its `data/reference/` already holds county stand polygons and tables, tile cell tables, cell counts, scene-quality tables, `chosen.parquet` and `availability_summary.csv`. Raw SCL assets are in `data/raw/scl/`. Reuse the existing snapshot and polygon-to-cell work. Record the actual source filenames, versions, hashes, CRS and filter settings in the private release provenance. An available SCL window still needs an accepted finite spectral observation before it qualifies as optical support.

The [national training decisions](../docs/national_training.md) record the measured roster counts, label cross-checks and pending young-stand training choice. To reconstruct a label from a complete group of raw WFS elements, use `first_layer_percentages(stand_id, features, known_species=codebook)` from [registry_targets.py](../sat2puu/registry_targets.py). The result is a dictionary in percent. In the roster store `[percent[s] / 100 for s in species_order]`. An absent layer or a quarantined group has null shares.

From the repository checkout on Rocket, inspect the existing shared reference inventory first:

```bash
python3 rocket/check_reference.py /gpfs/helios/projects/sat2puu/data/reference
```

1. Build the roster for the 2025 imagery cohort from inventory dates **2022-01-01 to 2025-12-31 inclusive** and **projected polygon area ≥0.25 ha**. Retain registry area, inventory and registration dates, county, growth stage and imagery year. Count missing geometry, conflicting parents and other exclusions in a separate ledger, including rows that cannot enter the roster. Keep join keys, raw sources and the ledger on project storage.
2. Construct physical groups before splitting. Link every history of a stand, equal physical polygons under different IDs, and documented aliases or version/lineage relationships. Use a canonical projected geometry representation, check geometric equality, and resolve disputed remappings. Use connected components of these links as group IDs. Preserve grouping version, link evidence and geometry keys. A hash of the stand ID alone misses physical duplicates. Assign whole groups randomly to roles, keeping previously used groups out of fresh outer calibration/test. Freeze split membership before model selection. During source preparation `unassigned` is a valid role.
3. Derive labels from **all** valid first-layer records. Keep source row IDs, raw species codes, layers, coefficients, raw sum and snapshot. Distinct elements can repeat a species. Aggregate their coefficients to MA, KS, KU, LV, LM, HB and OTHER in this order. Use raw totals of 100 for complete percentage records. Quarantine contradictions or incomplete sums. For genuinely single-species cases, retain the explicit, authoritative evidence of a 100% composition before encoding one-hot. A leading-species code alone gives no percentage. An unavailable label has null shares. OTHER covers other trees. The auxiliary named-pure label uses ≥80% in one of the six named groups.
4. Retain growth stage independently of label availability. Report N separately while its inclusion in primary training is decided. Preserve S/A and missing or unsupported cases for coverage accounting. Maintain the documented stage/domain decision separately from the coefficient rules. Track disturbance, inventory-to-image lag and coverage by county, stage and size.
5. Produce the registry package first. For a separate optical version, use actual scene dates and a maximum of 128 physical 20 m cell centers inside or on each polygon. Keep all eligible cells up to the cap and a spatially spread selection above it. Preserve cell and acquisition identifiers, the 18-channel recipe, QA/masks and reasons for absent support. Record and version the date-selection/calendar policy. Store observations in bounded shards for streaming. Keep the old cap49 results reproducible under their existing contract.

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
