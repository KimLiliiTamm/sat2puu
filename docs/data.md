# Data

## Versioned demo

The Release `data-demo-2026-10-20` contains a 26.6 MB ZIP, about 171 MB extracted.
`demo_data.json` pins its archive and all 296 member hashes. The setup tool verifies
both, installs only missing matching files, and refuses to overwrite different data.

It contains 1,400 known development stands, 1,624 year views (2025 plus 224 same-stand
2024 views), masks, actual dates, native examples and the geometry-audit counts.
Unknown/calibration/final labels, partner archives and trained models are excluded.
This is selected, already seen development geography, not a representative fresh test.

The 2025 optical tensor has axes `(stand-year, 49 cells, 18 dates, 18 channels)`.
Cells are scattered samples, not a 7×7 image. Ten channels are reflectance; eight
summarize native-10m variation/support. Missing observations have masks.
The cached model inputs have no January, February or December observations.

Sources: [Copernicus Sentinel-2](https://sentiwiki.copernicus.eu/web/s2-mission),
[Earth Search](https://element84.com/earth-search/), and the
[Estonian Forest Register](https://keskkonnaportaal.ee/et/avaandmed/metsaregistri-andmestikud).
Reference work: [Liis Lille / TreeSpecies](https://github.com/LiisL/TreeSpecies).
Source/query/grid/hash metadata accompany the raw acquisition example.

## Acquisition and preprocessing

Notebook 05 shows WFS geometry and first-layer species joined by stand ID, STAC
scene search, small native COG window reads, per-asset scale/offset/NoData, cell-center
membership, SCL quality and transparent 2×2 aggregation. COG compressed transport
bytes were not measured; retained array size is not download traffic.

Both fixed first-calendar raw dates in the tiny example are cloudy: 0/23 centers
accepted. Keep this missingness. Later cached June/November examples contain usable
observations. The new registry query is not substituted into the frozen baseline labels.
The teaching strict-2×2 arithmetic is not an exact reconstruction of every production
missing-subpixel rule. Full national acquisition/batching is not implemented here.

## Geometry audit

Notebook 04 uses the retained counts for 38,641 selected development stands. Full
20 m footprint inclusion excludes 43.81% of center-eligible cells and leaves 1,782
stands without cells; center inclusion geometrically recovers those stands.
These are geometry counts, not measured optical coverage or accuracy improvements.
Boundary purity and quality remain separate from membership.

## Rocket

Prepare versioned dataset shards once and reuse them from shared GPFS across jobs.
Search scenes by region/time and coalesce overlapping COG reads. Node-local staging
is useful only after measuring IO. The shared project path is
`/gpfs/helios/projects/sat2puu`. The [Rocket guide](../rocket/README.md) lists what is
there and the format of the raw cell files.
