# Metsaregister WFS check

What the public Estonian forest register WFS gives sat2puu, tested on 2026-10-28.

- Endpoint: https://gsavalik.envir.ee/geoserver/metsaregister/wfs (GeoServer, WFS 2.0.0)
- License: CC BY 4.0, no fees, no API key
- Test area: bbox 685000,6460000,695000,6470000 (EPSG:3301)

## Findings

- All needed layers exist: `eraldis` (stands), `eraldis_element` (species per storey), `kl_puuliik` (species codes), `teatis` (felling notices).
- Size: 1,770,344 stands, 6,810,640 stand elements, 30 species codes, 152,877 felling notices. 6,016 stands in the test area.
- Stand fields: `id` (stand id), `shape` (MultiPolygon, EPSG:3301), `invent_kp` (inventory date), `registreerimise_kp` (registration time), `peapuuliik_kood` (main species).
- Element fields: `eraldis_id` (= `eraldis.id`), `rinne_kood` (storey), `puuliik_kood` (species), `osakaal` (share, integer percent).
- `osakaal` sums to 100 within each storey (96 of 96 storey groups in 50 stands), not across the stand. Storey codes seen: `1`, `2`, `Y`, `J`, `A`, `-`. `A` rows can have no `osakaal`.
- Formats: GeoJSON, CSV, GeoPackage and zipped Shapefile all work.
- Spatial: bbox in EPSG:3301 and CQL `INTERSECTS` return the same stands. `srsName=EPSG:4326` returns lon/lat order.
- Time: `invent_kp` ranges 1998 to 2026 in the test area; 3,286 of 6,016 stands inventoried in 2020 or later. The register changes continuously, so snapshot downloads rather than query live for training data.
- Paging: `startIndex` with `sortBy` works, no duplicates across pages. CountDefault is 1,000,000.
- Rate limits: no rate-limit headers (only `X-Control-flow-delay-ms: 0`), no errors at 8 concurrent requests. A heavier load test was not run.

## What was checked

| Check | Verifies |
|---|---|
| capabilities | needed layers present, output formats, CountDefault, paging support |
| schema | fields of the four layers; id, date, species, proportion and storey fields |
| counts | features per layer, stands in the test area |
| formats | 5-stand sample as GeoJSON, CSV, GeoPackage, Shapefile |
| join | `eraldis.id` to `eraldis_element.eraldis_id`; `osakaal` sums to 100 per storey |
| classifiers | `kl_puuliik` species codes |
| spatial | bbox in EPSG:3301, EPSG:4326 axis order, CQL `INTERSECTS` gives the same count |
| temporal | date fields, inventory year distribution, a date filter |
| paging | 3 sorted pages of 100, no duplicates |
| rate_limits | rate-limit headers, sequential and 8-worker concurrent bursts |
| felling_notices | sample of `teatis` in the test area |
