"""Build the stand label table from the Estonian Metsaregister WFS, one county at a time.

For each county: download stands (metsaregister:eraldis) in the county bbox, apply
filters a to d while counting stands after each step, fetch first-storey species
rows (metsaregister:eraldis_element) and turn them into 7 class shares.

    a  centroid inside the EHAK county polygon
    b  invent_kp year 2022 to 2025
    c  valid geometry: non-empty, area > 0; invalid polygons are repaired with make_valid
    d  at least one first-storey row (rinne_kood '1') with a species and osakaal > 0

No stand size filter here; that happens in a later script. Run from the repository root:

    uv run --no-sync python scripts/00_labels.py --county all
    uv run --no-sync python scripts/00_labels.py --county Rapla --out data/labels_test
"""

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import shapely
from requests.adapters import HTTPAdapter
from shapely.geometry import box, shape
from urllib3.util.retry import Retry

# Same endpoints, layers and request settings as scripts/feasibility_check.py.
WFS = "https://gsavalik.envir.ee/geoserver/metsaregister/wfs"
COUNTY_WFS = "https://gsavalik.envir.ee/geoserver/baasandmed/wfs"  # EHAK county boundaries
PAGE_SIZE = 10_000
IDS_PER_REQUEST = 400  # keeps GET URLs below server header limits
YEARS = (2022, 2025)

MODEL_FILE = Path("sat2puu/model.py")
TEST_CELLS = Path("data/reference/test_cells.csv")
GRID = 5000  # test cells: gx = floor(x / 5000), gy = floor(y / 5000) in EPSG:3301

http = requests.Session()
http.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=5, status_forcelist=[502, 503, 504],
                                                     allowed_methods=None)))


def read_species():
    """SPECIES tuple from sat2puu/model.py, read from the source so torch is not needed."""
    for node in ast.parse(MODEL_FILE.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "SPECIES" for t in node.targets):
            return tuple(ast.literal_eval(node.value))
    raise ValueError(f"SPECIES not found in {MODEL_FILE}")


SPECIES = read_species()  # ("MA", "KS", "KU", "LV", "LM", "HB", "OTHER")
OTHER = SPECIES[-1]
SHARES = [f"share_{s}" for s in SPECIES]


def wfs_get(url, params, timeout=300):
    base = {"service": "WFS", "version": "2.0.0", "request": "GetFeature"}
    response = http.get(url, params={**base, **params}, timeout=timeout)
    response.raise_for_status()
    if "ExceptionReport" in response.text[:2000]:
        raise RuntimeError(response.text[:500])
    return response


def load_counties():
    """All 15 EHAK counties in EPSG:3301, short name ('Rapla') as index, sorted by name."""
    features = wfs_get(COUNTY_WFS, {"typeNames": "baasandmed:ehak_maakond", "srsName": "EPSG:3301",
                                    "outputFormat": "application/json"}).json()["features"]
    names = [f["properties"]["nimi"].removesuffix(" maakond") for f in features]
    counties = gpd.GeoDataFrame({"county": names}, geometry=[shape(f["geometry"]) for f in features], crs=3301)
    counties = counties.sort_values("county").set_index("county")
    assert len(counties) == 15, f"expected 15 counties, got {len(counties)}"
    counties["fold"] = range(len(counties))
    return counties


def slug(county):
    """ASCII file name part, e.g. 'Lääne-Viru' -> 'laane-viru'."""
    return county.lower().translate(str.maketrans("äöõü", "aoou"))


def fetch_stands(bounds, workers):
    x0, y0, x1, y1 = bounds
    base = {"typeNames": "metsaregister:eraldis", "srsName": "EPSG:3301",
            "CQL_FILTER": f"BBOX(shape,{x0},{y0},{x1},{y1},'EPSG:3301')"}
    hits_text = wfs_get(WFS, {**base, "resultType": "hits"}).text
    matched = int(hits_text.split('numberMatched="')[1].split('"')[0])
    print(f"  {matched:,} stands in the county bbox, {(matched - 1) // PAGE_SIZE + 1} pages")

    def page(start):
        features = wfs_get(WFS, {**base, "outputFormat": "application/json", "sortBy": "id",
                                 "count": PAGE_SIZE, "startIndex": start}).json()["features"]
        return gpd.GeoDataFrame.from_features(features, crs=3301)

    with ThreadPoolExecutor(workers) as pool:
        pages = list(pool.map(page, range(0, matched, PAGE_SIZE)))
    stands = pd.concat(pages, ignore_index=True).drop_duplicates("id")
    return gpd.GeoDataFrame(stands, geometry="geometry", crs=3301)


def fetch_elements(ids, workers):
    def batch(chunk):
        params = {"typeNames": "metsaregister:eraldis_element", "outputFormat": "application/json",
                  "CQL_FILTER": f"eraldis_id IN ({','.join(str(i) for i in chunk)})"}
        return pd.DataFrame([f["properties"] for f in wfs_get(WFS, params).json()["features"]])

    chunks = [ids[i:i + IDS_PER_REQUEST] for i in range(0, len(ids), IDS_PER_REQUEST)]
    with ThreadPoolExecutor(workers) as pool:
        return pd.concat(list(pool.map(batch, chunks)), ignore_index=True)


def count_row(step, stands):
    owner = stands["omandivorm_kood"].fillna("missing").value_counts()
    return {"step": step, "total": len(stands), **{f"owner_{k}": int(v) for k, v in owner.items()}}


def compositions(elements):
    """First-storey shares per stand: sum osakaal per class, normalise to 1."""
    rows = elements[(elements["rinne_kood"].astype(str) == "1") & elements["puuliik_kood"].notna()
                    & (elements["osakaal"].fillna(0) > 0)].copy()
    rows["cls"] = rows["puuliik_kood"].where(rows["puuliik_kood"].isin(SPECIES[:-1]), OTHER)
    table = rows.pivot_table(index="eraldis_id", columns="cls", values="osakaal", aggfunc="sum", fill_value=0)
    table = table.reindex(columns=list(SPECIES), fill_value=0).astype(float)
    shares = table.div(table.sum(axis=1), axis=0)
    shares.columns = SHARES
    shares.index = shares.index.astype("int64")
    return shares


def build_county(county, counties, cells, out, workers):
    print(f"\n== {county} (fold {counties.loc[county, 'fold']})")
    polygon = counties.loc[county, "geometry"]
    stands = fetch_stands(polygon.bounds, workers)
    stands["id"] = stands["id"].astype("int64")
    steps = [count_row("bbox", stands)]

    stands = stands[stands.geometry.centroid.within(polygon)]
    steps.append(count_row("a_centroid_in_county", stands))

    year = pd.to_numeric(stands["invent_kp"].astype(str).str[:4], errors="coerce")
    stands = stands[year.between(*YEARS)].copy()
    steps.append(count_row("b_invent_2022_2025", stands))

    invalid = ~stands.geometry.is_valid
    stands.loc[invalid, "geometry"] = shapely.make_valid(stands.geometry[invalid].values,
                                                         method="structure", keep_collapsed=False)
    stands = stands[~stands.geometry.is_empty & stands.geometry.notna() & (stands.geometry.area > 0)]
    print(f"  repaired {int(invalid.sum())} invalid geometries")
    steps.append(count_row("c_valid_geometry", stands))

    elements = fetch_elements(stands["id"].tolist(), workers)
    print(f"  {len(elements):,} element rows")
    shares = compositions(elements)
    stands = stands[stands["id"].isin(shares.index)]
    steps.append(count_row("d_first_storey_composition", stands))

    labels = stands.join(shares, on="id")
    values = labels[SHARES].to_numpy()
    assert labels["id"].is_unique, "stand_id not unique"
    assert np.isfinite(values).all(), "stand kept without a first-storey composition"
    assert np.allclose(values.sum(axis=1), 1, atol=1e-6), "shares do not sum to 1"

    in_test = gpd.sjoin(labels[["geometry"]], cells, predicate="intersects").index.unique()
    labels = gpd.GeoDataFrame({
        "stand_id": labels["id"],
        "county": county,
        "fold": int(counties.loc[county, "fold"]),
        "area_ha": labels.geometry.area / 10_000,
        "pindala": labels["pindala"],  # register's own area in ha, kept for comparison, not filtered on
        "invent_kp": pd.to_datetime(labels["invent_kp"].astype(str).str[:10]),
        "omandivorm_kood": labels["omandivorm_kood"],
        "in_test_cells": labels.index.isin(in_test),
        "clearcut_flag": pd.Series(pd.NA, index=labels.index, dtype="boolean"),  # filled by a later script
        **{c: labels[c] for c in SHARES},
        "dominant": np.array(SPECIES)[values.argmax(axis=1)],  # ties go to the first class in SPECIES order
        "purity": values.max(axis=1),
    }, geometry=labels.geometry, crs=3301).reset_index(drop=True)

    table = pd.DataFrame(steps).fillna(0)
    table = table[["step", "total"] + sorted(c for c in table if c.startswith("owner_"))]
    name = slug(county)
    labels.to_file(out / f"stands_{name}.gpkg", driver="GPKG")
    pd.DataFrame(labels.drop(columns="geometry")).to_parquet(out / f"stands_{name}.parquet", index=False)
    table.to_csv(out / f"filter_table_{name}.csv", index=False)

    print(table.to_string(index=False))
    print(f"  in test cells: {int(labels['in_test_cells'].sum()):,} of {len(labels):,}")
    print("  dominant class:", labels["dominant"].value_counts().reindex(SPECIES, fill_value=0).to_dict())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--county", required=True, help="EHAK county name without 'maakond' (e.g. Rapla), or 'all'")
    parser.add_argument("--out", default="/gpfs/helios/projects/sat2puu/data/reference")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true", help="rebuild counties whose outputs already exist")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    counties = load_counties()
    print("folds:", counties["fold"].to_dict())
    if args.county != "all" and args.county.removesuffix(" maakond") not in counties.index:
        parser.error(f"unknown county {args.county!r}; choose from {list(counties.index)}")
    selected = list(counties.index) if args.county == "all" else [args.county.removesuffix(" maakond")]

    test = pd.read_csv(TEST_CELLS)
    cells = gpd.GeoDataFrame(geometry=[box(gx * GRID, gy * GRID, (gx + 1) * GRID, (gy + 1) * GRID)
                                       for gx, gy in zip(test["gx"], test["gy"])], crs=3301)

    for county in selected:
        name = slug(county)
        files = [out / f"stands_{name}.gpkg", out / f"stands_{name}.parquet", out / f"filter_table_{name}.csv"]
        if args.county == "all" and all(f.exists() for f in files) and not args.force:
            print(f"\n== {county}: outputs exist, skipping (use --force to rebuild)")
            continue
        build_county(county, counties, cells, out, args.workers)

    if args.county == "all":
        tables = [pd.read_csv(out / f"filter_table_{slug(c)}.csv") for c in counties.index]
        combined = pd.concat(tables).fillna(0).groupby("step", sort=False).sum().astype(int).reset_index()
        combined = combined[["step", "total"] + sorted(c for c in combined if c.startswith("owner_"))]
        combined.to_csv(out / "filter_table_all.csv", index=False)
        print("\n== All counties\n" + combined.to_string(index=False))


if __name__ == "__main__":
    main()
