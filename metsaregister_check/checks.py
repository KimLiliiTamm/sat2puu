"""One function per check. Each takes a shared context dict and returns a plain result dict."""

import csv
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import wfs

NEEDED = ["eraldis", "eraldis_element", "kl_puuliik", "teatis"]
FORMATS = {"json": "application/json", "csv": "csv", "gpkg": "application/geopackage+sqlite3", "shp": "SHAPE-ZIP"}
KEYWORDS = {
    "id": ["eraldis_id", "id"],
    "date": ["invent_kp", "_kp", "kuupaev", "date"],
    "species": ["puuliik", "liik"],
    "proportion": ["osakaal", "osa"],
    "storey": ["rinne", "rinde"],
}

Ctx = dict[str, Any]
Result = dict[str, Any]


def say(name: str, *lines: str) -> None:
    for i, line in enumerate(lines):
        print(f"[{name}] {line}" if i == 0 else f"    {line}")


def find_field(fields: list[str], kind: str) -> str | None:
    """First field whose name matches a keyword for this kind, exact match preferred."""
    for kw in KEYWORDS[kind]:
        if kw in fields:
            return kw
    for kw in KEYWORDS[kind]:
        hit = next((f for f in fields if kw in f), None)
        if hit:
            return hit
    return None


def bbox_cql(ctx: Ctx) -> str:
    x0, y0, x1, y1 = ctx["bbox"]
    return f"BBOX({ctx['geom']},{x0},{y0},{x1},{y1},'EPSG:3301')"


def capabilities(ctx: Ctx) -> Result:
    text = wfs.get({"request": "GetCapabilities"}).text
    layers = [n.split(":")[-1] for n in re.findall(r"<FeatureType[^>]*>\s*<Name>([^<]+)</Name>", text)]
    op = re.search(r'<ows:Operation name="GetFeature">.*?name="outputFormat">(.*?)</ows:Parameter>', text, re.S)
    formats = sorted(set(re.findall(r"<ows:Value>([^<]+)</ows:Value>", op.group(1)))) if op else []
    count_default = re.search(r'name="CountDefault".*?<ows:DefaultValue>([^<]+)', text, re.S)
    paging = re.search(r'name="ImplementsResultPaging".*?<ows:DefaultValue>([^<]+)', text, re.S)
    missing = [n for n in NEEDED if n not in layers]
    ctx["layers"] = layers
    say("capabilities", f"{len(layers)} layers, missing needed: {missing or 'none'}",
        f"CountDefault={count_default and count_default.group(1)}, paging={paging and paging.group(1)}, {len(formats)} formats")
    return {"status": "error" if missing else "ok", "layers": layers, "missing": missing, "formats": formats,
            "count_default": count_default and int(count_default.group(1)), "paging": paging and paging.group(1)}


def schema(ctx: Ctx) -> Result:
    out: Result = {"status": "ok", "layers": {}, "detected": {}}
    for layer in NEEDED:
        fields = wfs.describe(layer)
        names = [n for n, _ in fields]
        out["layers"][layer] = fields
        out["detected"][layer] = {k: find_field(names, k) for k in KEYWORDS}
        geom = next((n for n, t in fields if t.startswith("gml:")), None)
        if layer == "eraldis":
            ctx["geom"] = geom
    det = out["detected"]
    ctx["fields"] = {
        "stand_id": "id", "date": det["eraldis"]["date"],
        "elem_stand": det["eraldis_element"]["id"], "species": det["eraldis_element"]["species"],
        "proportion": det["eraldis_element"]["proportion"], "storey": det["eraldis_element"]["storey"],
    }
    if None in ctx["fields"].values() or not ctx["geom"]:
        out["status"] = "error"
    out["used"] = {**ctx["fields"], "geometry": ctx["geom"]}
    say("schema", ", ".join(f"{l}: {len(f)} fields" for l, f in out["layers"].items()), f"using {out['used']}")
    return out


def counts(ctx: Ctx) -> Result:
    total = {layer: wfs.hits(layer) for layer in NEEDED}
    in_bbox = wfs.hits("eraldis", CQL_FILTER=bbox_cql(ctx))
    ctx["bbox_stands"] = in_bbox
    say("counts", ", ".join(f"{k}={v:,}" for k, v in total.items()), f"eraldis in bbox: {in_bbox:,}")
    return {"status": "ok" if in_bbox else "warn", "total": total, "eraldis_in_bbox": in_bbox}


def formats(ctx: Ctx) -> Result:
    out: Result = {"status": "ok", "formats": {}}
    for ext, fmt in FORMATS.items():
        t0 = time.time()
        resp = wfs.get({"request": "GetFeature", "typeNames": "metsaregister:eraldis", "count": 5,
                        "outputFormat": fmt, "CQL_FILTER": bbox_cql(ctx)})
        ok = not wfs.is_exception(resp) and len(resp.content) > 0
        if ok:
            (ctx["samples"] / f"eraldis_5.{'zip' if ext == 'shp' else ext}").write_bytes(resp.content)
        out["formats"][ext] = {"ok": ok, "bytes": len(resp.content), "seconds": round(time.time() - t0, 2),
                               "content_type": resp.headers.get("content-type")}
        out["status"] = out["status"] if ok else "error"
    say("formats", " ".join(f"{k}={'ok' if v['ok'] else 'FAIL'}" for k, v in out["formats"].items()))
    return out


def join(ctx: Ctx) -> Result:
    f = ctx["fields"]
    stands = wfs.get_json("eraldis", 50, CQL_FILTER=bbox_cql(ctx), sortBy=f["stand_id"])["features"]
    ids = [s["properties"][f["stand_id"]] for s in stands]
    elems = wfs.get_json("eraldis_element", CQL_FILTER=f"{f['elem_stand']} IN ({','.join(map(str, ids))})")["features"]
    sums: dict[tuple, int] = defaultdict(int)
    for e in elems:
        p = e["properties"]
        sums[(p[f["elem_stand"]], p[f["storey"]])] += p[f["proportion"]] or 0
    by_storey: dict[str, Counter] = defaultdict(Counter)
    for (_, storey), total in sums.items():
        by_storey[storey]["sum_100" if total == 100 else "other"] += 1
    matched = len({k[0] for k in sums})
    ctx["sample_ids"] = ids[:10]
    say("join", f"{len(ids)} stands -> {len(elems)} elements, {matched} stands with elements",
        "sum==100 per storey: " + ", ".join(f"{s}: {c['sum_100']}/{c['sum_100'] + c['other']}" for s, c in sorted(by_storey.items())))
    main = by_storey.get("1", Counter())
    status = "ok" if main and main["other"] == 0 else "warn"
    return {"status": status, "stands": len(ids), "elements": len(elems), "stands_with_elements": matched,
            "sum_check_by_storey": {s: dict(c) for s, c in by_storey.items()}, "sample_stand_ids": ids[:10]}


def classifiers(ctx: Ctx) -> Result:
    rows = [ft["properties"] for ft in wfs.get_json("kl_puuliik")["features"]]
    path = ctx["results"] / "kl_puuliik.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    say("classifiers", f"kl_puuliik: {len(rows)} species codes -> {path.name}")
    return {"status": "ok" if rows else "error", "species_codes": len(rows), "file": str(path.name)}


def spatial(ctx: Ctx) -> Result:
    x0, y0, x1, y1 = ctx["bbox"]
    by_bbox = wfs.hits("eraldis", bbox=f"{x0},{y0},{x1},{y1},EPSG:3301")
    poly = f"POLYGON(({x0} {y0},{x1} {y0},{x1} {y1},{x0} {y1},{x0} {y0}))"
    by_cql = wfs.hits("eraldis", CQL_FILTER=f"INTERSECTS({ctx['geom']},SRID=3301;{poly})")
    geo = wfs.get_json("eraldis", 1, bbox=f"{x0},{y0},{x1},{y1},EPSG:3301", srsName="EPSG:4326")
    coords = geo["features"][0]["geometry"]["coordinates"][0][0][0]
    in_estonia = 21 < coords[0] < 29 and 57 < coords[1] < 60
    lat_lon_swapped = 21 < coords[1] < 29 and 57 < coords[0] < 60
    say("spatial", f"bbox hits={by_bbox:,}, INTERSECTS hits={by_cql:,}",
        f"EPSG:4326 first vertex {coords}: {'lon/lat' if in_estonia else 'lat/lon' if lat_lon_swapped else 'unexpected'}")
    status = "ok" if by_bbox and by_bbox == by_cql and (in_estonia or lat_lon_swapped) else "warn"
    return {"status": status, "bbox_hits": by_bbox, "intersects_hits": by_cql, "epsg4326_vertex": coords,
            "epsg4326_axis_order": "lon/lat" if in_estonia else "lat/lon" if lat_lon_swapped else "unexpected"}


def temporal(ctx: Ctx) -> Result:
    date_fields = {l: [n for n, t in wfs.describe(l) if "date" in t.lower()] for l in ("eraldis", "teatis")}
    field = ctx["fields"]["date"]
    feats = wfs.get_json("eraldis", 10000, CQL_FILTER=bbox_cql(ctx), propertyName=field)["features"]
    years = Counter((ft["properties"].get(field) or "none")[:4] for ft in feats)
    recent = wfs.hits("eraldis", CQL_FILTER=f"{bbox_cql(ctx)} AND {field} >= '2020-01-01'")
    say("temporal", f"date fields: {date_fields}",
        f"{field} years in bbox: {dict(sorted(years.items()))}", f"{field} >= 2020 in bbox: {recent:,}")
    return {"status": "ok" if recent else "warn", "date_fields": date_fields, "field": field,
            "year_distribution": dict(sorted(years.items())), "since_2020_in_bbox": recent}


def paging(ctx: Ctx) -> Result:
    sid = ctx["fields"]["stand_id"]
    pages = [[ft["properties"][sid] for ft in wfs.get_json(
        "eraldis", 100, CQL_FILTER=bbox_cql(ctx), sortBy=sid, startIndex=i * 100, propertyName=f"{sid},{ctx['geom']}")["features"]]
        for i in range(3)]
    flat = [x for p in pages for x in p]
    dupes = len(flat) - len(set(flat))
    say("paging", f"3 pages of 100: sizes {[len(p) for p in pages]}, duplicates {dupes}")
    return {"status": "ok" if dupes == 0 and all(pages) else "error", "page_sizes": [len(p) for p in pages], "duplicates": dupes}


def _timed(params: dict) -> tuple[int, float]:
    t0 = time.time()
    resp = wfs.get(params)
    return resp.status_code, time.time() - t0


def rate_limits(ctx: Ctx) -> Result:
    params = {"request": "GetFeature", "typeNames": "metsaregister:eraldis", "count": 10,
              "outputFormat": "application/json", "CQL_FILTER": bbox_cql(ctx)}
    resp = wfs.get(params)
    headers = {k: v for k, v in resp.headers.items() if re.search(r"rate|limit|retry|flow|quota", k, re.I)}
    n_seq, n_con = (5, 8) if ctx["quick"] else (20, 48)
    seq = [_timed(params) for _ in range(n_seq)]
    with ThreadPoolExecutor(8) as pool:
        con = list(pool.map(lambda _: _timed(params), range(n_con)))
    out: Result = {"headers": headers,
                   "sequential": {"n": n_seq, "codes": dict(Counter(c for c, _ in seq)), "max_s": round(max(t for _, t in seq), 2)},
                   "concurrent": {"n": n_con, "workers": 8, "codes": dict(Counter(c for c, _ in con)), "max_s": round(max(t for _, t in con), 2)}}
    if not ctx["quick"]:
        out["csv_20k"] = _big_pull({"typeNames": "metsaregister:eraldis_element", "count": 20000, "outputFormat": "csv"}, ctx, "eraldis_element_20k.csv")
        out["gpkg_5000"] = _big_pull({"typeNames": "metsaregister:eraldis", "count": 5000, "outputFormat": "application/geopackage+sqlite3"}, ctx, "eraldis_5000.gpkg")
    bad = [c for c, _ in seq + con if c != 200]
    out["status"] = "warn" if bad else "ok"
    say("rate_limits", f"headers: {headers or 'none'}",
        f"sequential {out['sequential']}", f"concurrent {out['concurrent']}")
    return out


def _big_pull(params: dict, ctx: Ctx, name: str) -> dict:
    t0 = time.time()
    resp = wfs.get({"request": "GetFeature", **params}, timeout=600)
    ok = not wfs.is_exception(resp)
    if ok:
        (ctx["samples"] / name).write_bytes(resp.content)
    return {"ok": ok, "mb": round(len(resp.content) / 1e6, 2), "seconds": round(time.time() - t0, 1)}


def felling_notices(ctx: Ctx) -> Result:
    feats = wfs.get_json("teatis", 5, CQL_FILTER=bbox_cql(ctx))["features"]
    keys = ["teatise_nr", "katastri_nr", "kvartali_nr", "eraldise_nr", "too_kood", "otsus_kinnitatud_kp", "kehtiv_kuni"]
    sample = [{k: ft["properties"].get(k) for k in keys} for ft in feats]
    say("felling_notices", f"{len(feats)} teatis features in bbox", f"first: {sample[0] if sample else None}")
    return {"status": "ok" if feats else "warn", "n": len(feats), "sample": sample}


ALL = [capabilities, schema, counts, formats, join, classifiers, spatial, temporal, paging, rate_limits, felling_notices]
