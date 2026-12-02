"""Client for the public Metsaregister WFS: the stands in a map view, one stand with its species
rows and first-layer shares, and whether a stand lies within what the model was trained and
tested on.

Shares are built the way scripts/00_labels.py built the training labels: first-layer rows
(rinne_kood "1") with a species and a share above 0, osakaal summed per species, codes outside
the six named species summed into OTHER, divided by the total.
"""

import html
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests
import shapely
from pyproj import Transformer
from shapely.geometry import mapping, shape

from sat2puu.registry_targets import SPECIES

WFS = "https://gsavalik.envir.ee/geoserver/metsaregister/wfs"
USER_AGENT = "forest-composition-demo"
MAP_TIMEOUT = 15  # seconds, the bbox query behind the map
TIMEOUT = 20  # seconds, everything else (with the retry a call waits at most twice this)

SPECIES_EN = {"MA": "pine", "KS": "birch", "KU": "spruce", "LV": "grey alder", "LM": "black alder",
              "HB": "aspen", "OTHER": "other"}
MAP_FIELDS = ["id", "invent_kp", "pindala", "arengukl_kood", "peapuuliik_kood", "keskm_vanus"]

# the training and test conditions of the final model
MIN_AREA_HA = 0.25
LATER_STAGES = ("L", "K", "V", "Y")
FIRST_INVENTORY, LAST_INVENTORY = "2022-01-01", "2025-12-31"

# the WFS has no code list for development stages, so only what the project itself decided is said
STAGE_SCOPE = {code: "later stage: the model was trained and tested on these" for code in LATER_STAGES}
STAGE_SCOPE["N"] = "young stand: left out of the model's training"

# plain words for the development stages
STAGE_NAMES = {"A": "clearing", "S": "regenerating", "N": "young", "L": "pole", "K": "middle-aged",
               "V": "maturing", "Y": "mature"}


def stage_name(code):
    """The plain English stage word, or None for an unknown code."""
    return STAGE_NAMES.get(code)

TO_3301 = Transformer.from_crs(4326, 3301, always_xy=True)
TO_4326 = Transformer.from_crs(3301, 4326, always_xy=True)

session = requests.Session()
session.headers["User-Agent"] = USER_AGENT

code_lists = {}  # layer -> {kood: kirjeldus}, fetched once


class RegisterError(Exception):
    """The register could not be reached or refused the query."""


# ---------------------------------------------------------------- requests


def get_features(layer, params, timeout=TIMEOUT):
    """GetFeature on one layer as GeoJSON. One retry on a timeout or a 5xx answer; an OGC
    exception report, an unreachable service or a second failure raise RegisterError."""
    query = {"service": "WFS", "version": "2.0.0", "request": "GetFeature",
             "typeNames": f"metsaregister:{layer}", "outputFormat": "application/json", **params}
    for attempt in (1, 2):
        try:
            response = session.get(WFS, params=query, timeout=timeout)
        except requests.Timeout:
            if attempt == 2:
                raise RegisterError(f"the register did not answer within {timeout} s") from None
            continue
        except requests.ConnectionError:
            raise RegisterError("the register is unreachable") from None
        if response.status_code >= 500 and attempt == 1:
            continue
        break

    head = response.text[:3000]
    if "ExceptionReport" in head or "ServiceException" in head:
        found = re.search(r"<(?:ows:)?ExceptionText>(.*?)</", head, re.S)
        text = html.unescape(html.unescape(found.group(1))).strip().splitlines()[0] if found else "no details"
        raise RegisterError(f"the register refused the query: {text[:200]}")
    if response.status_code != 200:
        raise RegisterError(f"the register answered HTTP {response.status_code}")
    try:
        return response.json()
    except ValueError:
        raise RegisterError("the register answered with something other than GeoJSON") from None


def code_list(layer):
    """A kl_ code list as {code: description}, fetched on first use and kept in memory."""
    if layer not in code_lists:
        features = get_features(layer, {})["features"]
        code_lists[layer] = {f["properties"]["kood"]: f["properties"]["kirjeldus"] for f in features}
    return code_lists[layer]


# ---------------------------------------------------------------- map view


def stands_in_bbox(west, south, east, north, limit=3000):
    """Register stands in a lon/lat box as a WGS84 GeoJSON FeatureCollection with light properties.

    The box goes to the service as the EPSG:3301 envelope of its four corners, so stands just
    outside the lon/lat box can come along. numberMatched is the service's full count: when it is
    above numberReturned, the limit cut the result."""
    xs, ys = TO_3301.transform([west, east, east, west], [south, south, north, north])
    params = {
        "CQL_FILTER": f"BBOX(shape,{min(xs)},{min(ys)},{max(xs)},{max(ys)},'EPSG:3301')",
        "srsName": "EPSG:4326",
        "propertyName": ",".join(["shape"] + MAP_FIELDS),
        "count": int(limit),
    }
    data = get_features("eraldis", params, timeout=MAP_TIMEOUT)
    features = []
    for feature in data["features"]:
        properties = {name: feature["properties"].get(name) for name in MAP_FIELDS}
        properties["invent_kp"] = clean_date(properties["invent_kp"])
        features.append({"type": "Feature", "id": properties["id"], "geometry": feature["geometry"],
                         "properties": properties})
    return {"type": "FeatureCollection", "features": features,
            "numberMatched": data["numberMatched"], "numberReturned": len(features)}


# ---------------------------------------------------------------- one stand


def stand(stand_id):
    """The full register record of one stand (see record), or None when the id is not in the register."""
    params = {"CQL_FILTER": f'"id" IN ({int(stand_id)})', "srsName": "EPSG:3301"}
    # the element rows are asked for by the same id, so both queries can run at once
    with ThreadPoolExecutor(2) as pool:
        stands = pool.submit(get_features, "eraldis", params)
        elements = pool.submit(get_features, "eraldis_element", {"CQL_FILTER": f"eraldis_id IN ({int(stand_id)})"})
        features = stands.result()["features"]
        rows = elements.result()["features"] if features else None
    return record(features, rows) if features else None


def stand_at(lon, lat):
    """The full register record of the stand under a lon/lat point, or None when there is none."""
    x, y = TO_3301.transform(float(lon), float(lat))
    params = {"CQL_FILTER": f"INTERSECTS(shape,SRID=3301;POINT({x} {y}))", "srsName": "EPSG:3301"}
    features = get_features("eraldis", params)["features"]
    return record(features) if features else None


def record(features, element_features=None):
    """Attributes, geometry, element rows and first-layer shares of a stand.

    features are the stand rows the service returned for one id or one point; normally one. When
    there are more (two versions of an id, or overlapping stands at a point), the row with the
    latest version is used and a note says so. element_features are the stand's element rows when
    they were fetched already, otherwise they are fetched here."""
    notes = []
    if len(features) > 1:
        ids = ", ".join(str(f["properties"]["id"]) for f in features)
        notes.append(f"the register returned {len(features)} stand rows (ids {ids}); "
                     "the one with the latest version is shown")
    feature = max(features, key=lambda f: f["properties"]["versioon"])
    properties = dict(feature["properties"])
    properties["invent_kp"] = clean_date(properties["invent_kp"])
    stand_id = properties["id"]

    geometry_3301 = shapely.make_valid(shape(feature["geometry"]), method="structure", keep_collapsed=False)  # as scripts/01_scenes.py does
    geometry_wgs84 = shapely.transform(
        geometry_3301, lambda xy: np.column_stack(TO_4326.transform(xy[:, 0], xy[:, 1])))

    if element_features is None:
        element_features = get_features("eraldis_element", {"CQL_FILTER": f"eraldis_id IN ({stand_id})"})["features"]
    rows = [f["properties"] for f in element_features]
    layers = list(code_list("kl_rinne"))  # -, 1, 2, J, Y, A in the service's order
    rows.sort(key=lambda r: (layers.index(r["rinne_kood"]) if r["rinne_kood"] in layers else len(layers),
                             -(r["osakaal"] or 0), r["puuliik_kood"] or ""))

    shares, first_layer_sum = first_layer_shares(rows)
    if shares is not None and first_layer_sum != 100:
        notes.append(duplicate_note(rows, first_layer_sum, shares))

    species_names = code_list("kl_puuliik")
    layer_names = code_list("kl_rinne")
    codes = {r["puuliik_kood"] for r in rows} | {properties["peapuuliik_kood"]}
    codes.discard(None)
    stage = properties["arengukl_kood"]
    return {
        "properties": properties,
        "geometry_3301": geometry_3301,
        "geometry": mapping(geometry_wgs84),
        "elements": rows,
        "shares": shares,
        "first_layer_sum": first_layer_sum,
        "area_ha": geometry_3301.area / 10_000,
        "species_names": {code: {"et": species_names.get(code), "en": SPECIES_EN.get(code)}
                          for code in sorted(codes)},
        "layer_names": {code: layer_names.get(code) for code in sorted({r["rinne_kood"] for r in rows})},
        "stage": {"code": stage, "scope": STAGE_SCOPE.get(stage, "outside the model's training scope")},
        "notes": notes,
    }


def first_layer_shares(rows):
    """The seven first-layer shares as fractions in SPECIES order, and the raw osakaal sum of those
    rows. Shares are None when no first-layer row has a species and a share above 0."""
    totals = dict.fromkeys(SPECIES, 0)
    for row in rows:
        if row["rinne_kood"] == "1" and row["puuliik_kood"] and (row["osakaal"] or 0) > 0:
            group = row["puuliik_kood"] if row["puuliik_kood"] in SPECIES[:-1] else "OTHER"
            totals[group] += row["osakaal"]
    first_layer_sum = sum(totals.values())
    if first_layer_sum == 0:
        return None, first_layer_sum
    return {code: totals[code] / first_layer_sum for code in SPECIES}, first_layer_sum


def duplicate_note(rows, first_layer_sum, shares):
    """Why the first-layer sum is not 100. A row counts as a repeat when another first-layer row has
    the same species, share, age, height and sowing year (only the record id differs)."""
    keys = [(r["puuliik_kood"], r["osakaal"], r["vanus"], r["korgus"], r["sunniaasta"])
            for r in rows if r["rinne_kood"] == "1"]
    repeated = sum(keys.count(key) > 1 for key in keys)
    note = f"the first-layer shares sum to {first_layer_sum} in the register, not 100"
    if repeated:
        note += f"; {repeated} of {len(keys)} first-layer rows are exact repeats (duplicated register records)"
    used = ", ".join(f"{code} {round(100 * share)} %" for code, share in shares.items() if share > 0)
    return note + f". The rows below are as in the register; the label used for comparison divides them by their sum ({used})."


def clean_date(value):
    """The service writes dates as 2023-01-16Z; keep YYYY-MM-DD."""
    return value[:10] if value else value


# ---------------------------------------------------------------- scope


def in_scope(properties, area_ha, shares, first_layer_sum):
    """Whether the stand meets the conditions the model was trained and tested under: polygon area
    in EPSG:3301 at least 0.25 ha (as the dataset measured it; the register's pindala is rounded
    to 0.1 ha), a later development stage (L, K, V, Y), an inventory in 2022-2025 and a usable
    first-layer label whose shares sum to 100 (the dataset left out the others). Returns (bool,
    reasons it does not)."""
    reasons = []
    if area_ha < MIN_AREA_HA:
        reasons.append(f"smaller than {MIN_AREA_HA} ha")
    stage = properties.get("arengukl_kood")
    if stage not in LATER_STAGES:
        reasons.append(f"{stage_name(stage) or 'unknown'} stage; trained on pole to mature stands")
    date = clean_date(properties.get("invent_kp"))
    if not date or not FIRST_INVENTORY <= date <= LAST_INVENTORY:
        reasons.append(f"inventoried {date[:4] if date else 'never'}; trained on 2022-2025 inventories")
    if shares is None:
        reasons.append("no species shares in the register")
    elif first_layer_sum != 100:
        reasons.append(f"register shares sum to {first_layer_sum}, not 100")
    return not reasons, reasons
