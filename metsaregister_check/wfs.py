"""Thin client for the Metsaregister GeoServer WFS 2.0.0."""

import re
from typing import Any

import requests

URL = "https://gsavalik.envir.ee/geoserver/metsaregister/wfs"
NS = "metsaregister"
TIMEOUT = 120
BASE = {"service": "WFS", "version": "2.0.0"}

session = requests.Session()
session.headers["User-Agent"] = "sat2puu-metsaregister-check"


def get(params: dict[str, Any], timeout: int = TIMEOUT) -> requests.Response:
    """GET the WFS endpoint with service/version filled in."""
    return session.get(URL, params={**BASE, **params}, timeout=timeout)


def is_exception(resp: requests.Response) -> bool:
    """True if the response is an HTTP error or an OGC ExceptionReport."""
    if resp.status_code >= 400:
        return True
    head = resp.content[:2000].decode("utf-8", "replace")
    return "ExceptionReport" in head or "ServiceException" in head


def get_json(layer: str, count: int | None = None, **filters: Any) -> dict:
    """GetFeature as GeoJSON. Extra kwargs pass through (bbox, CQL_FILTER, startIndex, ...)."""
    params = {"request": "GetFeature", "typeNames": f"{NS}:{layer}", "outputFormat": "application/json", **filters}
    if count is not None:
        params["count"] = count
    resp = get(params)
    if is_exception(resp):
        raise RuntimeError(f"{layer}: {resp.status_code} {resp.text[:300]}")
    return resp.json()


def hits(layer: str, **filters: Any) -> int:
    """Number of features matched, via resultType=hits."""
    resp = get({"request": "GetFeature", "typeNames": f"{NS}:{layer}", "resultType": "hits", **filters})
    if is_exception(resp):
        raise RuntimeError(f"{layer}: {resp.status_code} {resp.text[:300]}")
    return int(re.search(r'numberMatched="(\d+)"', resp.text).group(1))


def describe(layer: str) -> list[tuple[str, str]]:
    """Field names and XSD types from DescribeFeatureType."""
    resp = get({"request": "DescribeFeatureType", "typeNames": f"{NS}:{layer}"})
    if is_exception(resp):
        raise RuntimeError(f"{layer}: {resp.status_code} {resp.text[:300]}")
    pairs = re.findall(r'<xsd:element[^>]*?name="([^"]+)"[^>]*?type="([^"]+)"', resp.text)
    return [(n, t) for n, t in pairs if n != layer]
