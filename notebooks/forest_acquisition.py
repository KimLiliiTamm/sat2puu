"""Bounded HTTP/COG cache for notebook05; preprocessing stays in the notebook.

reuse: hash-verify local entries; fetch only a missing entry.
check: also HEAD each remote object; record validators, never replace data.
refresh: reacquire the explicitly selected entry, then atomically replace it.
COG requests read compressed blocks, not whole tiles. Wire bytes are unmeasured.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import urllib.parse
import urllib.error
import urllib.request

import numpy as np

MODES = ("reuse", "check", "refresh")
ALLOWED_HOSTS = {"gsavalik.envir.ee", "earth-search.aws.element84.com",
                 "e84-earth-search-sentinel-data.s3.us-west-2.amazonaws.com"}


def _hash(raw):
    return hashlib.sha256(raw).hexdigest()


def _utc():
    return datetime.now(timezone.utc).isoformat()


class SampleCache:
    """One <=100 MB cache; keys identify exact requests, not vague filenames."""
    def __init__(self, directory, mode="reuse", max_bytes=100_000_000):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if not 0 < max_bytes <= 100_000_000:
            raise ValueError("The learning cache is limited to 100 MB")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.mode, self.max_bytes = mode, max_bytes
        self.events = []

    def _paths(self, name, suffix):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
            raise ValueError("Use a simple alphanumeric cache key")
        p = self.directory / (name + suffix)
        return p, p.with_suffix(p.suffix + ".json")

    def _url(self, url):
        if urllib.parse.urlparse(url).hostname not in ALLOWED_HOSTS:
            raise ValueError("Only the three pinned public sample providers are allowed")
        return url

    def _request(self, url, method="GET", limit=10_000_000, byte_range=None):
        headers = {"User-Agent": "sat2puu-learning/1.0"}
        if byte_range is not None:
            headers["Range"] = byte_range
        request = urllib.request.Request(self._url(url), method=method, headers=headers)
        with urllib.request.urlopen(request, timeout=60) as response:
            raw = b"" if method == "HEAD" else response.read(limit + 1)
            if len(raw) > limit:
                raise ValueError("Bounded metadata response exceeded limit")
            headers = {k.lower(): v for k, v in response.headers.items()
                       if k.lower() in {"etag", "last-modified", "content-length", "content-type"}}
            return raw, {"status": response.status, "headers": headers, "checked_utc": _utc(),
                         "measured_response_body_bytes": len(raw)}

    def _existing(self, path, sidecar, identity):
        if path.exists() != sidecar.exists():
            raise ValueError(f"Incomplete cache entry: {path.name}; inspect before refreshing")
        if not path.exists():
            return None
        metadata = json.loads(sidecar.read_text())
        raw = path.read_bytes()
        if metadata["identity"] != identity or metadata["sha256"] != _hash(raw):
            raise ValueError(f"Cache identity/hash mismatch: {path.name}")
        return raw, metadata

    def _save(self, path, sidecar, raw, metadata):
        used = sum(p.stat().st_size for p in self.directory.rglob("*") if p.is_file())
        old = sum(p.stat().st_size for p in (path, sidecar) if p.exists())
        encoded = (json.dumps(metadata, indent=2) + "\n").encode()
        if used - old + len(raw) + len(encoded) > self.max_bytes:
            raise ValueError("100 MB learning cache ceiling exceeded")
        tmp = path.with_suffix(path.suffix + ".partial")
        tmp.write_bytes(raw)
        tmp.replace(path)
        sidecar.write_bytes(encoded)

    def _event(self, path, action, metadata, remote=None):
        event = {"entry": path.name, "action": action, "sha256": metadata["sha256"],
                 "retained_bytes": metadata["bytes"], "remote": remote}
        self.events.append(event)
        return event

    def _check(self, identity, metadata):
        try:
            _, remote = self._request(identity["url"], method="HEAD")
            remote["method"] = "HEAD"
        except urllib.error.HTTPError as exc:
            if exc.code not in (405, 501):
                raise
            # No full raster fallback: request exactly one byte, reject an
            # ignored Range rather than pulling a full satellite tile.
            if identity["kind"] == "native_COG_window":
                _, remote = self._request(identity["url"], limit=1, byte_range="bytes=0-0")
                if remote["status"] != 206:
                    raise ValueError("COG metadata fallback requires HTTP206")
                remote["method"] = "GET bytes=0-0 (HEAD unsupported)"
            else:
                _, remote = self._request(identity["url"])
                remote["method"] = "bounded JSON GET (HEAD unsupported)"
        old = metadata.get("http", {}).get("headers", {})
        current = remote["headers"]
        validators = [key for key in ("etag", "last-modified") if key in old and key in current]
        remote["validator_comparison"] = {key: old[key] == current[key] for key in validators}
        remote["interpretation"] = ("HEAD metadata only; equal or absent validators do not prove source content unchanged. "
                                    "Refresh explicitly reacquires the selected sample.")
        return remote

    def json(self, name, url, params=None):
        """GET a small public JSON response; return its decoded object."""
        if params:
            url += "?" + urllib.parse.urlencode(params)
        identity = {"kind": "json_GET", "url": self._url(url)}
        path, sidecar = self._paths(name, ".response.json")
        cached = self._existing(path, sidecar, identity)
        if cached and self.mode != "refresh":
            raw, metadata = cached
            remote = self._check(identity, metadata) if self.mode == "check" else None
            self._event(path, "checked" if remote else "reused", metadata, remote)
        else:
            raw, http = self._request(url)
            json.loads(raw)  # validate before replacing the cache
            metadata = {"identity": identity, "sha256": _hash(raw), "bytes": len(raw), "http": http}
            self._save(path, sidecar, raw, metadata)
            self._event(path, "refreshed" if cached else "fetched", metadata)
        return json.loads(raw)

    def cog_window(self, name, asset, window):
        """Read one tiny native-grid window as DN; return (array, metadata).

        asset is the full STAC asset. window is rasterio Window(col,row,w,h).
        Raster scale/offset is recorded from STAC and NOT applied here.
        """
        import rasterio
        from rasterio.windows import Window
        values = [int(v) for v in window.flatten()]
        if list(window.flatten()) != values or min(values[2:]) < 1 or max(values[2:]) > 128:
            raise ValueError("Use an integral native window no larger than128x128")
        url = self._url(asset["href"])
        identity = {"kind": "native_COG_window", "url": url, "window_col_row_width_height": values,
                    "stac_asset": asset}
        path, sidecar = self._paths(name, ".npy")
        cached = self._existing(path, sidecar, identity)
        if cached and self.mode != "refresh":
            raw, metadata = cached
            remote = self._check(identity, metadata) if self.mode == "check" else None
            self._event(path, "checked" if remote else "reused", metadata, remote)
        else:
            # GDAL reads only necessary compressed blocks via HTTP Range. The
            # requested array can be much smaller than those transport blocks.
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                              GDAL_HTTP_MAX_RETRY=2, GDAL_HTTP_TIMEOUT=60, VSI_CACHE=False):
                with rasterio.open(url) as source:
                    win = Window(*values)
                    if values[0] < 0 or values[1] < 0 or values[0]+values[2] > source.width or values[1]+values[3] > source.height:
                        raise ValueError("Window falls outside source raster")
                    expected_transform = tuple(asset["proj:transform"][:6])
                    if not np.allclose(tuple(source.transform)[:6], expected_transform, atol=1e-9, rtol=0):
                        raise ValueError("STAC/source grid transform mismatch")
                    if list(asset["proj:shape"]) != [source.height, source.width]:
                        raise ValueError("STAC/source grid shape mismatch")
                    if not source.is_tiled:
                        raise ValueError("Sample requires tiled COG source")
                    data = source.read(1, window=win)
                    raster = {"crs": source.crs.to_string(), "transform": list(source.window_transform(win))[:6],
                              "source_transform": list(source.transform)[:6], "shape": list(data.shape),
                              "source_shape": [source.height, source.width], "dtype": str(data.dtype),
                              "nodata": source.nodata, "block_shapes": [list(x) for x in source.block_shapes],
                              "rasterio_scales": list(source.scales), "rasterio_offsets": list(source.offsets),
                              "stac_raster_bands": asset.get("raster:bands", []),
                              "wire_bytes": None, "wire_accounting": "unmeasured GDAL HTTP range/header traffic"}
            stream = io.BytesIO()
            np.save(stream, data, allow_pickle=False)
            raw = stream.getvalue()
            metadata = {"identity": identity, "sha256": _hash(raw), "bytes": len(raw),
                        "acquired_utc": _utc(), "raster": raster}
            self._save(path, sidecar, raw, metadata)
            self._event(path, "refreshed" if cached else "fetched", metadata)
        return np.load(io.BytesIO(raw), allow_pickle=False), metadata["raster"]

    def summary(self):
        return {"mode": self.mode, "retained_cache_bytes": sum(p.stat().st_size for p in self.directory.rglob("*") if p.is_file()),
                "max_cache_bytes": self.max_bytes, "events": self.events,
                "COG_wire_bytes": None, "COG_transport": "compressed blocks and headers; not measured by this cache"}
