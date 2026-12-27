# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Sentinel-1 backscatter (C-band, VV and VH) for the flood tool: images already corrected for the terrain (RTC, gamma-naught,
10 m cells), from Microsoft's Planetary Computer. They are free and need no account.

A scene is one large cloud-optimised GeoTIFF per polarisation, so only the part over the area is read. The addresses are open
to everybody but must carry a short-lived public key, which ``_key`` fetches and renews."""

from __future__ import annotations

import re
import threading
import time
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from ..aoi import AOI
from ..products import SENTINEL1, Product

API = "https://planetarycomputer.microsoft.com/api"
COLLECTION = "sentinel-1-rtc"
GDAL = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="60", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="1",
            GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", GDAL_HTTP_MULTIPLEX="YES", GDAL_INGESTED_BYTES_AT_OPEN="65536",
            VSI_CACHE="FALSE", CPL_VSIL_CURL_CACHE_SIZE="16000000")
_keys: dict = {}
_lock = threading.Lock()


class RTCError(RuntimeError):
    """The Sentinel-1 archive did not answer, or not as expected."""


def _ask(method: str, url: str, **kw):
    """An answer of the archive as JSON; a busy server is asked again."""
    import requests

    for attempt in range(4):
        try:
            r = requests.request(method, url, timeout=60, **kw)
        except requests.RequestException as e:
            why = type(e).__name__
        else:
            if r.status_code == 200:
                return r.json()
            why = f"HTTP {r.status_code}"
            if r.status_code not in (408, 429, 500, 502, 503, 504):
                break
        time.sleep(1.5 * 2**attempt)
    raise RTCError(f"the Sentinel-1 archive (Planetary Computer) did not answer ({why})")


def _key() -> str:
    """The public key that every address needs, renewed five minutes before it runs out."""
    with _lock:
        if _keys.get("until", 0) < time.time() + 300:
            got = _ask("GET", f"{API}/sas/v1/token/{COLLECTION}")
            until = datetime.strptime(got["msft:expiry"][:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
            _keys.update(token=got["token"], until=until.timestamp())
        return _keys["token"]


def search_rtc(aoi: AOI, start: date | None = None, end: date | None = None, flight_direction: str | None = None) -> list[Product]:
    """Sentinel-1 images over the area. A pass is often cut into several scenes; they share the date of the first one."""
    from shapely.geometry import mapping, shape

    first, last = start or date(2014, 10, 1), end or datetime.now(timezone.utc).date()
    ask = dict(collections=[COLLECTION], intersects=mapping(aoi.geometry), limit=250,
               datetime=f"{first}T00:00:00Z/{last}T23:59:59Z")
    items, url = [], f"{API}/stac/v1/search"
    for _ in range(20):  # pages
        got = _ask("POST", url, json=ask)
        items += got["features"]
        more = next((x for x in got.get("links", []) if x.get("rel") == "next"), None)
        if more is None or not got["features"]:
            break
        url, ask = more["href"], {**ask, **more.get("body", {})}
    began: dict = {}
    for i in items:
        q = i["properties"]
        when = datetime.fromisoformat(q["datetime"].replace("Z", "+00:00")).replace(tzinfo=None)
        orbit = (i["id"][:3], q.get("sat:absolute_orbit"))
        began[orbit] = min(began.get(orbit, when), when)
    out = []
    for i in items:
        q, assets = i["properties"], i["assets"]
        co, cross = next(((a, b) for a, b in (("vv", "vh"), ("hh", "hv")) if a in assets), (None, None))
        way = (q.get("sat:orbit_state") or "").upper() or None
        if co is None or (flight_direction and way != flight_direction):
            continue
        when = began[(i["id"][:3], q.get("sat:absolute_orbit"))]
        part = shape(i["geometry"]).intersection(aoi.geometry)
        out.append(Product(SENTINEL1, "RTC", i["id"], date1=when.date(), date2=when.date(), flight_direction=way,
                           track=q.get("sat:relative_orbit"),
                           extra={"co": assets[co]["href"], "cross": assets[cross]["href"] if cross in assets else None,
                                  "start": when, "cover": part, "aoi_area": aoi.geometry.area}))
    return sorted(out, key=lambda p: (p.date1, p.track or 0, p.name))


def scan_rtc(folder: str | Path) -> list[Product]:
    """Sentinel-1 images already on disk: ``<scene>_vv.tif`` and ``<scene>_vh.tif``, with the pass in the files' tags."""
    import rasterio

    out = []
    for path in sorted(Path(folder).expanduser().glob("**/*_vv.tif")) if folder else []:
        name = path.name.removesuffix("_vv.tif")
        found = re.search(r"_(\d{8}T\d{6})_", name)
        if not found:
            continue
        when, cross = datetime.strptime(found.group(1), "%Y%m%dT%H%M%S"), path.with_name(f"{name}_vh.tif")
        with rasterio.open(path) as src:
            tags = src.tags()
        out.append(Product(SENTINEL1, "RTC", name, date1=when.date(), date2=when.date(), local_path=path,
                           flight_direction=tags.get("orbit_state", "").upper() or None,
                           track=int(tags["relative_orbit"]) if "relative_orbit" in tags else None,
                           extra={"co": str(path), "cross": str(cross) if cross.exists() else None, "start": when}))
    return out


def _window(address: str, bounds_in, pad: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, float]:
    """The part of an image over the area: linear power with NaN for gaps, cell centres, projection, and the share of the area
    that holds data. ``bounds_in``: the area's bounds in a given projection."""
    import rasterio
    from rasterio.windows import Window

    remote = address.startswith("http")
    where = f"/vsicurl/{address}?{_key()}" if remote else address
    try:
        with rasterio.Env(**GDAL), rasterio.open(where) as src:
            crs = src.crs.to_epsg()
            crs = f"EPSG:{crs}" if crs else src.crs.to_wkt()
            w, s, e, n = bounds_in(crs)
            t = src.transform
            c0, c1 = int(np.floor((w - pad - t.c) / t.a)), int(np.ceil((e + pad - t.c) / t.a))
            r0, r1 = int(np.floor((n + pad - t.f) / t.e)), int(np.ceil((s - pad - t.f) / t.e))
            whole = (c1 - c0) * (r1 - r0)
            c0, c1, r0, r1 = max(c0, 0), min(c1, src.width), max(r0, 0), min(r1, src.height)
            if c0 >= c1 or r0 >= r1:
                raise ValueError("the image does not reach the area")
            v = src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0)).astype("float32")
            if src.nodata is not None:
                v[v == src.nodata] = np.nan
    except rasterio.errors.RasterioError as err:
        raise RTCError(re.sub(r"\?[^ '\"]*", "", str(err))[:200]) from None  # without the key
    v[~(v > 0)] = np.nan
    x, y = t.c + (np.arange(c0, c1) + 0.5) * t.a, t.f + (np.arange(r0, r1) + 0.5) * t.e
    return v, x, y, crs, float(np.isfinite(v).sum() / max(whole, 1))


def read_rtc(p: Product, aoi: AOI, resolution_m: float, fine_m: float | None = None):
    """One scene averaged to cells of ``resolution_m`` (VH as the cross-polarised channel, VV as the co-polarised one) and VV
    also to ``fine_m``, like ``read_gcov`` does for NISAR."""
    from ..biomass.gcov import Backscatter, block_average, to_db
    from .base import make_da

    def layer(address):
        return _window(address, aoi.bounds_in, pad=resolution_m)

    v, x, y, crs, valid = layer(p.extra["co"])
    co, cx, cy = block_average(v, x, y, resolution_m)
    fine = None
    if fine_m:
        small, fx, fy = block_average(v, x, y, fine_m)
        fine = make_da(to_db(small), fx, fy, crs, "fine", "float16")
    del v
    cross = np.full_like(co, np.nan)
    if p.extra.get("cross"):
        v, x, y, _, _ = layer(p.extra["cross"])
        cross, _, _ = block_average(v, x, y, resolution_m)
        del v
    if cross.shape != co.shape:
        raise ValueError(f"{p.name}: its two channels do not match")
    return Backscatter(name=p.name, date=p.date1, hv=make_da(cross, cx, cy, crs, "hv"), hh=make_da(co, cx, cy, crs, "hh"),
                       track=p.track, direction=p.flight_direction, valid_fraction=min(valid, 1.0), fine=fine)
