# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Search ASF for Sentinel-1 backscatter images (OPERA RTC-S1) over an area: which tracks, dates and satellites there are, how
much of the area each pass covers, and what one pass holds and how long it takes to read.

    python scripts/inspect_s1.py --bbox 92.10 26.10 92.50 26.40 --start 2026-06-01 --end 2026-11-30

Used to check the files before writing a reader. Needs an Earthdata login (EARTHDATA_TOKEN), like the rest of the app.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def refusal(url: str, session) -> None:
    """When the server refuses a file: the kind of error and the page it sends people to. Logs of this repository are public, so
    nothing else of the answer is printed: it could name the account."""
    import re

    r = session.get(url, headers={"Range": "bytes=0-0"}, timeout=60, stream=True)
    print("the first file:", [(x.status_code, x.url.split("?")[0].split("/")[2]) for x in [*r.history, r]])
    if r.status_code in (200, 206):
        return
    body = r.raw.read(20000, decode_content=True).decode("utf-8", "replace")
    print("   links in the answer:", sorted({u.split("&")[0] for u in re.findall(r"https?://[^\"'<> ]+", body) if "earthdata" in u})[:6])
    print("   known words in it:", [w for w in ("EULA", "eula", "approve", "authorize", "Authorized", "expired", "Access Denied",
                                               "Could not", "do not have", "permission") if w in body])
    token = session.headers.get("Authorization", "").split(" ")[-1]
    q = session.post(f"https://urs.earthdata.nasa.gov/oauth/tokens/user?client_id={getattr(session, 'edl_client_id', '')}",
                     data={"token": token}, timeout=30)
    try:
        said = {k: v for k, v in q.json().items() if k in ("error", "error_description", "resolution_url", "status_code")}
    except ValueError:
        said = {}
    print("   Earthdata about ASF's application:", q.status_code, said)


def planetary(bbox, start: str, end: str) -> None:
    """The same satellite at Microsoft's Planetary Computer (Sentinel-1 RTC, 10 m): is it open to everybody, and up to date?"""
    import requests

    api = "https://planetarycomputer.microsoft.com/api"
    for name in ("sentinel-1-rtc", "sentinel-1-grd"):
        r = requests.post(f"{api}/stac/v1/search", timeout=60, json=dict(collections=[name], bbox=list(bbox), limit=250,
                                                                         datetime=f"{start}T00:00:00Z/{end}T23:59:59Z"))
        if r.status_code != 200:
            print(f"{name}: search answered HTTP {r.status_code}")
            continue
        items = r.json()["features"]
        rows = defaultdict(list)
        for i in items:
            q = i["properties"]
            rows[(q.get("sat:relative_orbit"), q.get("sat:orbit_state"))].append(f"{q['datetime'][5:10]} {i['id'][:3]}")
        print(f"{name}: {len(items)} images", {k: sorted(set(v)) for k, v in rows.items()})
        t = requests.get(f"{api}/sas/v1/token/{name}", timeout=60)
        print(f"   access without an account: HTTP {t.status_code}", t.text[:160] if t.status_code != 200 else "open")
        if t.status_code != 200 or not items:
            continue
        import rasterio
        from rasterio.warp import transform_bounds
        from rasterio.windows import from_bounds

        t0 = time.time()
        href = items[0]["assets"]["vv"]["href"]
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"), rasterio.open(f"/vsicurl/{href}?{t.json()['token']}") as src:
            print("  ", {k: v for k, v in src.profile.items() if k != "transform"}, src.transform[:6] if src.crs else "no projection")
            if src.crs:
                win = from_bounds(*transform_bounds("EPSG:4326", src.crs, *bbox), src.transform)
                v = src.read(1, window=win, boundless=True, fill_value=0)
                import numpy as np

                ok = np.isfinite(v) & (v > 0)
                print(f"   window {v.shape} in {time.time() - t0:.0f} s, valid {ok.mean():.0%}, dB percentiles",
                      np.percentile(10 * np.log10(v[ok]), [1, 10, 50, 90, 99]).round(1) if ok.any() else None)


def main() -> None:
    import asf_search as asf
    import numpy as np
    import rasterio
    from rasterio.io import MemoryFile
    from rasterio.windows import from_bounds
    from shapely.geometry import box, shape
    from shapely.ops import unary_union

    from sarcompare.aoi import AOI
    from sarcompare.download import make_session
    from sarcompare.remote import probe

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bbox", nargs=4, type=float, required=True)
    ap.add_argument("--start")
    ap.add_argument("--end")
    a = ap.parse_args()
    aoi, area = AOI.parse(list(a.bbox)), box(*a.bbox)
    if a.start and a.end:
        planetary(a.bbox, a.start, a.end)
    t = time.time()
    found = asf.search(dataset="OPERA-S1", processingLevel="RTC", intersectsWith=aoi.wkt, start=a.start, end=a.end,
                       maxResults=5000)
    print(f"{len(found)} burst images found in {time.time() - t:.0f} s")
    if not found:
        return
    p = found[0].properties
    print("one of them:", {k: v for k, v in p.items() if k not in ("additionalUrls", "s3Urls")})
    print("its files:", [u.rsplit("/", 1)[-1] for u in [p["url"], *p["additionalUrls"]]], "\n")

    passes = defaultdict(list)
    for r in found:
        q = r.properties
        passes[(q["pathNumber"], q["flightDirection"], str(q["startTime"])[:10])].append(r)
    tracks = defaultdict(list)
    for (track, way, day), group in sorted(passes.items(), key=lambda kv: kv[0][2]):
        cover = unary_union([shape(r.geometry) for r in group]).intersection(area).area / area.area
        bursts = {r.properties["operaBurstID"] for r in group}
        sats = {r.properties["platform"] for r in group}
        tracks[(track, way)].append((day, len(bursts), len(group), cover, sats))
    for (track, way), rows in sorted(tracks.items(), key=lambda kv: -len(kv[1])):
        print(f"track {track} {way}: {len(rows)} passes, median cover {np.median([r[3] for r in rows]):.0%}")
        print("   " + ", ".join(f"{d[5:]} {'/'.join(s[-2:] for s in sorted(sats))} {n} bursts" + (f" ({m} files)" if m != n else "")
                               + (f" {c:.0%}" if c < 0.995 else "") for d, n, m, c, sats in rows))

    # one pass of the track that covers most: how the files look and how long they take
    best = max(tracks, key=lambda k: (round(np.median([r[3] for r in tracks[k]]), 1), len(tracks[k])))
    day = tracks[best][len(tracks[best]) // 2][0]
    group = passes[(*best, day)]
    print(f"\nreading track {best[0]} {best[1]} of {day}: {len(group)} bursts")
    session = make_session()
    urls = [u for r in group for u in [r.properties["url"], *r.properties["additionalUrls"]] if u.lower().endswith(".tif")]
    urls = sorted(set(urls))
    print(len(urls), "tif files, for example", urls[:3])
    refusal(urls[0], session)

    def fetch(u):
        t0 = time.time()
        final, size = probe(u, session)
        t1 = time.time()
        import requests

        data = requests.get(final, timeout=120, headers={} if final != u else dict(session.headers)).content
        return u, data, size, t1 - t0, time.time() - t1

    t = time.time()
    with ThreadPoolExecutor(8) as pool:
        files = list(pool.map(fetch, urls))
    print(f"all {len(files)} files, {sum(f[2] for f in files) / 1e6:.0f} MB, in {time.time() - t:.0f} s with 8 connections; one file: "
          f"login and redirect {np.median([f[3] for f in files]):.1f} s, reading {np.median([f[4] for f in files]):.1f} s, "
          f"{np.median([f[2] for f in files]) / 1e6:.1f} MB")
    for u, data, size, *_ in files[:3]:
        with MemoryFile(data) as m, m.open() as src:
            print("\n" + u.rsplit("/", 1)[-1], f"{size / 1e6:.1f} MB")
            print("  ", dict(src.profile), "overviews", src.overviews(1))
            print("   tags", {k: str(v)[:90] for k, v in src.tags().items()})
            v = src.read(1)
            if v.dtype.kind == "f":
                ok = np.isfinite(v) & (v > 0)
                print(f"   valid {ok.mean():.0%}; dB percentiles 1, 10, 50, 90, 99:",
                      np.percentile(10 * np.log10(v[ok]), [1, 10, 50, 90, 99]).round(1))
            else:
                print("   values", dict(zip(*(x.tolist() for x in np.unique(v, return_counts=True)))))
    # how much of a burst file lies over the area
    inside = []
    for u, data, *_ in files:
        if u.endswith("_VV.tif"):
            with MemoryFile(data) as m, m.open() as src:
                w, s, e, n = aoi.bounds_in(str(src.crs))
                win = from_bounds(w, s, e, n, src.transform).intersection(rasterio.windows.Window(0, 0, src.width, src.height)) \
                    if not (e < src.bounds.left or w > src.bounds.right or n < src.bounds.bottom or s > src.bounds.top) else None
                inside.append((u.split("_")[3], str(src.crs), src.shape, 0 if win is None else round(win.width * win.height / src.width / src.height, 2)))
    print("\nburst, projection, size, share of the file over the area:", inside)
    # the same through GDAL's own remote reading, only the window
    t = time.time()
    vv = [u for u in urls if u.endswith("_VV.tif")]

    def window(u):
        final, _ = probe(u, session)
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MULTIRANGE="YES", VSI_CACHE="YES"), \
                rasterio.open(f"/vsicurl?use_head=no&list_dir=no&url={requests_quote(final)}") as src:
            w, s, e, n = aoi.bounds_in(str(src.crs))
            win = from_bounds(w, s, e, n, src.transform).round_offsets().round_lengths()
            win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
            return src.read(1, window=win).shape

    from urllib.parse import quote as requests_quote

    try:
        with ThreadPoolExecutor(8) as pool:
            shapes = list(pool.map(window, vv))
        print(f"only the windows of the {len(vv)} VV files through GDAL: {time.time() - t:.0f} s, {shapes}")
    except Exception as e:  # just a measurement
        print("reading windows through GDAL failed:", str(e)[:300])


if __name__ == "__main__":
    main()
