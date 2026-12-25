# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Real camera pictures (Sentinel-2) of the places on the website and the app's Home page.

Sentinel-2 L2A images are free and need no account: they are read here from the public "sentinel-cogs" bucket on
AWS, only the part over each place. Credit: "Contains modified Copernicus Sentinel data 2025-2026".

    python scripts/camera_pictures.py                       # every picture, into site/assets/img
    python scripts/camera_pictures.py earthquakes season    # only these
    python scripts/camera_pictures.py app                   # the app's smaller copies (static/img), from those
    python scripts/camera_pictures.py --log camera.json     # what the camera saw of Morigaon, pass by pass

The colours are the red, green and blue bands put through one tone curve that keeps the texture of cloud and snow.
Nothing is added or taken away. NISAR's own pictures of the same frames come from radar_pictures.py.

"Ground seen" is the share of the place that Sentinel-2's own scene classification marks as neither cloud, thin
cirrus nor cloud shadow, counted over the place itself and not over the whole 110 km tile.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from pathlib import Path

import numpy as np

BUCKET = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/"
GDAL = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_TIMEOUT="60",
            GDAL_HTTP_MAX_RETRY="3")
MORIGAON = (92.10, 26.10, 92.50, 26.40)  # the box of the recorded flood run
SEASON = ("2026-06-01", "2026-12-01")
CLOUDY_DAY = "2026-07-24"  # two days before NISAR's image of the flood at its peak: no clear ground anywhere
DRY_DAY = "2026-11-13"
OPENING = (0.0, 0.44, 0.325, 0.677)  # the part of the box on the opening picture (west, east, north, south edges, 0-1)
BAND = (0.44, 0.74)  # the rows of the box on the picture made of every pass of the season
# name: (west, south, east, north), date (the clearest complete image of its period), metres per pixel, brightness
PLATES = {
    "floods": ((92.292, 26.103, 92.484, 26.217), "2026-08-13", 16, 1.75),
    "landslides": ((76.098, 11.450, 76.202, 11.520), "2026-12-01", 10, 2.00),
    "earthquakes": ((93.465, 32.155, 94.225, 32.640), "2026-10-27", 60, 0.95),
    "ground_motion": ((-99.202, 19.376, -98.959, 19.538), "2025-11-01", 21, 1.40),
    "forests": ((95.505, 27.205, 95.795, 27.395), "2026-10-18", 24, 1.80),
}
SPLIT = {"floods": 0.42, "ground_motion": 0.36, "forests": 0.36}  # the app's cards: where NISAR's side begins


# ---------------------------------------------------------------------- finding images
def utm_zone(lon: float) -> int:
    return int((lon + 180) // 6) + 1


def squares(bbox) -> list[tuple[int, str, str]]:
    """(UTM zone, latitude band, 100 km square) of the Sentinel-2 tiles over a lon/lat box (northern hemisphere)."""
    from pyproj import Transformer

    w, s, e, n = bbox
    zone = utm_zone((w + e) / 2)
    tr = Transformer.from_crs("EPSG:4326", f"EPSG:326{zone:02d}", always_xy=True)
    cols = {1: "ABCDEFGH", 2: "JKLMNPQR", 0: "STUVWXYZ"}[zone % 3]
    rows, bands = "ABCDEFGHJKLMNPQRSTUV", "CDEFGHJKLMNPQRSTUVWX"
    out = []
    for lon in (w, e):
        for lat in (s, n):
            x, y = tr.transform(lon, lat)
            sq = cols[int(x // 1e5) - 1] + rows[(int(y // 1e5) + (5 if zone % 2 == 0 else 0)) % 20]
            top = tr.transform((w + e) / 2, lat)[1] // 1e5 * 1e5 + 1e5  # a tile is named after the band of its centre
            for b in {bands[int((lat + 80) // 8)], bands[int((lat + 80 + 0.5) // 8)] if top else ""}:
                if (zone, b, sq) not in out:
                    out.append((zone, b, sq))
    return out


def listing(prefix: str) -> list[str]:
    import requests

    r = requests.get(BUCKET, params={"list-type": 2, "prefix": prefix, "delimiter": "/", "max-keys": 1000}, timeout=40)
    r.raise_for_status()
    return [x.rstrip("/").split("/")[-1] for x in re.findall(r"<CommonPrefixes><Prefix>([^<]+)</Prefix>", r.text)]


def images(bbox, first: str, last: str) -> dict[date, list[str]]:
    """Sentinel-2 images over the box, by date: {date: [folder on the bucket, ...]}."""
    d0, d1 = date.fromisoformat(first), date.fromisoformat(last)
    months = sorted({(y, m) for y in range(d0.year, d1.year + 1) for m in range(1, 13)
                     if (d0.year, d0.month) <= (y, m) <= (d1.year, d1.month)})
    prefixes = [f"sentinel-s2-l2a-cogs/{z}/{b}/{sq}/{y}/{m}/" for z, b, sq in squares(bbox) for y, m in months]
    out: dict[date, list[str]] = {}
    with ThreadPoolExecutor(12) as ex:
        for pre, names in zip(prefixes, ex.map(listing, prefixes)):
            for name in names:
                d = datetime.strptime(name.split("_")[2], "%Y%m%d").date()
                if d0 <= d <= d1:
                    out.setdefault(d, []).append(pre + name)
    return dict(sorted(out.items()))


# ---------------------------------------------------------------------- reading them
class Frame:
    """The box on a north-up UTM grid of ``res`` metres."""

    def __init__(self, bbox, res: float):
        from rasterio.transform import from_origin
        from rasterio.warp import transform_bounds

        self.crs = f"EPSG:326{utm_zone((bbox[0] + bbox[2]) / 2):02d}"
        self.b = transform_bounds("EPSG:4326", self.crs, *bbox, densify_pts=21)
        self.nx, self.ny = round((self.b[2] - self.b[0]) / res), round((self.b[3] - self.b[1]) / res)
        self.tr, self.res = from_origin(self.b[0], self.b[3], res, res), res

    def part(self, x0: int, x1: int, y0: int, y1: int) -> Frame:
        """The same grid, only these columns and rows."""
        from copy import copy

        from rasterio.transform import Affine

        f = copy(self)
        f.nx, f.ny, f.tr = x1 - x0, y1 - y0, self.tr * Affine.translation(x0, y0)
        return f


def read(folder: str, band: str, f: Frame, how: str = "average") -> np.ndarray:
    import rasterio
    import rasterio.errors
    from rasterio.enums import Resampling
    from rasterio.warp import reproject

    for attempt in range(3):
        out = np.zeros((f.ny, f.nx), "float32")
        try:
            # a failed address is remembered as missing, so a retry asks for the same file under another one
            again = f"?again={attempt}.tif" if attempt else ""
            with rasterio.Env(**GDAL), rasterio.open(f"/vsicurl/{BUCKET}{folder}/{band}.tif{again}") as src:
                reproject(rasterio.band(src, 1), out, dst_transform=f.tr, dst_crs=f.crs, resampling=Resampling[how],
                          src_nodata=0, dst_nodata=0)
            return out
        except rasterio.errors.RasterioError:  # a dropped connection
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def scene_classes(folders: list[str], f: Frame) -> np.ndarray:
    out = np.zeros((f.ny, f.nx), "float32")
    for folder in folders:
        try:
            a = read(folder, "SCL", f, "nearest")
        except Exception:  # an image that is listed but not readable: use the others
            continue
        out = np.where(out == 0, a, out)
    return out


def seen_log(bbox, found: dict[date, list[str]]) -> list[dict]:
    """Per date: how much of the box was photographed, and how much of that was ground the camera could see."""
    f = Frame(bbox, 200.0)

    def one(d):
        c = scene_classes(found[d], f)
        n = max(int((c > 0).sum()), 1)
        share = {k: float(np.isin(c, v).sum() / n) for k, v in
                 (("cloud", (8, 9)), ("haze", (10,)), ("shadow", (3,)))}
        return dict(date=str(d), photographed=round(n / c.size, 3), ground=round(max(0.0, 1 - sum(share.values())), 3),
                    **{k: round(v, 3) for k, v in share.items()})

    with ThreadPoolExecutor(8) as ex:
        return list(ex.map(one, found))


def mosaic(folders: list[str], band: str, f: Frame, how: str = "average") -> np.ndarray:
    out = np.zeros((f.ny, f.nx), "float32")
    with ThreadPoolExecutor(4) as ex:
        for a in ex.map(lambda p: read(p, band, f, how), folders):
            out = np.where(out == 0, a, out)
    return out


def natural(folders: list[str], f: Frame, gain: float = 1.35, gamma: float = 0.78, knee: float = 0.72) -> np.ndarray:
    """Natural colour, 0-255: land as the eye would see it, and a soft shoulder that keeps the texture of cloud."""
    with ThreadPoolExecutor(3) as ex:
        r = np.stack(list(ex.map(lambda b: mosaic(folders, b, f), ("B04", "B03", "B02"))))
    v = (np.maximum(r / 10000 - 0.008, 0) * gain / 0.3558) ** gamma
    v = np.where(v < knee, v, knee + (1 - knee) * (1 - np.exp(-(v - knee) / (1 - knee) / 1.9)))
    grey = v.mean(axis=0, keepdims=True)
    return (np.clip(grey + (v - grey) * 1.08, 0, 1) * 255).round().astype("uint8")


def water(folders: list[str], f: Frame) -> tuple[np.ndarray, np.ndarray]:
    """(water, ground the camera could see): the modified water index (green against short-wave infrared) above 0."""
    with ThreadPoolExecutor(3) as ex:
        green, swir, cls = ex.map(lambda a: mosaic(folders, a[0], f, a[1]),
                                  (("B03", "average"), ("B11", "average"), ("SCL", "nearest")))
    seen = (cls > 0) & ~np.isin(cls, (3, 8, 9, 10))
    return ((green - swir) / np.maximum(green + swir, 1) > 0) & seen, seen


def save(rgb: np.ndarray, path: Path, width: int, quality: int = 60) -> None:
    from PIL import Image

    im = Image.fromarray(np.moveaxis(rgb, 0, 2))
    if im.width != width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, quality=quality, **(dict(method=6) if path.suffix == ".webp" else dict(optimize=True)))
    print(f"  {path} {im.size} {path.stat().st_size / 1000:.0f} kB", flush=True)


# ---------------------------------------------------------------------- the pictures
def on(day: str, bbox=MORIGAON) -> list[str]:
    return images(bbox, day, day)[date.fromisoformat(day)]


def plate(name: str, out: Path) -> None:
    bbox, day, res, gain = PLATES[name]
    save(natural(on(day, bbox), Frame(bbox, res), gain), out / f"plate_{name}.webp", 1200)


def opening_frame() -> Frame:
    """The frame of the opening pictures, 2000 pixels wide."""
    whole = Frame(MORIGAON, 20.0)
    f = Frame(MORIGAON, whole.nx * 20.0 * (OPENING[1] - OPENING[0]) / 2000)
    return f.part(*(round(v * n) for v, n in zip(OPENING, (f.nx, f.nx, f.ny, f.ny))))


def opening(out: Path) -> None:
    """Morigaon two days before NISAR's image of the flood at its peak, and in the dry season (NISAR's own image of the
    same frame comes from radar_pictures.py)."""
    f = opening_frame()
    for name, day, gain, q in (("cloud", CLOUDY_DAY, 1.75, 84), ("dry", DRY_DAY, 1.5, 50)):
        picture = natural(on(day), f, gain)
        save(picture, out / f"morigaon_{name}.webp", 2000, q)
        save(picture, out / f"morigaon_{name}_small.webp", 1100, q)


def season(out: Path) -> None:
    """One picture of the place made of every complete camera pass of the season, laid along the calendar.

    The land runs west to east and the season runs with it: each stripe is that part of the land, photographed on
    the pass nearest to that date.
    """
    f = Frame(MORIGAON, 20.0)
    found = images(MORIGAON, *SEASON)
    days = [date.fromisoformat(c["date"]) for c in seen_log(MORIGAON, found) if c["photographed"] > 0.98]
    first, last = (date.fromisoformat(d) for d in SEASON)
    where = [(d - first).days / (last - first).days for d in days]
    edges = [0.0, *((a + b) / 2 for a, b in zip(where, where[1:])), 1.0]
    cols = [round(e * f.nx) for e in edges]
    rows = [round(v * f.ny) for v in BAND]
    with ThreadPoolExecutor(8) as ex:
        stripes = ex.map(lambda i: natural(found[days[i]], f.part(cols[i], cols[i + 1], *rows)), range(len(days)))
        save(np.concatenate(list(stripes), axis=2), out / "season.webp", f.nx, 58)


def app(out: Path, to: Path = Path("static/img")) -> None:
    """Smaller copies for the app, and stills of the split pictures: the photograph on the left, NISAR's beside it."""
    from PIL import Image

    def small(im: Image.Image, name: str, width: int = 900) -> None:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
        im.save(to / name, quality=60, method=6)

    to.mkdir(parents=True, exist_ok=True)
    for f in out.glob("demo_*.webp"):
        small(Image.open(f), f.name)
    for name, cut in SPLIT.items():
        photo, radar = (Image.open(out / f"{k}_{name}.webp").convert("RGB") for k in ("plate", "map"))
        small(photo, f"plate_{name}.webp")
        x = round(photo.width * cut)
        photo.paste(radar.resize(photo.size).crop((x, 0, *photo.size)), (x, 0))
        photo.paste((255, 255, 255), (x - 2, 0, x + 3, photo.height))
        small(photo, f"split_{name}.webp")
    cloud, flood = (Image.open(out / f"morigaon_{n}.webp") for n in ("cloud", "radar"))
    w, h, split = cloud.width, 940, cloud.width // 2  # in the middle, so it stays there however the page crops it
    top = 150
    still = cloud.crop((0, top, w, top + h))
    still.paste(flood.crop((split, top, w, top + h)), (split, 0))
    still.paste((255, 255, 255), (split - 2, 0, split + 2, h))
    still.save(to / "home.webp", quality=58, method=6)
    cloud.crop((700, 0, 1500, 1100)).save(to / "home_cloud.webp", quality=50, method=6)
    flood.crop((760, 380, 1660, 1010)).save(to / "home_flood.webp", quality=56, method=6)
    print(f"  {to}: {sum(f.stat().st_size for f in to.glob('*')) / 1000:.0f} kB in all", flush=True)


def log(path: Path) -> None:
    """What the camera saw on every pass of the season, and the land under water on the clear, haze-free ones.

    Thin haze over the whole scene is not flagged as cloud, but it raises green against short-wave infrared and
    makes dry land read as water. It shows in blue light: on a haze-free photo the darkest twentieth of the ground
    (dense trees) reflects less than 5 % of it.
    """
    found = images(MORIGAON, *SEASON)
    passes = [c for c in seen_log(MORIGAON, found) if c["photographed"] > 0.98]
    f = Frame(MORIGAON, 20.0)
    km2 = f.nx * f.ny * f.res**2 / 1e6
    clear = [c for c in passes if c["ground"] >= 0.75]

    coarse = Frame(MORIGAON, 100.0)

    def measure(c):
        folders = found[date.fromisoformat(c["date"])]
        ground = np.isin(scene_classes(folders, coarse), (2, 4, 5, 6, 7, 11))
        c["darkest_blue"] = round(float(np.percentile(mosaic(folders, "B02", coarse)[ground], 5)) / 10000, 3)
        if c["darkest_blue"] < 0.05:
            wet, seen = water(folders, f)
            c["water_km2"] = round(float(wet.sum() / seen.sum()) * km2, 1)

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(measure, clear))
    path.write_text(json.dumps(dict(place="Morigaon", bbox=MORIGAON, area_km2=round(km2), passes=passes), indent=1)
                    + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", nargs="*", help="default: all of opening, season, " + ", ".join(PLATES) + ", app")
    ap.add_argument("--out", default="site/assets/img")
    ap.add_argument("--log", help="only write what the camera saw of Morigaon, pass by pass, to this file")
    a = ap.parse_args()
    if a.log:
        return log(Path(a.log))
    for name in a.what or ["opening", "season", *PLATES, "app"]:
        {"opening": opening, "season": season, "app": app}.get(name, lambda out, n=name: plate(n, out))(Path(a.out))


if __name__ == "__main__":
    main()
