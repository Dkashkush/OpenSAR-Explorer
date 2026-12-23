# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""NISAR's own pictures for the website and the app, drawn from the arrays that real_pictures.py exports.

    python scripts/radar_pictures.py packs            # all, into site/assets/img
    python scripts/radar_pictures.py packs flood      # only this one

Then run `python scripts/camera_pictures.py app` for the app's smaller copies. The land is NISAR's radar image, tinted
green (bright: villages and trees, dark: fields). The water is what the app finds in it, with the same method and the
same levels as the recorded run: paler where the echo is brighter, which means shallow or patchy water.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from camera_pictures import MORIGAON, OPENING, Frame, save

PEAK = "2026-07-26"


def decibels(v: np.ndarray) -> np.ndarray:
    return np.where(v > 0, v * 0.25 - 35.25, np.nan).astype("float32")


def ramp(x: np.ndarray, *stops: tuple[float, str]) -> np.ndarray:
    """Colours (3, y, x) along ``stops`` = (value, "#rrggbb"), 0-255."""
    at = [s[0] for s in stops]
    rgb = np.array([[int(s[1][i:i + 2], 16) for i in (1, 3, 5)] for s in stops], "float32")
    return np.stack([np.interp(np.nan_to_num(x, nan=at[0]), at, rgb[:, i]) for i in range(3)])


def onto(a: np.ndarray, grid: dict, f: Frame, how: str = "bilinear") -> np.ndarray:
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject

    out = np.full((f.ny, f.nx), np.nan, "float32")
    reproject(a.astype("float32"), out, src_transform=from_origin(grid["x0"], grid["y0"], grid["res"], grid["res"]),
              src_crs=grid["crs"], dst_transform=f.tr, dst_crs=f.crs, resampling=Resampling[how], src_nodata=np.nan,
              dst_nodata=np.nan)
    return out


def flood(packs: Path, out: Path) -> None:
    """Morigaon at the peak of the 2026 monsoon, at 20 m, on the frame of the opening photographs."""
    from scipy.ndimage import gaussian_filter

    from sarcompare.disaster import water as W

    z = np.load(packs / "flood_maps.npz")
    meta = json.loads(str(z["meta"]))
    dates, coarse = meta["dates"], meta["grid"]
    files = [np.load(packs / f"flood_hh_{d}.npz") for d in dates]
    fine = json.loads(str(files[0]["meta"]))["grid"]
    cube = np.stack([decibels(p["hh"]) for p in files])
    known = np.unpackbits(z["permanent"])[:coarse["ny"] * coarse["nx"]].reshape(coarse["ny"], coarse["nx"])
    y = fine["y0"] - (np.arange(fine["ny"]) + 0.5) * fine["res"]
    x = fine["x0"] + (np.arange(fine["nx"]) + 0.5) * fine["res"]
    known = known[np.ix_(np.clip((coarse["y0"] - y) // coarse["res"], 0, coarse["ny"] - 1).astype(int),
                         np.clip((x - coarse["x0"]) // coarse["res"], 0, coarse["nx"] - 1).astype(int))].astype(bool)
    wet = W.water_maps(cube, np.array(meta["levels"]))
    new = W.floods(wet, meta["ref_index"], known)
    k = dates.index(PEAK)
    print(f"land under water on {PEAK}: {new[k].sum() * fine['res'] ** 2 / 1e6:.0f} km² at {fine['res']:.0f} m, "
          f"{meta['by_date'][k]['flood_km2']:.0f} km² in the recorded run")

    f = Frame(MORIGAON, 12.5)
    f = f.part(*(round(v * n) for v, n in zip(OPENING, (f.nx, f.nx, f.ny, f.ny))))
    hh = onto(cube[k], fine, f, "cubic")
    img = ramp(hh, (-17, "#0f241b"), (-12.4, "#2c5540"), (-8.5, "#5d8a5c"), (-4.6, "#b9c99a"), (-1.5, "#faf6e6"))
    calm = gaussian_filter(np.nan_to_num(hh, nan=-15), 1.2)
    for mask, colour in ((new[k], ramp(calm, (-20, "#1b66c2"), (-16.5, "#2c86e2"), (-13, "#7dbdf6"))),
                         (wet[k] & ~new[k], ramp(calm, (-20, "#123c7a"), (-13, "#2a62ad")))):
        edge = gaussian_filter(np.nan_to_num(onto(mask.astype(float), fine, f)), 0.6)
        a = 0.92 * np.clip((edge - 0.3) / 0.4, 0, 1)
        img = img * (1 - a) + colour * a
    img = np.clip(img, 0, 255).astype("uint8")
    save(img, out / "morigaon_radar.webp", 2000, 52)
    save(img, out / "morigaon_radar_small.webp", 1100, 52)


def quake(packs: Path, out: Path) -> None:
    """How far the ground moved in the M7.0 earthquake of 22 October 2026 in eastern Tibet, along the line of sight."""
    from scipy.ndimage import gaussian_filter

    z = np.load(packs / "quake_los.npz")
    seen = z["los"] != -32768
    cm = np.where(seen, z["los"] / 100, 0).astype("float32")
    weight = np.maximum(gaussian_filter(seen.astype("float32"), 1.0), 1e-3)
    cm = gaussian_filter(cm, 1.0) / weight
    img = ramp(cm, (-50, "#14306b"), (-26, "#3f7fd0"), (-7, "#c9dcf1"), (0, "#f7f4ee"), (7, "#f6d5be"), (22, "#e07a45"),
               (42, "#8f1f12"))
    line = np.floor(cm / 5)  # a fine line every 5 cm
    line = (line != np.roll(line, 1, 0)) | (line != np.roll(line, 1, 1))
    img = np.where(line, img * 0.45 + 255 * 0.55, img)
    img = img * (0.5 + 0.5 * np.clip(z["coherence"] / 200 / 0.8, 0, 1))  # steep slopes and rivers keep less of the signal
    img = np.where(seen, img, np.array([222, 226, 228], "float32")[:, None, None])
    save(np.clip(img, 0, 255).astype("uint8")[:, 420:1095, 395:1295], out / "plate_earthquakes.webp", 1200, 72)


PICTURES = {"flood": flood, "quake": quake}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("packs", type=Path, help="folder with the .npz files of the Real pictures workflow")
    ap.add_argument("which", nargs="*", help="default: " + ", ".join(PICTURES))
    ap.add_argument("--out", type=Path, default=Path("site/assets/img"))
    a = ap.parse_args()
    for name in a.which or PICTURES:
        PICTURES[name](a.packs, a.out)


if __name__ == "__main__":
    main()
