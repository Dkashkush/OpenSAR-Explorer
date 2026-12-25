# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""NISAR's own pictures for the website and the app, drawn from the arrays that real_pictures.py exports.

    python scripts/radar_pictures.py packs            # all, into site/assets/img
    python scripts/radar_pictures.py packs flood      # only this one

Then run `python scripts/camera_pictures.py app` for the app's smaller copies. The land is NISAR's radar image, tinted
green (bright: villages and trees, dark: fields). The water is what the app finds in it, with the same method and the
same levels as the recorded run: flood in blue, paler where the echo is brighter, and rice fields being planted in yellow.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from camera_pictures import PLATES, Frame, natural, on, opening_frame, save

PEAK = "2026-07-26"
KOSI = (86.28, 25.70, 86.66, 26.06)  # the box of the recorded run between the embankments
KOSI_BANKS = (86.285, 25.785, 86.525, 26.055)  # its western part, where the river runs between its embankments
KOSI_ARMS = (86.3150, 25.7159, 86.3752, 25.7758)  # river arms 60 to 120 m wide
NO_DATA = np.array([222, 226, 228], "float32")[:, None, None]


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


def plate(name: str) -> Frame:
    """The frame of one of the camera's pictures."""
    bbox, _, res, _ = PLATES[name]
    return Frame(bbox, res)


def show(img: np.ndarray, name: str, out: Path) -> None:
    save(np.clip(img, 0, 255).astype("uint8"), out / f"map_{name}.webp", 1200, 60)


def ground(hh: np.ndarray) -> np.ndarray:
    """NISAR's radar image in greens: fields dark, villages, roads and trees bright."""
    return ramp(hh, (-17, "#0f241b"), (-12.4, "#2c5540"), (-8.5, "#5d8a5c"), (-4.6, "#b9c99a"), (-1.5, "#faf6e6"))


def land_and_water(hh, flooded, fields, known, grid, f, blur) -> np.ndarray:
    """The radar image in greens, and over it the flooded land, the rice fields being planted, the rivers and lakes."""
    img = ground(hh)
    calm = blur(np.nan_to_num(hh, nan=-15), 1.2)
    for mask, colour in ((fields, ramp(calm, (-20, "#d9a520"), (-13, "#f4cf62"))),
                         (flooded, ramp(calm, (-20, "#1b66c2"), (-16.5, "#2c86e2"), (-13, "#7dbdf6"))),
                         (known, ramp(calm, (-20, "#123c7a"), (-13, "#2a62ad")))):
        edge = blur(np.nan_to_num(onto(mask.astype(float), grid, f)), 0.6)
        a = 0.92 * np.clip((edge - 0.3) / 0.4, 0, 1)
        img = img * (1 - a) + colour * a
    return img


def flood(packs: Path, out: Path) -> None:
    """Morigaon at the peak of the 2026 monsoon, on the frame of the opening photographs."""
    from scipy.ndimage import gaussian_filter

    z = np.load(packs / "flood_maps.npz")
    meta, shape = json.loads(str(z["meta"])), tuple(int(v) for v in z["shape"])
    k = meta["dates"].index(PEAK)
    water, flooded, fields = (np.unpackbits(z[n])[:int(np.prod(shape))].reshape(shape)[k].astype(bool)
                              for n in ("water", "flood", "rice"))
    image = np.load(packs / f"flood_hh_{PEAK}.npz")
    f = opening_frame()
    hh = onto(decibels(image["hh"]), json.loads(str(image["meta"]))["grid"], f, "cubic")
    img = land_and_water(hh, flooded, fields, water & ~flooded & ~fields, meta["grid"], f, gaussian_filter)
    img = np.clip(img, 0, 255).astype("uint8")
    save(img, out / "morigaon_radar.webp", 2000, 52)
    save(img, out / "morigaon_radar_small.webp", 1100, 52)


def quake(packs: Path, out: Path) -> None:
    """How far the ground moved in the M7.0 earthquake of 22 October 2026 in eastern Tibet, along the line of sight."""
    from scipy.ndimage import gaussian_filter

    z = np.load(packs / "quake_los.npz")
    grid, seen = json.loads(str(z["meta"]))["grid"], z["los"] != -32768
    weight = np.maximum(gaussian_filter(seen.astype("float32"), 1.0), 1e-3)
    cm = gaussian_filter(np.where(seen, z["los"] / 100, 0).astype("float32"), 1.0) / weight
    f = plate("earthquakes")
    line = np.floor(cm / 5)  # a fine line every 5 cm
    line = (line != np.roll(line, 1, 0)) | (line != np.roll(line, 1, 1))
    cm, line, seen, coh = (onto(a, grid, f) for a in (cm, line.astype(float), seen.astype(float), z["coherence"] / 160))
    img = ramp(cm, (-50, "#14306b"), (-26, "#3f7fd0"), (-7, "#c9dcf1"), (0, "#f7f4ee"), (7, "#f6d5be"), (22, "#e07a45"),
               (42, "#8f1f12"))
    img += (255 - img) * 0.55 * np.nan_to_num(line)
    img *= 0.5 + 0.5 * np.clip(np.nan_to_num(coh), 0, 1)  # steep slopes and rivers keep less of the signal: the relief shows
    show(np.where(np.nan_to_num(seen) > 0.5, img, NO_DATA), "earthquakes", out)


def motion(packs: Path, out: Path) -> None:
    """How fast Mexico City sinks: the vertical rate of October 2025 to February 2026, from both flight directions."""
    z = np.load(packs / "motion_rates.npz")
    mm = np.where(z["nisar"] == -32768, np.nan, z["nisar"]).astype("float32")
    v = onto(mm, json.loads(str(z["meta"]))["grid"], plate("ground_motion"), "bilinear")
    img = ramp(v, (-330, "#5c0f0c"), (-230, "#b8361a"), (-120, "#ee9a63"), (-35, "#f8e3cf"), (15, "#f1f4f4"), (80, "#b9d6ec"))
    show(np.where(np.isfinite(v), img, NO_DATA), "ground_motion", out)


def forest(packs: Path, out: Path) -> None:
    """Above-ground biomass at Dehing Patkai, June to November 2026 (the darkest green is where the radar saturates)."""
    z = np.load(packs / "forest_biomass.npz")
    t = np.where(z["agb"] == 65535, np.nan, z["agb"]).astype("float32")
    v = onto(np.nan_to_num(t), json.loads(str(z["meta"]))["grid"], plate("forests"), "cubic")
    show(ramp(v, (0, "#f1e8c8"), (45, "#c3d596"), (95, "#6faa62"), (150, "#1f6340")), "forests", out)


def stay(packs: Path, out: Path) -> None:
    """How long the land near Morigaon was flooded, June to November 2026: the darker the blue, the longer. Rice fields
    being planted are yellow."""
    from scipy.ndimage import gaussian_filter

    from sarcompare.disaster.water import duration_days

    z = np.load(packs / "flood_maps.npz")
    meta, shape = json.loads(str(z["meta"])), tuple(int(v) for v in z["shape"])
    grid, f = meta["grid"], plate("floods")
    flood, rice = (np.unpackbits(z[k])[:int(np.prod(shape))].reshape(shape).astype(bool) for k in ("flood", "rice"))
    known = np.unpackbits(z["normal"])[:shape[1] * shape[2]].reshape(shape[1:]).astype(bool)  # of the first track
    days = duration_days(flood, meta["dates"])
    fine = np.load(packs / "flood_hh_2026-08-19.npz")
    img = ground(onto(decibels(fine["hh"]), json.loads(str(fine["meta"]))["grid"], f, "cubic"))
    near = gaussian_filter(np.where(days > 0, days, 0).astype("float32"), 1.0) / np.maximum(
        gaussian_filter((days > 0).astype("float32"), 1.0), 1e-3)
    blue = ramp(onto(near, grid, f), (12, "#9fcdf9"), (30, "#58a5ef"), (55, "#2277d2"), (110, "#174f9f"))
    navy, yellow = (np.array(c, "float32")[:, None, None] for c in ((18, 52, 108), (236, 193, 74)))
    for mask, colour in ((rice.any(0) & ~known, yellow), (days > 0, blue), (known & ~(days > 0), navy)):
        edge = gaussian_filter(np.nan_to_num(onto(mask.astype(float), grid, f)), 0.8)
        a = 0.94 * np.clip((edge - 0.3) / 0.4, 0, 1)
        img = img * (1 - a) + colour * a
    show(img, "floods", out)


def wayanad(packs: Path, out: Path) -> None:
    """The hills of Wayanad in NISAR's forest signal: the bare track of the July 2024 landslide stays dark."""
    from scipy.ndimage import gaussian_filter

    z = np.load(packs / "wayanad_hv.npz")
    v = onto(decibels(z["hv"]), json.loads(str(z["meta"]))["grid"], plate("landslides"), "bilinear")
    seen = np.isfinite(v)  # the pass ends just west of the hills, and cliffs hide ground from the radar
    v = gaussian_filter(np.where(seen, v, -11), 1.6)
    img = ramp(v, (-20, "#5b3921"), (-16.5, "#ab7747"), (-14, "#e0c592"), (-12.2, "#a6bf80"), (-10.9, "#5d9a64"),
               (-9.4, "#2e6d49"), (-7, "#173f2c"))
    show(np.where(seen, img, NO_DATA), "landslides", out)


def channels(packs: Path, out: Path) -> None:
    """River arms of the Kosi on 18 October 2026: by camera, and the water that the app found in NISAR's image of that day."""
    from scipy.ndimage import gaussian_filter

    day = "2026-10-18"
    z = np.load(packs / "kosi_river_maps.npz")
    meta, shape = json.loads(str(z["meta"])), tuple(int(v) for v in z["shape"])
    water = np.unpackbits(z["water"])[:int(np.prod(shape))].reshape(shape)[meta["dates"].index(day)]
    f = Frame(KOSI_ARMS, 10)
    photo = natural(on(day, KOSI_ARMS), f)
    edge = gaussian_filter(np.nan_to_num(onto(water, meta["grid"], f)), 0.6)
    a = np.clip((edge - 0.3) / 0.4, 0, 1)
    found = (photo * 0.5 + 105) * (1 - a) + np.array([36, 132, 226])[:, None, None] * a
    save(photo, out / "kosi_photo.webp", 600, 66)
    save(np.clip(found, 0, 255).astype("uint8"), out / "kosi_water.webp", 600, 66)


def crest(packs: Path, out: Path) -> None:
    """The Kosi in September 2026: by the first track on the 24th, by the second on the 26th, and by camera on the 28th. The
    whole box side by side for docs/real-data-results.md, and the part between the embankments, one by one, for the website.
    Needs the tracks-kosi files as well."""
    from scipy.ndimage import gaussian_filter

    z = np.load(packs / "kosi_river_maps.npz")
    meta, shape = json.loads(str(z["meta"])), tuple(int(v) for v in z["shape"])
    water, flooded, fields = (np.unpackbits(z[n])[:int(np.prod(shape))].reshape(shape).astype(bool)
                              for n in ("water", "flood", "rice"))

    def three(f: Frame) -> list[np.ndarray]:
        found = []
        for day, track in (("2026-09-24", 98), ("2026-09-26", 120)):
            k, image = meta["dates"].index(day), np.load(packs / f"track_river_{track:03d}_{day}.npz")
            hh = onto(decibels(image["hh"]), json.loads(str(image["meta"]))["grid"], f)
            known = water[k] & ~flooded[k] & ~fields[k]
            found.append(land_and_water(hh, flooded[k], fields[k], known, meta["grid"], f, gaussian_filter))
        return [np.clip(p, 0, 255).astype("uint8") for p in (*found, natural(on("2026-09-28", KOSI), f, 1.6))]

    a, b, c = three(Frame(KOSI, 20))
    gap = np.full((3, a.shape[1], 40), 255, "uint8")
    save(np.concatenate([a, gap, b, gap, c], axis=2), Path("docs") / "kosi-september.webp", 1800, 62)
    for name, picture in zip(("24", "26", "28"), three(Frame(KOSI_BANKS, 20))):
        save(picture, out / f"kosi_sep{name}.webp", 800, 45)


PICTURES = {"flood": flood, "stay": stay, "channels": channels, "crest": crest, "wayanad": wayanad, "quake": quake,
            "motion": motion, "forest": forest}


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
