# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Checks the app's flood maps of Morigaon and the Kosi against Sentinel-2 photographs, cell by cell (20 m).

    python scripts/compare_camera.py packs                 # folder with the maps that the Real pictures workflow exports
    python scripts/compare_camera.py packs kosi-river      # only this place

The photographs were picked by a rule, not by their result: for each NISAR pass the nearest one within six days that shows at
least a quarter of the ground, with little haze. On the ground that the camera could see:

* What counts as wet in the photograph. Water: green light above short-wave infrared (B03, B11). Plants in water: green land
  whose moisture index is at least as high as its greenness (LSWI + 0.05 >= EVI, the test for flooded rice of Xiao et al.
  2005). It holds from July to September; later, ripe crops pass it too.
* How much of the camera's clear water NISAR finds, by the width of the water.
* How much of the land that the app calls flooded (rivers, lakes and rice planting left out) is water, plants in water, or
  beside some, against all dry land. The same for its weaker class, possible water under plants, against other land within
  200 m of water.
* How green the fields are that the app takes for rice planting on 26 July, against the flooded and the dry land.

Haze brightens blue most and can make dry land read as water. So the blue light of the darkest twentieth of the ground above
1.8 % is taken off, and less from the longer wavelengths. Above 5 % the photograph settles nothing.

The results are in docs/real-data-results.md.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from camera_pictures import MORIGAON, Frame, images, mosaic
from scipy.ndimage import binary_dilation, distance_transform_edt, maximum_filter

PEAK = "2026-07-26"
CELL = 20.0  # metres
AROUND = np.ones((3, 3), bool)
WAVELENGTH = {"B02": 490, "B03": 560, "B04": 665, "B08": 842, "B11": 1610}  # nanometres
WIDTHS = ((30, 70, "60-80 m"), (70, 110, "100-120 m"), (110, 190, "140-200 m"), (190, 1e9, "wider"))  # as measured on cells
PLACES = {  # name: (file, box, (photograph, NISAR pass) pairs)
    "morigaon": ("flood_maps.npz", MORIGAON,
                 (("2026-08-18", "2026-08-19"), ("2026-09-14", "2026-09-12"), ("2026-09-22", "2026-09-24"),
                  ("2026-10-07", "2026-10-06"), ("2026-10-22", "2026-10-18"), ("2026-11-01", "2026-10-30"),
                  ("2026-11-11", "2026-11-11"), ("2026-11-26", "2026-11-23"))),
    "kosi-river": ("kosi_river_maps.npz", (86.28, 25.70, 86.66, 26.06),  # between the embankments
                   (("2026-06-25", "2026-06-20"), ("2026-07-25", "2026-07-26"), ("2026-08-19", "2026-08-19"),
                    ("2026-09-13", "2026-09-12"), ("2026-09-20", "2026-09-24"), ("2026-10-03", "2026-10-06"),
                    ("2026-10-18", "2026-10-18"), ("2026-11-02", "2026-10-30"), ("2026-11-12", "2026-11-11"),
                    ("2026-11-19", "2026-11-23"))),
    "kosi-plain": ("kosi_maps.npz", (86.50, 25.80, 86.90, 26.15),  # the rice plain east of them
                   (("2026-06-25", "2026-06-20"), ("2026-07-25", "2026-07-26"), ("2026-08-19", "2026-08-19"),
                    ("2026-09-03", "2026-08-31"), ("2026-09-13", "2026-09-12"), ("2026-09-20", "2026-09-24"),
                    ("2026-10-03", "2026-10-06"), ("2026-10-18", "2026-10-18"), ("2026-11-02", "2026-10-30"),
                    ("2026-11-12", "2026-11-11"), ("2026-11-19", "2026-11-23"))),
}


def photograph(day: str, bbox, grid: dict) -> dict:
    """What the camera saw on the map's cells, haze taken off: ground seen, water, clear water, plants in water, NDVI."""
    from datetime import date

    from rasterio.transform import from_origin

    n = round(grid["res"] / CELL)
    f = Frame.__new__(Frame)
    f.crs, f.res, f.ny, f.nx = grid["crs"], CELL, grid["ny"] * n, grid["nx"] * n
    f.tr = from_origin(grid["x0"], grid["y0"], f.res, f.res)
    folders = images(bbox, day, day)[date.fromisoformat(day)]
    with ThreadPoolExecutor(6) as ex:
        *bands, cls = ex.map(lambda a: mosaic(folders, a, f, "nearest" if a == "SCL" else "average"), (*WAVELENGTH, "SCL"))
    seen = (cls > 0) & ~np.isin(cls, (3, 8, 9, 10))
    haze = float(np.percentile(bands[0][seen], 5)) / 100 if seen.any() else np.nan
    blue, green, red, near, short = (
        np.maximum(b / 1e4 - max(haze - 1.8, 0) / 100 * (WAVELENGTH["B02"] / nm) ** 2, 5e-4)
        for b, nm in zip(bands, WAVELENGTH.values()))
    index, ndvi = (green - short) / (green + short), (near - red) / (near + red)
    moisture, greenness = (near - short) / (near + short), 2.5 * (near - red) / (near + 6 * red - 7.5 * blue + 1)
    water = seen & (index > 0)
    return dict(seen=seen, water=water, clear=seen & (index > 0.5), ndvi=ndvi, haze=haze,
                plants=seen & ~water & (ndvi > 0.3) & (moisture + 0.05 >= greenness))


def width(water: np.ndarray) -> np.ndarray:
    """Width (m) of the water body around each water cell, from the largest distance to its bank nearby."""
    inner = np.where(water, distance_transform_edt(np.pad(water, 1))[1:-1, 1:-1], 0)
    return np.where(water, (2 * maximum_filter(inner, 11) - 1) * CELL, 0)


def share(a: np.ndarray, among: np.ndarray) -> str:
    return f"{100 * a[among].mean():3.0f} %" if among.sum() > 100 else "  -  "


def check(place: str, packs: Path) -> None:
    file, bbox, pairs = PLACES[place]
    z = np.load(packs / file)
    meta, shape = json.loads(str(z["meta"])), tuple(int(v) for v in z["shape"])
    dates, grid, n = meta["dates"], meta["grid"], round(meta["grid"]["res"] / CELL)
    km2 = CELL**2 / 1e6

    def maps(key):
        a = np.unpackbits(z[key])[:int(np.prod(shape))].reshape(shape).astype(bool)
        return a if n == 1 else np.repeat(np.repeat(a, n, 1), n, 2)

    water, flood, rice = maps("water"), maps("flood"), maps("rice")
    veg = maps("plants") if "plants" in z.files else np.zeros_like(flood)
    peak, never = dates.index(PEAK), ~water.any(0)
    usual = water[meta["ref_index"]] | np.repeat(np.repeat(np.unpackbits(z["permanent"])[:shape[1] * shape[2]].reshape(
        shape[1:]).astype(bool), n, 0), n, 1)
    print(f"\n{place}: rice planting on 26 July {rice[peak].sum() * km2:.0f} km², flood {flood[peak].sum() * km2:.0f} km²")
    with ThreadPoolExecutor(3) as ex:
        shots = list(ex.map(lambda p: photograph(p[0], bbox, grid), pairs))
    total = np.zeros((len(WIDTHS) + 1, 2))  # clear water by width, and all water: cells found, cells there
    for (day, passed), q in zip(pairs, shots):
        k, seen = dates.index(passed), q["seen"]
        wet = q["water"] | q["plants"]
        beside, body = binary_dilation(wet, AROUND) & ~wet, width(q["water"])
        by_width = [q["clear"] & (body >= lo) & (body < hi) for lo, hi, _ in WIDTHS]
        total += [((water[k] & a).sum(), a.sum()) for a in (*by_width, q["water"])]
        green = seen & ~q["water"] & (q["ndvi"] > 0.3)
        far = ~binary_dilation(water[k], AROUND, iterations=3)
        near = (distance_transform_edt(~(water[k] & ~rice[k])) * CELL <= 200) & ~water[k] & ~usual & ~veg[k]

        def land(m):
            parts = (("water", q["water"]), ("plants in water", q["plants"]), ("beside", beside))
            return f"{(m & seen).sum() * km2:.1f} km²: " + ", ".join(f"{t} {share(a, m & seen)}" for t, a in parts)

        print(f"photograph {day}, NISAR {passed}: {seen.sum() * km2:.0f} km² seen, haze {q['haze']:.1f} %"
              + (" (too hazy)" if q["haze"] > 5 else "") + f"; water: camera {share(q['water'], seen)}, NISAR {share(water[k], seen)}")
        print("   clear water found by NISAR, by width: "
              + ", ".join(f"{t} {share(water[k], a)}" for a, (_, _, t) in zip(by_width, WIDTHS))
              + f"; all water {share(water[k], q['water'])}")
        print(f"   flooded land {land(flood[k])}; land that NISAR sees dry {land(~water[k] & ~usual)}")
        print(f"   green-looking flooded land that stands in water: {share(q['plants'], flood[k] & green)} of "
              f"{(flood[k] & green).sum() * km2:.1f} km², dry green land {share(q['plants'], green & far)}")
        if (veg[k] & seen).sum() > 100:
            print(f"   possible water under plants {land(veg[k])}; other land within 200 m of water {land(near)}")
        print("   greenness (NDVI) of the rice fields of 26 July, its flood, dry land: " + ", ".join(
            f"{np.median(q['ndvi'][g & seen]):.2f}" if (g & seen).sum() > 100 else "-" for g in (rice[peak], flood[peak], never)),
            flush=True)
    print("all photographs together, clear water found: " + ", ".join(
        f"{t} {100 * found / max(there, 1):.0f} % of {there * km2:.1f} km²"
        for t, (found, there) in zip((*(w[2] for w in WIDTHS), "all water, clear or not"), total)))


if __name__ == "__main__":
    for name in sys.argv[2:] or PLACES:
        check(name, Path(sys.argv[1] if len(sys.argv) > 1 else "packs"))
