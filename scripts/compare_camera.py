# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Checks the app's flood maps of Morigaon and the Kosi against Sentinel-2 photographs, cell by cell (40 m).

    python scripts/compare_camera.py packs                 # folder with the maps that the Real pictures workflow exports
    python scripts/compare_camera.py packs kosi-river      # only this place

For each photograph and the NISAR pass nearest to it, on the ground that the camera could see:

1. Water: how much of NISAR's water is water in the photograph too, in the same cell; the same for the flooded land alone
   (rivers, lakes and rice planting left out). "Chance" is the camera's share of water: what NISAR's cells would score if
   they lay anywhere. And the other way round: how much of the camera's water NISAR finds.
2. Rice: how green the fields are that the app takes for rice planting on 26 July, against the flooded and the dry land.

"Haze" is the blue light from the darkest twentieth of the visible ground (%). Above 5, dry land can read as water, and the
photograph settles nothing.

The results are in docs/real-data-results.md.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from camera_pictures import MORIGAON, Frame, images, mosaic
from scipy.ndimage import binary_dilation

PEAK = "2026-07-26"
PLACES = {  # name: (file, box, (photograph, NISAR pass) pairs)
    "morigaon": ("flood_maps.npz", MORIGAON,
                 (("2026-07-29", "2026-07-26"), ("2026-08-13", "2026-08-19"), ("2026-09-14", "2026-09-12"),
                  ("2026-09-22", "2026-09-24"), ("2026-10-12", "2026-10-06"), ("2026-10-27", "2026-10-30"),
                  ("2026-11-13", "2026-11-11"), ("2026-11-26", "2026-11-23"))),
    "kosi-river": ("kosi_river_maps.npz", (86.28, 25.70, 86.66, 26.06),  # between the embankments
                   (("2026-07-25", "2026-07-26"), ("2026-08-19", "2026-08-19"), ("2026-09-03", "2026-08-31"),
                    ("2026-09-13", "2026-09-12"), ("2026-09-28", "2026-09-24"), ("2026-10-03", "2026-10-06"),
                    ("2026-10-18", "2026-10-18"), ("2026-11-12", "2026-11-11"))),
    "kosi-plain": ("kosi_maps.npz", (86.50, 25.80, 86.90, 26.15),  # the rice plain east of them
                   (("2026-07-25", "2026-07-26"), ("2026-08-19", "2026-08-19"), ("2026-10-18", "2026-10-18"),
                    ("2026-11-12", "2026-11-11"))),
}


def photograph(day: str, bbox, grid: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """(share of water, all of the cell visible, vegetation index) on the radar map's cells, and the haze."""
    from datetime import date

    from rasterio.transform import from_origin

    f = Frame.__new__(Frame)  # the radar map's grid, halved to the camera's 20 m
    f.crs, f.res, f.ny, f.nx = grid["crs"], grid["res"] / 2, grid["ny"] * 2, grid["nx"] * 2
    f.tr = from_origin(grid["x0"], grid["y0"], f.res, f.res)
    folders = images(bbox, day, day)[date.fromisoformat(day)]
    with ThreadPoolExecutor(6) as ex:
        blue, green, red, near, short, cls = ex.map(
            lambda a: mosaic(folders, a, f, "nearest" if a == "SCL" else "average"),
            ("B02", "B03", "B04", "B08", "B11", "SCL"))
    seen = (cls > 0) & ~np.isin(cls, (3, 8, 9, 10))
    wet = ((green - short) / np.maximum(green + short, 1) > 0) & seen
    cells = [a.reshape(grid["ny"], 2, grid["nx"], 2).mean(axis=(1, 3)) for a in (wet, seen, red, near)]
    haze = float(np.percentile(blue[seen], 5)) / 100 if seen.any() else np.nan
    return cells[0], cells[1] > 0.99, (cells[3] - cells[2]) / np.maximum(cells[3] + cells[2], 1), haze


def check(place: str, packs: Path) -> None:
    file, bbox, pairs = PLACES[place]
    z = np.load(packs / file)
    meta, shape = json.loads(str(z["meta"])), tuple(int(v) for v in z["shape"])
    dates, grid = meta["dates"], meta["grid"]
    km2 = grid["res"] ** 2 / 1e6
    water, flood, rice = (np.unpackbits(z[k])[:int(np.prod(shape))].reshape(shape).astype(bool)
                          for k in ("water", "flood", "rice"))
    peak = dates.index(PEAK)
    dry = ~water.any(0)
    around = np.ones((3, 3), bool)
    pct = lambda a, among: f"{100 * a[among].mean():3.0f} %" if among.sum() > 60 else "    -"  # noqa: E731

    print(f"\n{place}: rice planting on 26 July {rice[peak].sum() * km2:.0f} km², flood {flood[peak].sum() * km2:.0f} km²\n"
          "photograph  NISAR       seen km² haze | water: camera, NISAR | in the photograph too: NISAR's water, flooded land "
          "(chance) | flooded land within one cell | camera's water found by NISAR | green: rice, flood of 26 July, dry")
    with ThreadPoolExecutor(3) as ex:
        shots = list(ex.map(lambda p: photograph(p[0], bbox, grid), pairs))
    for (day, passed), (share, seen, green, haze) in zip(pairs, shots):
        k = dates.index(passed)
        cam, close = share >= 0.5, binary_dilation(share >= 0.25, around)
        index = "  ".join(f"{np.median(green[g & seen]):.2f}" if (g & seen).sum() > 60 else "   -"
                          for g in (rice[peak], flood[peak], dry))
        print(f"{day}  {passed}  {seen.sum() * km2:7.0f} {haze:4.1f} | {pct(cam, seen)} {pct(water[k], seen)} | "
              f"{pct(cam, water[k] & seen)} {pct(cam, flood[k] & seen)} ({pct(cam, seen).strip()}) | "
              f"{pct(close, flood[k] & seen)} | {pct(water[k], cam & seen)} | {index}" + ("  (hazy)" if haze > 5 else ""),
              flush=True)


if __name__ == "__main__":
    for name in sys.argv[2:] or PLACES:
        check(name, Path(sys.argv[1] if len(sys.argv) > 1 else "packs"))
