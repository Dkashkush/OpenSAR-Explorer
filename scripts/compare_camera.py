# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Checks the app's flood maps of Morigaon and the Kosi plain against Sentinel-2 photographs, cell by cell (40 m).

    python scripts/compare_camera.py packs           # folder with the maps that the Real pictures workflow exports
    python scripts/compare_camera.py packs kosi      # only this place

1. Water: for each photograph and the NISAR pass nearest to it, how often the two agree on the ground that was visible,
   and how often they would agree if NISAR's water lay anywhere (the share of the ground that the camera's water covers).
2. Rice: how green the land that was under water on 26 July became. Rice fields are filled for planting in July, green by
   September and harvested in November; that is how they are told from a flood afterwards.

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
from radar_pictures import decibels
from scipy.ndimage import binary_dilation

PEAK = "2026-07-26"
PLACES = {  # name: (file, box, (photograph, NISAR pass) pairs)
    "morigaon": ("flood_maps.npz", MORIGAON,
                 (("2026-07-29", "2026-07-26"), ("2026-08-13", "2026-08-19"), ("2026-09-14", "2026-09-12"),
                  ("2026-09-22", "2026-09-24"), ("2026-10-12", "2026-10-06"), ("2026-10-27", "2026-10-30"),
                  ("2026-11-13", "2026-11-11"), ("2026-11-26", "2026-11-23"))),
    "kosi": ("kosi_maps.npz", (86.50, 25.80, 86.90, 26.15),
             (("2026-07-02", "2026-07-02"), ("2026-07-15", "2026-07-14"), ("2026-07-25", "2026-07-26"),
              ("2026-08-19", "2026-08-19"), ("2026-09-18", "2026-09-24"), ("2026-10-03", "2026-10-06"),
              ("2026-10-18", "2026-10-18"), ("2026-11-12", "2026-11-11"), ("2026-11-27", "2026-11-23"))),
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
    from sarcompare.disaster.water import open_water

    file, bbox, pairs = PLACES[place]
    z = np.load(packs / file)
    meta, shape = json.loads(str(z["meta"])), tuple(int(v) for v in z["shape"])
    dates, grid = meta["dates"], meta["grid"]
    water, flood = (np.unpackbits(z[k])[:int(np.prod(shape))].reshape(shape).astype(bool) for k in ("water", "flood"))
    known = np.unpackbits(z["permanent"])[:shape[1] * shape[2]].reshape(shape[1:]).astype(bool)
    deep = open_water(np.stack([decibels(h) for h in z["hh"]]), water, flood, known)
    peak = dates.index(PEAK)
    groups = {"open water on 26 July": deep[peak], "shallow on 26 July": flood[peak] & ~deep[peak],
              "never under water": ~water.any(0) & ~known}
    around = np.ones((3, 3), bool)
    print(f"{place}\nphotograph  NISAR       seen km²  haze  water: camera radar | camera confirms: same cell, within one "
          "cell (by chance) | vegetation index: "
          + ", ".join(f"{k} ({v.sum() * grid['res'] ** 2 / 1e6:.0f} km²)" for k, v in groups.items()))
    with ThreadPoolExecutor(3) as ex:
        shots = list(ex.map(lambda p: photograph(p[0], bbox, grid), pairs))
    for (day, passed), (share, seen, green, haze) in zip(pairs, shots):
        cam, rad = (share >= 0.5) & seen, water[dates.index(passed)] & seen
        near = binary_dilation(share >= 0.25, around)
        pct = [100 * a / max(b, 1) for a, b in ((cam.sum(), seen.sum()), (rad.sum(), seen.sum()),
                                                ((cam & rad).sum(), rad.sum()), ((near & rad).sum(), rad.sum()),
                                                ((near & seen).sum(), seen.sum()))]
        print(f"{day}  {passed}  {seen.sum() * grid['res'] ** 2 / 1e6:8.0f}  {haze:4.1f}        {pct[0]:4.0f} % {pct[1]:4.0f} % |"
              f"                  {pct[2]:4.0f} %           {pct[3]:4.0f} %      ({pct[4]:.0f} %)      |                   "
              + "  ".join(f"{np.median(green[g & seen]):.2f}" for g in groups.values()) + ("  (hazy)" if haze > 5 else ""),
              flush=True)


if __name__ == "__main__":
    for name in sys.argv[2:] or PLACES:
        check(name, Path(sys.argv[1] if len(sys.argv) > 1 else "packs"))
