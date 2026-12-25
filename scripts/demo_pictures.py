# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""One plain picture per demo, for the website's Demos page, drawn from what the app found in that demo.

    python scripts/demo_pictures.py            # all five, into site/assets/img
    python scripts/demo_pictures.py flood      # only this one

The places are made up (see sarcompare/demos.py) and the page says so on every picture.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

from sarcompare.demos import DEMOS, run_demo

SIZE = (1200, 900)
FLOOD, RIVER, TREES, PADDY, RED, AMBER, OLD = ("#2484e2", "#1c4f96", "#2c9c8c", "#e2b93b", "#d4401a", "#f0a63a",
                                               "#7d6bb0")


def rgb(colour: str) -> np.ndarray:
    return np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)], "float32")


def ramp(v: np.ndarray, stops: list[tuple[float, str]]) -> np.ndarray:
    at, cols = [s[0] for s in stops], np.stack([rgb(s[1]) for s in stops])
    return np.stack([np.interp(np.nan_to_num(v, nan=at[0]), at, cols[:, i]) for i in range(3)], axis=-1)


def paint(img: np.ndarray, mask: np.ndarray, colour: str, strength: float = 1.0) -> None:
    img[mask] = img[mask] * (1 - strength) + rgb(colour) * strength


def light(dem: np.ndarray, cell: float) -> np.ndarray:
    """Hillshade between about 0.6 and 1.15, light from the north-west."""
    from scipy.ndimage import gaussian_filter

    gy, gx = np.gradient(gaussian_filter(dem, 1.2), cell)
    n = np.sqrt(gx**2 + gy**2 + 1)
    return 0.45 + 0.78 * np.clip((0.5 * gx + 0.5 * gy + 0.7071) / n, 0, 1)


def grain(shape, seed: int = 3) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, 4.0, (*shape, 1)).astype("float32")


def flood(r) -> np.ndarray:
    k = r.peak_index
    img = np.full((*r.water[k].shape, 3), rgb("#dfe5d6"), "float32")
    paint(img, np.nan_to_num(r.ref["population"]) > 1, "#f7ead6")
    paint(img, r.on_map(np.nan_to_num(r.hh_db[r.ref_index]) > -7.5), "#b9cdb0", 0.8)
    paint(img, r.flooded_veg[k], TREES)
    paint(img, r.rice.any(axis=0), PADDY)
    paint(img, r.water[k], FLOOD)
    paint(img, r.permanent | r.water[r.ref_index], RIVER)
    return img + grain(r.water[k].shape)


def landslide(r) -> np.ndarray:
    dem = r.ref["dem"]
    from scipy.ndimage import uniform_filter

    hv = uniform_filter(np.nan_to_num(np.nanmean(r.hv_db[r.before], axis=0), nan=-30), 3)
    img = ramp(hv, [(-19, "#cfc7a4"), (-15.5, "#cfc7a4"), (-13.5, "#4c8a57"), (-11, "#4c8a57")])
    img *= light(dem * 1.6, r.grid.res)[..., None]
    paint(img, r.scars, RED)
    return img


def quake(r) -> np.ndarray:
    from scipy.ndimage import gaussian_filter

    v = np.where(np.isfinite(r.los), r.los, np.nanmedian(r.los)) * 100
    v = gaussian_filter(v, 2.5)
    img = ramp(v, [(-14, "#1c4f96"), (-7, "#7db4ea"), (0, "#f4f2ec"), (9, "#efb08a"), (18, "#b8361a")])
    step = np.floor(v / 2)  # a line every 2 cm of movement
    edge = (step != np.roll(step, 1, 0)) | (step != np.roll(step, 1, 1))
    edge[0], edge[:, 0] = False, False
    paint(img, edge, "#ffffff", 0.75)
    img *= (0.35 + 0.65 * light(r.ls.ref["dem"], r.grid.res))[..., None]
    paint(img, np.asarray(r.damage, bool), "#10212e")
    return img


def motion(r) -> np.ndarray:
    panels = []
    for x in r.rates:
        v = x.rate.values * 1000
        img = ramp(v, [(-95, "#8f1d10"), (-55, "#e0643a"), (-22, "#f6cdb2"), (0, "#eef1ee"), (40, "#bcd6ee")])
        paint(img, ~np.isfinite(v), "#c9cec6")
        x0 = round(img.shape[1] * 0.235)
        panels.append(img[:, x0:x0 + round(img.shape[0] * 0.66)])
    return np.concatenate([panels[0], np.full((panels[0].shape[0], 4, 3), 255, "float32"), panels[1]], axis=1)


def forest(r) -> np.ndarray:
    img = ramp(r.agb, [(0, "#efe9cf"), (40, "#bcd79a"), (90, "#5fa463"), (140, "#1d5f3c")])
    paint(img, ~np.asarray(r.forest, bool), "#efe9cf", 0.85)
    for code, colour in ((3, OLD), (2, AMBER), (1, RED)):
        paint(img, r.zone_map == code, colour)
    return img


def main() -> None:
    from PIL import Image

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("which", nargs="*", help="default: " + ", ".join(DEMOS))
    ap.add_argument("--out", default="site/assets/img")
    a = ap.parse_args()
    for key in a.which or DEMOS:
        with tempfile.TemporaryDirectory() as tmp:
            img = np.clip(globals()[key](run_demo(key, tmp)), 0, 255).astype("uint8")
        im = Image.fromarray(img)
        w = min(im.width, round(im.height * SIZE[0] / SIZE[1]))  # the middle, in the page's proportions
        h = round(w * SIZE[1] / SIZE[0])
        im = im.crop(((im.width - w) // 2, (im.height - h) // 2, (im.width + w) // 2, (im.height + h) // 2))
        im = im.resize(SIZE, Image.BICUBIC)
        path = Path(a.out) / f"demo_{key}.webp"
        im.save(path, quality=62, method=6)
        print(path, im.size, f"{path.stat().st_size / 1000:.0f} kB")


if __name__ == "__main__":
    main()
