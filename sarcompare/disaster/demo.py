# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Synthetic river floodplain for the flood demo and tests, written in the real file formats: NISAR GCOV HDF5 plus
stand-ins for the JRC Global Surface Water occurrence, the HRSL population map and ESA WorldCover. Clearly labelled
synthetic: not a real place.

A meandering river crosses farmland with villages; forest to the north, grassland to the south. The monsoon flood
rises on the third image, peaks on the fourth and fifth (reaching a village and land that rarely floods, and
standing under the riverside forest), recedes on the sixth and is gone by the last image. On the sixth image wind
roughens the water, which brightens it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from pyproj import Transformer

from ..biomass.demo import _geo_grid, _write_tif, write_gcov_h5

DEMO_BBOX = (91.70, 26.15, 91.84, 26.27)
DEMO_VERSION = "1"
DEMO_DATES = [date(2026, 6, 20) + timedelta(days=12 * k) for k in range(8)]
FLOOD_REACH_M = [0, 0, 1500, 3000, 3000, 1500, 0, 0]  # how far from the river the water reaches, per image
PEAK = 3
CRS = "EPSG:32646"


@dataclass
class FloodScene:
    cx: float
    cy: float

    @classmethod
    def for_bbox(cls, bbox=DEMO_BBOX) -> "FloodScene":
        lon, lat = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
        return cls(*Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform(lon, lat))

    def distance(self, x, y):
        """Signed distance (m) from the river's centre line, positive to the north."""
        u, v = x - self.cx, y - self.cy
        return v - 1500 * np.sin(u / 3000)

    def masks(self, x, y) -> dict:
        u = x - self.cx
        d = self.distance(x, y)
        river = np.abs(d) < 300
        village = np.zeros(np.shape(x), bool)
        # (along the river, distance from it, radius): two on the floodplain whose low edge floods at the peak,
        # one on the southern terrace and one in the northern uplands that stay dry
        for u0, d0, r in ((-3500, 1800, 450), (2500, -2200, 400), (0, -4000, 350), (-1500, 4600, 400)):
            village |= (u - u0) ** 2 + (d - d0) ** 2 < r ** 2
        village &= ~river
        forest_strip = (d > 3000) & (d < 3800)  # riverside forest just beyond the flooded fields
        upland_forest = d > 4500
        forest = (forest_strip | upland_forest) & ~village
        grass = (d < -4500) & ~village
        crop = ~(river | village | forest | grass)
        seasonal = (np.abs(d) < 2500) & ~river  # floods most years (JRC 10-75 %)
        return dict(river=river, village=village, forest=forest, forest_strip=forest_strip & ~village, grass=grass,
                    crop=crop, seasonal=seasonal)

    def backscatter(self, x, y, k: int, rng) -> tuple[np.ndarray, np.ndarray]:
        """HH and HV (linear power) on image ``k``, with speckle."""
        m = self.masks(x, y)
        d = np.abs(self.distance(x, y))
        db_hh = np.select([m["village"], m["forest"], m["grass"]], [0.0, -7.0, -11.0], -8.0)
        db_hv = np.select([m["village"], m["forest"], m["grass"]], [-8.0, -11.0, -18.0], -15.0)
        wet = m["river"] | ((d < FLOOD_REACH_M[k]) & ~m["forest"] & ~m["village"] if FLOOD_REACH_M[k] else m["river"])
        if FLOOD_REACH_M[k] >= 3000:
            wet |= m["village"] & (d < 3000) & (d > 2000)  # the low part of a village goes under
        rough = 6.0 if k == 5 else 0.0  # wind on the water
        db_hh = np.where(wet, -22.0 + rough, db_hh)
        db_hv = np.where(wet, -28.0 + rough, db_hv)
        if FLOOD_REACH_M[k] >= 3000:  # water under the riverside forest: double bounce brightens HH
            db_hh = np.where(m["forest_strip"], db_hh + 5.0, db_hh)
        looks = 4.8
        sp = rng.gamma(looks, 1 / looks, size=(2,) + np.shape(x))
        return (10 ** (db_hh / 10) * sp[0]).astype("float32"), (10 ** (db_hv / 10) * sp[1]).astype("float32")


def gcov_name(d: date, k: int) -> str:
    return (f"NISAR_L2_PR_GCOV_{30 + k:03d}_127_A_013_4005_DHDH_A_{d:%Y%m%d}T235417_{d:%Y%m%d}T235451_P05036_N_F_J_"
            "001.h5")


def write_gcov(path: Path, scene: FloodScene, d: date, k: int, bbox=DEMO_BBOX, res=20.0, seed=7) -> None:
    tr = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    xs, ys = tr.transform([bbox[0], bbox[2], bbox[0], bbox[2]], [bbox[1], bbox[1], bbox[3], bbox[3]])
    x = np.arange(np.floor(min(xs) / res) * res - 1000, max(xs) + 1000, res) + res / 2
    y = np.arange(np.ceil(max(ys) / res) * res + 1000, min(ys) - 1000, -res) - res / 2
    X, Y = np.meshgrid(x, y)
    hh, hv = scene.backscatter(X, Y, k, np.random.default_rng(seed + 17 * k))
    write_gcov_h5(path, x, y, hh, hv, d, epsg=32646, track=127, frame=13, direction="Ascending")


def write_references(folder: Path, scene: FloodScene, bbox=DEMO_BBOX, seed=7) -> dict:
    rng = np.random.default_rng(seed)
    tr = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    files = {}
    step = 0.00025  # JRC occurrence (~27 m)
    lons, lats = _geo_grid(bbox, step)
    m = scene.masks(*tr.transform(*np.meshgrid(lons, lats)))
    occ = np.where(m["river"], 95, np.where(m["seasonal"], 30, 0))
    files["occurrence"] = folder / "jrc_occurrence_synthetic.tif"
    _write_tif(files["occurrence"], occ, lons, lats, step, "uint8", nodata=255)
    step = 1 / 3600  # HRSL (~30 m), people per cell
    lons, lats = _geo_grid(bbox, step)
    m = scene.masks(*tr.transform(*np.meshgrid(lons, lats)))
    pop = np.where(m["village"], 25.0, np.where(m["crop"] & (rng.random(m["crop"].shape) < 0.04), 5.0, np.nan))
    files["population"] = folder / "hrsl_population_synthetic.tif"
    _write_tif(files["population"], pop, lons, lats, step, "float32", nodata=np.nan)
    step = 0.0002  # WorldCover
    lons, lats = _geo_grid(bbox, step)
    m = scene.masks(*tr.transform(*np.meshgrid(lons, lats)))
    wc = np.select([m["river"], m["village"], m["forest"], m["grass"], m["crop"]], [80, 50, 10, 30, 40], 30)
    files["worldcover"] = folder / "worldcover_2021_synthetic.tif"
    _write_tif(files["worldcover"], wc, lons, lats, step, "uint8", nodata=0)
    return {k: str(v) for k, v in files.items()}


def make_flood_demo(root: str | Path = "data/demo_flood", seed: int = 7) -> tuple[Path, dict]:
    """Write the synthetic files once (atomically, like the other demos); returns (gcov folder, refs)."""
    import json
    import os
    import shutil
    import uuid

    root = Path(root)
    done = root / ".complete"
    if done.exists() and done.read_text().strip() == DEMO_VERSION:
        return root / "gcov", json.loads((root / "references.json").read_text())
    root.parent.mkdir(parents=True, exist_ok=True)
    tmp = root.parent / f".{root.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:6]}"
    (tmp / "gcov").mkdir(parents=True)
    (tmp / "reference").mkdir()
    scene = FloodScene.for_bbox()
    for k, d in enumerate(DEMO_DATES):
        write_gcov(tmp / "gcov" / gcov_name(d, k), scene, d, k, seed=seed)
    refs = write_references(tmp / "reference", scene, seed=seed)
    final = {k: str(root / "reference" / Path(v).name) for k, v in refs.items()}
    (tmp / "references.json").write_text(json.dumps(final))
    (tmp / ".complete").write_text(DEMO_VERSION + "\n")
    if root.exists():
        shutil.rmtree(root, ignore_errors=True)
    try:
        os.rename(tmp, root)
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)
    return root / "gcov", final


def flood_demo_config(root: str | Path = "data/demo_flood", output_dir: str = "outputs"):
    from .pipeline import FloodConfig

    gcov_dir, refs = make_flood_demo(root)
    return FloodConfig(name="flood_demo_synthetic", aoi=list(DEMO_BBOX), gcov_source="LOCAL", gcov_dir=str(gcov_dir),
                       reference_files=refs, output_dir=output_dir, extra={"synthetic": True})
