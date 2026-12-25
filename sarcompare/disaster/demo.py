# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Synthetic river floodplain for the flood demo and tests, written in the real file formats: NISAR GCOV HDF5 plus
stand-ins for the JRC Global Surface Water occurrence, the HRSL population map and ESA WorldCover. Clearly labelled
synthetic: not a real place.

A meandering river crosses farmland with villages; forest to the north, grassland to the south. The monsoon flood rises in
mid-July and is gone by the end of August. Two tracks see it, one flying north and one flying south, four days apart. The
crest falls between two passes of the first track; only the second one catches it, on 30 July, when the water reaches a village
and land that rarely floods, stands under the riverside forest and between reeds, and fills an old river arm only 60 m wide
(the real lesson from the Kosi in September 2026). Three things must not mislead the app: on 19 August wind roughens the water
and brightens it; on 11 August a storm spoils a whole image; and well away from the river, farmers fill rice fields with water
early in July, whose young crop then brightens HH far above HV (the real lesson from the Kosi plain in July 2026).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from pyproj import Transformer

from ..biomass.demo import _geo_grid, _write_tif, write_gcov_h5

DEMO_BBOX = (91.70, 26.15, 91.84, 26.27)
DEMO_VERSION = "4"
FIRST_DAY = date(2026, 6, 20)
DEMO_DATES = [FIRST_DAY + timedelta(days=12 * k) for k in range(8)]  # the first track, flying north
SECOND_DATES = [d + timedelta(days=4) for d in DEMO_DATES]  # the second one, flying south
CREST = date(2026, 7, 30)  # seen by the second track only
FLOOD_REACH_M = dict(zip(sorted(DEMO_DATES + SECOND_DATES),  # how far from the river the water reaches on each pass
                         [0, 0, 0, 0, 1500, 2000, 2600, 3000, 2600, 2200, 1500, 800, 0, 0, 0, 0]))
WINDY, STORM = DEMO_DATES[5], SECOND_DATES[4]
CHANNEL_M = 60  # width of the old river arm
PADDY_DB = [(-10, -17), (-19, -26), (-18, -25), (-12, -21), (-7, -20), (-3, -18), (-1.5, -17), (-1, -16.5)]  # HH, HV every 12 days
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
        reeds = (d > -3160) & (d < -3000) & (u > -6500) & (u < -3200) & ~village  # just beyond the flooded fields
        channel = (np.abs(u + 2500 - 120 * np.sin(d / 400)) < CHANNEL_M / 2) & (d > -5400) & (d <= -3000)
        crop = ~(river | village | forest | grass | reeds)
        paddy = crop & (d < -3300) & (d > -4100) & (u > 1500) & (u < 4000)  # beyond the reach of the flood
        seasonal = (np.abs(d) < 2500) & ~river  # floods most years (JRC 10-75 %)
        return dict(river=river, village=village, forest=forest, forest_strip=forest_strip & ~village, grass=grass,
                    crop=crop, paddy=paddy, seasonal=seasonal, reeds=reeds, channel=channel)

    def backscatter(self, x, y, when: date, rng) -> tuple[np.ndarray, np.ndarray]:
        """HH and HV (linear power) on the pass of that day, with speckle."""
        m, reach = self.masks(x, y), FLOOD_REACH_M[when]
        d = np.abs(self.distance(x, y))
        weeks = (when - FIRST_DAY).days / 12
        paddy = [np.interp(weeks, range(len(PADDY_DB)), [v[i] for v in PADDY_DB]) for i in (0, 1)]
        db_hh = np.select([m["village"], m["forest"], m["grass"]], [0.0, -7.0, -11.0], -8.0)
        db_hv = np.select([m["village"], m["forest"], m["grass"]], [-8.0, -11.0, -18.0], -15.0)
        db_hh, db_hv = (np.where(m["paddy"], v, a) for v, a in zip(paddy, (db_hh, db_hv)))
        wet = m["river"] | ((d < reach) & ~m["forest"] & ~m["village"])
        if reach >= 3000:
            wet |= m["village"] & (d < 3000) & (d > 2000)  # the low part of a village goes under
            wet |= m["channel"]
        rough = {WINDY: 6.0, STORM: 12.0}.get(when, 0.0)  # wind on the water
        db_hh = np.where(wet, -22.0 + rough, db_hh)
        db_hv = np.where(wet, -28.0 + rough, db_hv)
        if reach >= 3000:  # water under the riverside forest: double bounce brightens HH
            db_hh = np.where(m["forest_strip"], db_hh + 5.0, db_hh)
            db_hh, db_hv = (np.where(m["reeds"], a - 4.5, a) for a in (db_hh, db_hv))  # and between reeds: both fall
        if when in SECOND_DATES:  # another angle: everything a little brighter
            db_hh, db_hv = db_hh + 1.0, db_hv + 1.0
        looks = 4.8
        sp = rng.gamma(looks, 1 / looks, size=(2,) + np.shape(x))
        return (10 ** (db_hh / 10) * sp[0]).astype("float32"), (10 ** (db_hv / 10) * sp[1]).astype("float32")


def gcov_name(d: date) -> str:
    track, hour = ("048_D_075", "1259") if d in SECOND_DATES else ("127_A_013", "2354")
    return (f"NISAR_L2_PR_GCOV_{23 + (d - FIRST_DAY).days // 12:03d}_{track}_4005_DHDH_A_{d:%Y%m%d}T{hour}17_{d:%Y%m%d}T{hour}51_"
            "P05036_N_F_J_001.h5")


def write_gcov(path: Path, scene: FloodScene, d: date, bbox=DEMO_BBOX, res=20.0, seed=7) -> None:
    tr = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    xs, ys = tr.transform([bbox[0], bbox[2], bbox[0], bbox[2]], [bbox[1], bbox[1], bbox[3], bbox[3]])
    x = np.arange(np.floor(min(xs) / res) * res - 1000, max(xs) + 1000, res) + res / 2
    y = np.arange(np.ceil(max(ys) / res) * res + 1000, min(ys) - 1000, -res) - res / 2
    X, Y = np.meshgrid(x, y)
    hh, hv = scene.backscatter(X, Y, d, np.random.default_rng(seed + (d - FIRST_DAY).days))
    track, frame, direction = (48, 75, "Descending") if d in SECOND_DATES else (127, 13, "Ascending")
    write_gcov_h5(path, x, y, hh, hv, d, epsg=32646, track=track, frame=frame, direction=direction)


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
    wc = np.select([m["river"], m["village"], m["forest"], m["grass"] | m["reeds"], m["crop"]], [80, 50, 10, 30, 40], 30)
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
    for d in FLOOD_REACH_M:
        write_gcov(tmp / "gcov" / gcov_name(d), scene, d, seed=seed)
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


# ---------------------------------------------------------------------- landslide demo
LS_BBOX = (76.05, 11.47, 76.17, 11.57)
LS_CRS = "EPSG:32643"
LS_DATES = [date(2026, 6, 14) + timedelta(days=12 * k) for k in range(7)]
LS_EVENT = date(2026, 7, 30)  # between the 4th and 5th image
LS_VERSION = "3"
# scars: centre offset from the scene centre (m), half-length along the slope, half-width (m)
LS_SCARS = [(-2350, 900, 1000, 75), (240, -120, 260, 70), (2040, 3040, 180, 60)]
LS_PASTURE = (4500, 0, 380)  # a steep grass slope (offset from the centre, radius, m) that dries out after the rains


@dataclass
class HillScene:
    """Forested ridges with villages on the lower slopes and a flat farmed valley to the south. Three slopes fail
    after the event (one long debris flow, two smaller slides). Three look-alikes must not be reported: before the
    event a patch of slope forest is cleared between the 2nd and 3rd image and valley fields are harvested, and after
    it a steep pasture dries out, which lowers its signal as much as a landslide would (the real lesson from Kullu)."""

    cx: float
    cy: float

    @classmethod
    def for_bbox(cls, bbox=LS_BBOX) -> "HillScene":
        tr = Transformer.from_crs("EPSG:4326", LS_CRS, always_xy=True)
        cx, cy = tr.transform((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
        return cls(cx, cy)

    def height(self, x, y):
        u, v = x - self.cx, y - self.cy
        hills = 900 + 650 * np.sin(u / 1500) * np.cos(v / 1700) + 250 * np.sin(v / 900)
        valley = 1 / (1 + np.exp((v + 3200) / 250))  # 1 in the valley (south), 0 on the hills
        return hills * (1 - valley) + 300 * valley

    def masks(self, x, y) -> dict:
        u, v = x - self.cx, y - self.cy
        valley = v < -4300
        villages = np.zeros(u.shape, bool)
        for vx, vy in ((-3000, -2600), (2500, -2900), (2350, 2700)):
            villages |= (u - vx) ** 2 + (v - vy) ** 2 < 300 ** 2
        z = self.height(x, y)
        pasture = (u - LS_PASTURE[0]) ** 2 + (v - LS_PASTURE[1]) ** 2 < LS_PASTURE[2] ** 2
        grass = ((z > 1650) | pasture) & ~valley
        return {"valley": valley, "village": villages, "grass": grass & ~villages, "pasture": pasture & ~villages,
                "forest": ~valley & ~villages & ~grass, "crop": valley & ~villages}

    def scar(self, x, y, i: int):
        u, v = x - self.cx, y - self.cy
        sx, sy, half_len, half_w = LS_SCARS[i]
        z = self.height(x, y)
        gy, gx = np.gradient(z)  # orientation of the slope: elongate the scar downhill
        k = (np.abs(u - sx) < 40 + 0 * u) & (np.abs(v - sy) < 40 + 0 * v)
        ang = float(np.arctan2(np.mean(gy[k]) if k.any() else 1.0, np.mean(gx[k]) if k.any() else 0.0))
        du, dv = u - sx, v - sy
        a = du * np.cos(ang) + dv * np.sin(ang)
        b = -du * np.sin(ang) + dv * np.cos(ang)
        return (a / half_len) ** 2 + (b / half_w) ** 2 < 1

    def backscatter(self, x, y, k: int, rng) -> tuple[np.ndarray, np.ndarray]:
        m = self.masks(x, y)
        u, v = x - self.cx, y - self.cy
        hh = np.select([m["village"], m["forest"], m["grass"], m["crop"]], [-3.0, -6.5, -10.0, -9.0], -9.0)
        hv = np.select([m["village"], m["forest"], m["grass"], m["crop"]], [-9.0, -11.5, -16.0, -14.0], -15.0)
        bare_hh, bare_hv = -11.0, -20.5
        cleared = m["forest"] & ((u + 1760) ** 2 + (v + 2360) ** 2 < 170 ** 2)  # cut between images 2 and 3
        harvested = m["crop"] & (np.sin(u / 700) > 0.55)  # valley fields cut before the event
        bare = (cleared & (k >= 2)) | (harvested & (k >= 2))
        if LS_DATES[k] > LS_EVENT:
            for i in range(len(LS_SCARS)):
                bare |= self.scar(x, y, i)
        hh, hv = np.where(bare, bare_hh, hh), np.where(bare, bare_hv, hv)
        if LS_DATES[k] > LS_EVENT:
            hh, hv = np.where(m["pasture"], hh - 3.0, hh), np.where(m["pasture"], hv - 5.0, hv)
        hh = hh + rng.normal(0, 0.4, hh.shape)  # image-to-image change (moisture, wind)
        hv = hv + rng.normal(0, 0.4, hv.shape)
        sp = rng.gamma(4.8, 1 / 4.8, (2,) + hh.shape)
        return (10 ** (hh / 10) * sp[0]).astype("float32"), (10 ** (hv / 10) * sp[1]).astype("float32")


def ls_gcov_name(d: date, k: int) -> str:
    return (f"NISAR_L2_PR_GCOV_{30 + k:03d}_065_D_022_4005_DHDH_A_{d:%Y%m%d}T005417_{d:%Y%m%d}T005451_P05036_N_F_J_"
            "001.h5")


def make_landslide_demo(root: str | Path = "data/demo_landslide", seed: int = 11) -> tuple[Path, dict]:
    """Write the synthetic hills once (atomically); returns (gcov folder, reference files)."""
    import json
    import os
    import shutil
    import uuid

    root = Path(root)
    done = root / ".complete"
    if done.exists() and done.read_text().strip() == LS_VERSION:
        return root / "gcov", json.loads((root / "references.json").read_text())
    root.parent.mkdir(parents=True, exist_ok=True)
    tmp = root.parent / f".{root.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:6]}"
    (tmp / "gcov").mkdir(parents=True)
    (tmp / "reference").mkdir()
    scene = HillScene.for_bbox()
    tr = Transformer.from_crs("EPSG:4326", LS_CRS, always_xy=True)
    bbox, res = LS_BBOX, 20.0
    xs, ys = tr.transform([bbox[0], bbox[2], bbox[0], bbox[2]], [bbox[1], bbox[1], bbox[3], bbox[3]])
    x = np.arange(np.floor(min(xs) / res) * res - 600, max(xs) + 600, res) + res / 2
    y = np.arange(np.ceil(max(ys) / res) * res + 600, min(ys) - 600, -res) - res / 2
    X, Y = np.meshgrid(x, y)
    for k, d in enumerate(LS_DATES):
        hh, hv = scene.backscatter(X, Y, k, np.random.default_rng(seed + 31 * k))
        write_gcov_h5(tmp / "gcov" / ls_gcov_name(d, k), x, y, hh, hv, d, epsg=32643, track=65, frame=22,
                      direction="Descending")
    files = {}
    rng = np.random.default_rng(seed)
    step = 1 / 3600
    lons, lats = _geo_grid(bbox, step)
    LX, LY = tr.transform(*np.meshgrid(lons, lats))
    files["dem"] = tmp / "reference" / "copernicus_dem_synthetic.tif"
    _write_tif(files["dem"], scene.height(LX, LY), lons, lats, step, "float32", nodata=-32767)
    m = scene.masks(LX, LY)
    pop = np.where(m["village"], 30.0, np.where(m["crop"] & (rng.random(m["crop"].shape) < 0.03), 4.0, np.nan))
    files["population"] = tmp / "reference" / "hrsl_population_synthetic.tif"
    _write_tif(files["population"], pop, lons, lats, step, "float32", nodata=np.nan)
    step = 0.0002
    lons, lats = _geo_grid(bbox, step)
    m = scene.masks(*tr.transform(*np.meshgrid(lons, lats)))
    wc = np.select([m["village"], m["forest"], m["grass"], m["crop"]], [50, 10, 30, 40], 30)
    files["worldcover"] = tmp / "reference" / "worldcover_2021_synthetic.tif"
    _write_tif(files["worldcover"], wc, lons, lats, step, "uint8", nodata=0)
    final = {k: str(root / "reference" / Path(v).name) for k, v in files.items()}
    (tmp / "references.json").write_text(json.dumps(final))
    (tmp / ".complete").write_text(LS_VERSION + "\n")
    if root.exists():
        shutil.rmtree(root, ignore_errors=True)
    try:
        os.rename(tmp, root)
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)
    return root / "gcov", final


def landslide_demo_config(root: str | Path = "data/demo_landslide", output_dir: str = "outputs", **kw):
    from .landslide import LandslideConfig

    gcov_dir, refs = make_landslide_demo(root)
    return LandslideConfig(name=kw.pop("name", "landslide_demo_synthetic"), aoi=list(LS_BBOX), event_date=LS_EVENT,
                           gcov_source="LOCAL", gcov_dir=str(gcov_dir), reference_files=refs, output_dir=output_dir,
                           extra={"synthetic": True}, **kw)


# ---------------------------------------------------------------------- earthquake demo
EQ_VERSION = "2"
EQ_EVENT = {"id": "demo_quake", "time": "2026-07-30T03:12:00+00:00", "magnitude": 6.4, "depth_km": 12.0,
            "place": "synthetic demo, not a real earthquake"}
EQ_TOWN = (2500, -2900)  # the village that is damaged
EQ_PAIRS = [(3, 4), (2, 3), (2, 4), (4, 5)]  # GUNW pairs as indices into LS_DATES (one before, two across, one after)


class QuakeScene(HillScene):
    """The landslide hills, shaken by a thrust earthquake on 30 July: slopes fail (as in the landslide demo) and
    part of one village collapses (its strong building-ground corner reflection in HH is lost)."""

    def town_damage(self, x, y):
        u, v = x - self.cx, y - self.cy
        return (u - EQ_TOWN[0]) ** 2 + (v - EQ_TOWN[1]) ** 2 < 200 ** 2

    def backscatter(self, x, y, k: int, rng):
        hh, hv = super().backscatter(x, y, k, rng)
        if LS_DATES[k] > LS_EVENT:
            hit = self.town_damage(x, y)
            hh = np.where(hit, hh * 10 ** (-5.5 / 10), hh)
            hv = np.where(hit, hv * 10 ** (-1.0 / 10), hv)
        return hh, hv

    def shift(self, x, y):
        """Line-of-sight shift (m, + toward the satellite) of a buried thrust striking east-west."""
        u, v = x - self.cx, y - self.cy
        along = np.exp(-(u ** 2) / (2 * 6000 ** 2))
        return 0.16 * along * (np.exp(-((v - 2200) ** 2) / (2 * 1900 ** 2))
                               - 0.55 * np.exp(-((v + 2400) ** 2) / (2 * 2100 ** 2)))

    def coherence(self, x, y, across: bool, rng):
        m = self.masks(x, y)
        coh = np.select([m["village"], m["crop"], m["forest"], m["grass"]], [0.85, 0.55, 0.38, 0.5], 0.5)
        if across:
            u, v = x - self.cx, y - self.cy
            near_fault = np.exp(-(v ** 2) / (2 * 500 ** 2)) * np.exp(-(u ** 2) / (2 * 5000 ** 2))
            coh = coh * (1 - 0.5 * near_fault)
            broken = self.town_damage(x, y)
            for i in range(len(LS_SCARS)):
                broken |= self.scar(x, y, i)
            coh = np.where(broken, 0.12, coh)
        return np.clip(coh + rng.normal(0, 0.05, coh.shape), 0.02, 0.98)


def write_quake_gunw(path: Path, scene: QuakeScene, d1: date, d2: date, seed: int, res: float = 80.0) -> None:
    import h5py

    from ..products import WAVELENGTH_NISAR_L

    tr = Transformer.from_crs("EPSG:4326", LS_CRS, always_xy=True)
    xs, ys = tr.transform([LS_BBOX[0], LS_BBOX[2]], [LS_BBOX[1], LS_BBOX[3]])
    x = np.arange(np.floor(min(xs) / res) * res - 2000, max(xs) + 2000, res)
    y = np.arange(np.ceil(max(ys) / res) * res + 2000, min(ys) - 2000, -res)
    X, Y = np.meshgrid(x, y)
    rng = np.random.default_rng(seed)
    across = d1 < LS_EVENT < d2
    los = scene.shift(X, Y) if across else np.zeros(X.shape)
    coh = scene.coherence(X, Y, across, rng)
    los = los + rng.normal(0, 1, X.shape) * 0.006 * np.sqrt(1 - coh) + 0.004 * (X - X.mean()) / (X.max() - X.min())
    k = 4 * np.pi / WAVELENGTH_NISAR_L
    cc = np.where(coh < 0.15, 0, 1).astype("uint16")
    phase = np.where(cc == 0, np.nan, -k * los)
    g = "/science/LSAR/GUNW/grids/frequencyA"
    with h5py.File(path, "w") as h5:
        ident = h5.create_group("/science/LSAR/identification")
        ident["referenceZeroDopplerStartTime"] = np.bytes_(f"{d1}T00:54:17.000000")
        ident["secondaryZeroDopplerStartTime"] = np.bytes_(f"{d2}T00:54:17.000000")
        ident["orbitPassDirection"] = np.bytes_("Descending")
        h5[f"{g}/centerFrequency"] = 1.2575e9
        u = h5.create_group(f"{g}/unwrappedInterferogram")
        u["xCoordinates"], u["yCoordinates"] = x, y
        proj = u.create_dataset("projection", data=np.uint32(32643))
        proj.attrs["epsg_code"] = 32643
        u.create_dataset("mask", data=np.full(X.shape, 11, "uint8"), compression="gzip")
        hh = u.create_group("HH")
        hh.create_dataset("unwrappedPhase", data=phase.astype("float32"), compression="gzip")
        hh.create_dataset("coherenceMagnitude", data=coh.astype("float32"), compression="gzip")
        hh.create_dataset("connectedComponents", data=cc, compression="gzip")
        rg = h5.create_group("/science/LSAR/GUNW/metadata/radarGrid")
        cx, cy = x[::20], y[::20]
        CX, _ = np.meshgrid(cx, cy)
        inc = 34 + 12 * (CX - x.min()) / (x.max() - x.min())
        rg["xCoordinates"], rg["yCoordinates"] = cx, cy
        rg["heightAboveEllipsoid"] = np.array([-500.0, 0.0, 1000.0, 3000.0])
        rg["incidenceAngle"] = np.stack([inc] * 4).astype("float32")


def make_quake_demo(root: str | Path = "data/demo_quake", seed: int = 11) -> tuple[Path, Path, dict, dict]:
    """Write the shaken hills once (atomically); returns (gcov folder, gunw folder, reference files, event)."""
    import json
    import os
    import shutil
    import uuid

    root = Path(root)
    done = root / ".complete"
    tr = Transformer.from_crs(LS_CRS, "EPSG:4326", always_xy=True)
    scene = QuakeScene.for_bbox()
    lon, lat = tr.transform(scene.cx + 300, scene.cy + 400)
    event = dict(EQ_EVENT, lat=round(lat, 4), lon=round(lon, 4))
    if done.exists() and done.read_text().strip() == EQ_VERSION:
        return root / "gcov", root / "gunw", json.loads((root / "references.json").read_text()), event
    root.parent.mkdir(parents=True, exist_ok=True)
    tmp = root.parent / f".{root.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:6]}"
    (tmp / "gunw").mkdir(parents=True)
    # the backscatter images and reference maps are those of the landslide demo, with the town damage added
    src_gcov, refs = make_landslide_demo(tmp / "base", seed)
    shutil.move(str(src_gcov), str(tmp / "gcov"))
    shutil.move(str(tmp / "base" / "reference"), str(tmp / "reference"))
    shutil.rmtree(tmp / "base", ignore_errors=True)
    t = Transformer.from_crs("EPSG:4326", LS_CRS, always_xy=True)
    bbox, res = LS_BBOX, 20.0
    xs, ys = t.transform([bbox[0], bbox[2], bbox[0], bbox[2]], [bbox[1], bbox[1], bbox[3], bbox[3]])
    x = np.arange(np.floor(min(xs) / res) * res - 600, max(xs) + 600, res) + res / 2
    y = np.arange(np.ceil(max(ys) / res) * res + 600, min(ys) - 600, -res) - res / 2
    X, Y = np.meshgrid(x, y)
    for k, d in enumerate(LS_DATES):
        if d > LS_EVENT:  # rewrite the after images with the damage
            hh, hv = scene.backscatter(X, Y, k, np.random.default_rng(seed + 31 * k))
            write_gcov_h5(tmp / "gcov" / ls_gcov_name(d, k), x, y, hh, hv, d, epsg=32643, track=65, frame=22,
                          direction="Descending")
    for i, (a, b) in enumerate(EQ_PAIRS):
        d1, d2 = LS_DATES[a], LS_DATES[b]
        name = (f"NISAR_L2_PR_GUNW_{30 + a:03d}_065_D_022_{30 + b:03d}_4005_SH_{d1:%Y%m%d}T005417_{d1:%Y%m%d}T005451_"
                f"{d2:%Y%m%d}T005417_{d2:%Y%m%d}T005451_X05010_N_P_J_001.h5")
        write_quake_gunw(tmp / "gunw" / name, scene, d1, d2, seed + 101 * i)
    final = {k: str(root / "reference" / Path(v).name) for k, v in refs.items()}
    (tmp / "references.json").write_text(json.dumps(final))
    (tmp / ".complete").write_text(EQ_VERSION + "\n")
    if root.exists():
        shutil.rmtree(root, ignore_errors=True)
    try:
        os.rename(tmp, root)
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)
    return root / "gcov", root / "gunw", final, event


def quake_demo_config(root: str | Path = "data/demo_quake", output_dir: str = "outputs", **kw):
    from .quake import QuakeConfig

    gcov_dir, gunw_dir, refs, event = make_quake_demo(root)
    return QuakeConfig(name=kw.pop("name", "earthquake_demo_synthetic"), event=event, aoi=list(LS_BBOX),
                       gcov_source="LOCAL", gcov_dir=str(gcov_dir), gunw_source="LOCAL", gunw_dir=str(gunw_dir),
                       reference_files=refs, output_dir=output_dir, extra={"synthetic": True}, **kw)
