# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Flood run for one area: find NISAR GCOV images, map water on each date, separate floods from normal water,
count the people, fields and built-up land affected, and write maps, tables and a report."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable

import numpy as np

from ..aoi import AOI
from ..biomass.analysis import label_zones, spatial_blocks
from ..biomass.gcov import Backscatter, GCOVStages, NoGCOVError, StageEvent
from ..notes import GOOD, INFO, WARN, Note
from ..products import Product
from . import reference as R
from . import water as W

__all__ = ["FloodConfig", "FloodPipeline", "FloodResult", "FloodZone", "NoGCOVError", "summary"]

FLOOD_CODES = {"flood": 1, "flooded_vegetation": 2, "normal_water": 3, "rice_planting": 4}
CLEAR = 1.5  # a flood is clear when it is at least this many times the land that looks like water by mistake


@dataclass
class FloodConfig:
    aoi: list | str | None = None
    name: str = "flood_area"
    start: date | None = None
    end: date | None = None
    resolution_m: float = 20.0  # cells of the water and flood maps: 20 m finds channels from about 40 m width on
    analysis_m: float = 40.0  # cells on which water levels, rice, plants and people are judged (speckle ~0.5 dB)
    frequency: str = "A"
    flight_direction: str | None = None
    max_dates: int = 12
    gcov_source: str = "ASF"  # ASF (search and read remotely) or LOCAL (files in gcov_dir)
    gcov_dir: str | None = None
    permanent_occurrence: float = 75.0  # JRC occurrence (%) above which water is the river or lake itself
    rise_db: float = 3.0  # HH brightening that suggests water under vegetation
    min_zone_ha: float = 5.0
    reference_files: dict = field(default_factory=dict)  # local files instead of the web archives (demo, tests)
    output_dir: str = "outputs"
    seed: int = 7
    extra: dict = field(default_factory=dict)
    earthdata_token: str | None = field(default=None, repr=False)  # per run; never written out

    def __post_init__(self):
        for k in ("start", "end"):
            if isinstance(getattr(self, k), str):
                setattr(self, k, date.fromisoformat(getattr(self, k)))
        if self.gcov_source not in ("ASF", "LOCAL"):
            raise ValueError("gcov_source must be ASF or LOCAL")
        if self.gcov_source == "LOCAL" and not self.gcov_dir:
            raise ValueError("gcov_dir is required when gcov_source is LOCAL")
        if self.resolution_m < 20:
            raise ValueError("resolution_m must be at least 20 m (the GCOV posting is 10-20 m)")

    def get_aoi(self) -> AOI:
        if self.aoi is None:
            raise ValueError("No area configured")
        return AOI.parse(self.aoi, name=self.name)

    @property
    def split(self) -> int:
        """Into how many map cells (each way) a cell of the analysis is split."""
        return max(1, math.ceil(self.analysis_m / self.resolution_m - 1e-9))

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.name

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("earthdata_token", None)
        d["start"] = str(self.start) if self.start else None
        d["end"] = str(self.end) if self.end else None
        return d


@dataclass
class FloodZone:
    id: int
    area_ha: float
    lat: float
    lon: float
    first: date
    last: date
    days: float  # time at least a quarter of it was under water
    people: float
    cropland_ha: float
    built_ha: float
    share_seasonal: float  # share of the zone that floods often in the JRC record (occurrence 10-75 %)

    def to_row(self) -> dict:
        return {"zone": self.id, "area_ha": round(self.area_ha, 1), "latitude": round(self.lat, 5),
                "longitude": round(self.lon, 5), "first_seen": str(self.first), "last_seen": str(self.last),
                "days_flooded": round(self.days), "people": int(round(self.people)),
                "cropland_ha": round(self.cropland_ha, 1), "built_up_ha": round(self.built_ha, 1),
                "usually_floods": round(self.share_seasonal, 2)}


@dataclass
class FloodResult:
    config: FloodConfig
    products: list[Product] = field(default_factory=list)
    scenes: list[Backscatter] = field(default_factory=list)
    grid: R.Grid | None = None  # cells of the analysis: backscatter, levels, reference maps
    map_grid: R.Grid | None = None  # cells of the maps: the same area, split finer
    hv_db: np.ndarray | None = None
    hh_db: np.ndarray | None = None
    fine_db: np.ndarray | None = None  # (date, y, x) the co-polarised channel on the map cells, half precision
    ref: dict = field(default_factory=dict)
    test: np.ndarray | None = None
    checks: list = field(default_factory=list)  # WaterCheck per image (None where it could not be checked)
    levels: np.ndarray | None = None  # HH water level per image (dB)
    # on the map cells:
    water: np.ndarray | None = None  # (date, y, x) water
    flood: np.ndarray | None = None  # (date, y, x) land under water, without rice planting
    rice: np.ndarray | None = None  # (date, y, x) fields under water because rice was being planted
    rice_judged: np.ndarray | None = None  # (date,) whether later images allow to tell rice planting from a flood
    flooded_veg: np.ndarray | None = None  # (date, y, x) possible water under plants
    open_water: np.ndarray | None = None  # (date, y, x) flood water as dark as the rivers and lakes of that image
    permanent: np.ndarray | None = None
    ref_index: int | None = None
    days: np.ndarray | None = None  # days flooded per cell
    zones: list[FloodZone] = field(default_factory=list)
    zone_labels: np.ndarray | None = None
    by_date: list[dict] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    notes: list[Note] = field(default_factory=list)
    figures: dict = field(default_factory=dict)
    outputs: dict = field(default_factory=dict)
    web_map: str | None = None  # the interactive map as HTML, once it has been drawn

    def slim(self) -> None:
        """Draw the interactive map, then let go of the maps and images: enough to show the results page again and again,
        without holding hundreds of MB per visitor."""
        from .webmap import flood_map

        if self.web_map is None:
            self.web_map = flood_map(self).get_root().render()
        for name in ("hv_db", "hh_db", "fine_db", "test", "water", "flood", "rice", "flooded_veg", "open_water", "permanent",
                     "days", "zone_labels"):
            setattr(self, name, None)
        self.ref = {}

    @property
    def dates(self) -> list[date]:
        return [s.date for s in self.scenes]

    @property
    def synthetic(self) -> bool:
        return bool(self.config.extra.get("synthetic"))

    def on_map(self, a: np.ndarray) -> np.ndarray:
        """An array on the cells of the analysis, on the finer map cells."""
        f = self.map_grid.shape[0] // self.grid.shape[0]
        return a if f == 1 else np.repeat(np.repeat(a, f, axis=-2), f, axis=-1)

    def share(self, mask: np.ndarray) -> np.ndarray:
        """The share (0-1) of each analysis cell that a mask on the map cells covers."""
        ny, nx = self.grid.shape
        f = mask.shape[0] // ny
        return mask.reshape(ny, f, nx, f).mean(axis=(1, 3), dtype="float32")

    @property
    def co_pol(self) -> np.ndarray | None:
        """HH (or VV) when the images have it, else HV: water is darkest in the co-polarised channel."""
        if self.hh_db is not None and np.isfinite(self.hh_db).any():
            return self.hh_db
        return self.hv_db

    @property
    def peak_index(self) -> int | None:
        if not self.by_date:
            return None
        return int(np.argmax([d["flood_km2"] for d in self.by_date]))

    @property
    def clear(self) -> bool:
        """Whether the largest flood stands out from the land that looks like water by mistake on an ordinary image."""
        if self.peak_index is None:
            return False
        most = self.by_date[self.peak_index]["flood_km2"]
        return most > 0 and most >= CLEAR * self.stats.get("error_km2", 0.0)


class FloodPipeline(GCOVStages):
    min_dates_note = "water can be mapped, but a flood needs a drier image to compare with; use a longer period"

    @property
    def cell_m(self) -> float:
        return self.cfg.resolution_m * self.cfg.split

    @property
    def fine_m(self) -> float | None:
        return self.cfg.resolution_m if self.cfg.split > 1 else None

    def __init__(self, cfg: FloodConfig, on_event: Callable[[StageEvent], None] | None = None):
        self.cfg = cfg
        self.aoi = cfg.get_aoi()
        self.result = FloodResult(config=cfg)
        self.on_event = on_event or (lambda e: None)
        self._asf_session = None

    def emit(self, stage: str, message: str, notes: list[Note] | None = None, progress=None):
        notes = notes or []
        self.result.notes.extend(notes)
        self.on_event(StageEvent(stage, message, notes, progress))

    # ------------------------------------------------------------------ reference data
    def reference(self) -> None:
        r, cfg, grid = self.result, self.cfg, self.result.grid
        if r.map_grid is None:
            r.map_grid = grid
        files = cfg.reference_files or {}
        offline = bool(files)
        notes = []
        for key, label, reader, cells in (("occurrence", "JRC Global Surface Water", R.occurrence, grid),
                                          ("population", "the HRSL population map", R.population, r.map_grid)):
            if offline and not files.get(key):
                continue
            try:
                r.ref[key] = reader(cells, [files[key]] if files.get(key) else None)
            except OSError as e:
                notes.append(Note("reference", WARN, f"{label} could not be read ({str(e)[:160]})."))
        if not offline or files.get("worldcover"):
            try:
                r.ref["worldcover"] = R.worldcover(grid, [files["worldcover"]] if files.get("worldcover") else None)
            except OSError as e:
                notes.append(Note("reference", WARN, f"ESA WorldCover could not be read ({str(e)[:160]}); cropland "
                                                     "and built-up land are not counted."))
        occ = r.ref.get("occurrence")
        if occ is not None:
            seasonal = np.nanmean((occ >= 10) & (occ < cfg.permanent_occurrence))
            notes.append(Note("reference", INFO, f"JRC Global Surface Water (1984-2021): {np.nanmean(occ >= cfg.permanent_occurrence):.0%} "
                                                 f"of the area is (nearly) always water, and {seasonal:.0%} is often "
                                                 "under water in some seasons (floodplain, wetlands)."))
        pop = r.ref.get("population")
        if pop is not None:
            notes.append(Note("reference", INFO, f"About {pop.sum():,.0f} people live in the area (HRSL)."))
        self.emit("reference", "Added the water record, land cover and population", notes)

    # ------------------------------------------------------------------ water and floods
    def water(self) -> None:
        r, cfg = self.result, self.cfg
        cube = r.co_pol
        occ = r.ref.get("occurrence")
        if occ is None:
            raise RuntimeError("The JRC Global Surface Water record could not be read, so water cannot be told from "
                               "land reliably here. Try again later.")
        wc = r.ref.get("worldcover")
        known_water, dry_land, level_used = W.reference_classes(occ, wc)
        r.test = spatial_blocks(r.grid.shape, max(3, round(2000 / self.cell_m)), seed=cfg.seed)
        own = [W.check_image(c, known_water, dry_land, r.test) for c in cube]
        r.levels, med, drier = W.common_levels(cube, own, known_water)
        r.checks = [W.score(c, lv, known_water, dry_land, r.test, o) for c, lv, o in zip(cube, r.levels, own)]
        valid = np.isfinite(cube)
        ordinary = W.drier_images(W.water_maps(cube, r.levels), valid)
        # the driest image is chosen with one common level, so a level moved for wind cannot make an image "drier"
        r.ref_index = W.reference_index(W.water_maps(cube, np.full(len(cube), med)), valid)
        permanent = np.nan_to_num(occ) >= cfg.permanent_occurrence
        if wc is not None:
            permanent |= np.nan_to_num(wc["water"]) >= 0.5
        crop = None if wc is None else np.nan_to_num(wc["crop"]) >= 0.5

        if r.fine_db is None:  # the maps have the cells of the analysis
            r.fine_db = cube.astype("float16")
        cell, km2 = r.map_grid.res, r.map_grid.cell_ha / 100
        for k in range(len(cube)):
            r.fine_db[k] = W.despeckle(r.fine_db[k], cell)
        r.permanent = r.on_map(permanent)
        normal = r.permanent | W.map_water(r.fine_db[r.ref_index], r.levels[r.ref_index], cell)
        both = all(a is not None and np.isfinite(a).any() for a in (r.hh_db, r.hv_db)) and len(r.scenes) > 1
        size = max(3, 2 * round(100 / self.cell_m) + 1)

        def mapped(k, level):
            """Water on one image at this level, the part of it that is not normally there, and the clearly dark cells."""
            water, core = W.map_water(r.fine_db[k], level, cell), r.fine_db[k] < level - W.CORE_DB
            return water, W.new_water(water, normal, core, cell), core

        def rice_fields(new):
            """Rice planting among new water, on the cells of the analysis; ``new``: {image: map}."""
            under = np.zeros(cube.shape, bool)
            for k, a in new.items():
                under[k] = r.share(a) >= 0.25
            return W.rice_planting(r.hh_db, r.hv_db, under, r.dates, crop, cells=size)

        def km2_at(k, level):
            """The size of the flood on one image if the water level were this."""
            _, new, core = mapped(k, level)
            return float((W.patches(new & ~r.on_map(rice_fields({k: new})[0][k]), core, cell) if both else new).sum() * km2)

        r.water, r.flood = np.zeros(r.fine_db.shape, bool), np.zeros(r.fine_db.shape, bool)
        for k, level in enumerate(r.levels):
            r.water[k], r.flood[k], _ = mapped(k, level)
        if both:
            fields, r.rice_judged = rice_fields(dict(enumerate(r.flood)))
            r.rice = r.on_map(fields) & r.flood
            for k, level in enumerate(r.levels):
                r.flood[k] = W.patches(r.flood[k] & ~r.rice[k], r.fine_db[k] < level - W.CORE_DB, cell)
        r.open_water = W.open_water(r.fine_db, r.water, r.flood, r.permanent)
        most = int(np.argmax(r.flood.sum(axis=(1, 2))))
        if r.flood[most].any():  # shallow water has no sharp edge: how much the size hangs on the level
            r.stats["peak_range_km2"] = [km2_at(most, r.levels[most] + d) for d in (-W.LEVEL_SURE_DB, W.LEVEL_SURE_DB)]
        wet = np.stack([r.share(w if r.rice is None else w & ~r.rice[k]) for k, w in enumerate(r.water)])
        r.stats["error_km2"] = float(W.ordinary_error(wet, ordinary, dry_land) * (~normal).sum() * km2)
        notes = []
        # scored on the drier images: on a flood day, never-wet land may truly be under water
        ok = [c for c, dr in zip(r.checks, drier) if c is not None and dr] or [c for c in r.checks if c is not None]
        if ok:
            det = float(np.median([c.detection for c in ok]))
            fa = float(np.median([c.false_alarm for c in ok]))
            ba = float(np.median([c.balanced_accuracy for c in ok]))
            gap = float(np.median([c.land_db - c.water_db for c in ok]))
            r.stats.update(water_detection=det, water_false_alarm=fa, water_balanced_accuracy=ba,
                           water_level_db=med, water_land_gap_db=gap, known_water_level=level_used)
            lvl = GOOD if ba >= 0.9 else (INFO if ba >= 0.75 else WARN)
            known = "permanent" if level_used >= 90 else f"usually (at least {level_used}% of the time)"
            notes.append(Note("water", lvl,
                              f"Water is {gap:.0f} dB darker than dry land in NISAR's co-polarised channel here. On "
                              f"held-out blocks the app finds {det:.0%} of the water the JRC record shows as {known} "
                              f"water, and calls {fa:.0%} of never-wet land water (median over the drier images, "
                              f"where never-wet land should be dry; balanced accuracy {ba:.0%})."))
        if len(r.scenes) > 1:
            ref_date = r.dates[r.ref_index]
            seen = r.on_map(valid.all(axis=0))
            share = float(r.water[r.ref_index][seen].mean()) if seen.any() else math.nan
            notes.append(Note("water", INFO, f"Driest image: {ref_date} ({share:.0%} of the area under water); floods are "
                                             "water that is not there on that image and is not permanent water."))
            if 6 <= ref_date.month <= 9 and self.aoi.bounds[1] > 5:
                notes.append(Note("water", WARN, f"The driest image ({ref_date:%d %b}) is itself in the monsoon, so water "
                                                 "already there that day is treated as normal and not counted as flood. "
                                                 "NISAR images over India start in June 2026, so a dry-season image "
                                                 "comes from about November onwards."))
        plants, near = None, wet >= 0.5
        if both:  # low plants in water: both channels fell; not where rice was being planted, and only once that is known
            plants = W.water_under_plants(r.hh_db, r.hv_db, r.levels, wet, ordinary, self.cell_m)
            plants &= ~permanent & r.rice_judged[:, None, None]
            plants &= ~W.rice_planting(r.hh_db, r.hv_db, plants, r.dates, crop, cells=size)[0]
        if wc is not None and r.hh_db is not None and np.isfinite(r.hh_db).any() and len(r.scenes) > 1:
            # trees and tall plants in water: HH rises. Cropland is left out: rice paddies are flooded on purpose
            tall = (np.nan_to_num(wc["tree"]) + np.nan_to_num(wc["mangrove"]) + np.nan_to_num(wc.get("wetland", 0))) >= 0.5
            under_trees = W.flooded_vegetation(r.hh_db, ordinary, tall & ~permanent, near, cfg.rise_db, cube_hv_db=r.hv_db,
                                               near_water=near | permanent[None],
                                               near_cells=max(1, round(1000 / self.cell_m)))
            plants = under_trees if plants is None else plants | under_trees
        if plants is not None:
            r.flooded_veg = np.stack([r.on_map(p) & ~w & ~normal for p, w in zip(plants, r.water)])
        self.emit("water", "Mapped water on every image", notes)

    def impacts(self) -> None:
        r, cfg = self.result, self.cfg
        dates, km2 = r.dates, r.map_grid.cell_ha / 100
        pop = r.ref.get("population")  # on the map cells: a house beside the water does not stand in it
        wc = r.ref.get("worldcover")
        crop = np.nan_to_num(wc["crop"]) if wc is not None else None
        built = np.nan_to_num(wc["built"]) if wc is not None else None
        ha = r.grid.cell_ha

        def people(mask):
            return None if pop is None else float(pop[mask].sum())

        def land(share, mask):
            """Hectares of a kind of land under a map mask, from its share of each analysis cell."""
            return None if share is None else float((share * r.share(mask)).sum() * ha)

        r.by_date = []
        for k, d in enumerate(dates):
            f = r.flood[k]
            row = {"date": str(d), "water_km2": float(r.water[k].sum() * km2), "flood_km2": float(f.sum() * km2),
                   "open_km2": float(r.open_water[k].sum() * km2) if r.open_water is not None else None,
                   "rice_km2": float(r.rice[k].sum() * km2) if r.rice is not None and r.rice_judged[k] else None,
                   "people": people(f), "cropland_ha": land(crop, f), "built_ha": land(built, f),
                   "flooded_veg_km2": float(r.flooded_veg[k].sum() * km2) if r.flooded_veg is not None else None}
            r.by_date.append(row)
        ever = r.flood.any(axis=0)
        r.days = W.duration_days(r.flood, dates)
        st = r.stats
        st.update(flood_max_km2=float(ever.sum() * km2), people_max=people(ever),
                  cropland_max_ha=land(crop, ever), built_max_ha=land(built, ever))
        if r.flooded_veg is not None:
            st["flooded_veg_max_km2"] = float(r.flooded_veg.any(axis=0).sum() * km2)
        peak = r.peak_index
        if peak is not None:
            pk = r.by_date[peak]
            st.update(peak_date=str(dates[peak]), peak_km2=pk["flood_km2"], peak_people=pk["people"],
                      peak_open_km2=pk["open_km2"], peak_veg_km2=pk["flooded_veg_km2"], clear=r.clear)
        planted = [d["rice_km2"] or 0.0 for d in r.by_date]
        if max(planted) > 0:
            st.update(rice_date=str(dates[int(np.argmax(planted))]), rice_km2=max(planted),
                      rice_max_km2=float(r.rice.any(axis=0).sum() * km2))
        # zones: connected patches of land flooded at least once
        lab, n = label_zones(ever, max(1, math.ceil(cfg.min_zone_ha / r.map_grid.cell_ha - 1e-9)))
        zones = []
        if n:
            where, per_cell = np.nonzero(lab), (r.map_grid.res / r.grid.res) ** 2
            ids = lab[where]
            size = np.bincount(ids, minlength=n + 1).astype("float64")
            size[0] = 1

            def add(values):
                """A map quantity summed per zone."""
                return np.bincount(ids, weights=values, minlength=n + 1)

            def cells(values):
                """An analysis quantity (per cell) at the map cells of the zones."""
                f = round(r.grid.res / r.map_grid.res)
                return np.zeros(len(ids)) if values is None else values[where[0] // f, where[1] // f]

            from pyproj import Transformer

            lon, lat = Transformer.from_crs(r.grid.crs, "EPSG:4326", always_xy=True).transform(
                add(r.map_grid.x[where[1]]) / size, add(r.map_grid.y[where[0]]) / size)
            share = np.stack([add(f[where].astype("float32")) / size for f in r.flood])
            occ = cells(np.nan_to_num(r.ref.get("occurrence", np.zeros(r.grid.shape))))
            who = np.zeros(n + 1) if pop is None else add(pop[where])
            fields, houses = (add(cells(v)) * per_cell * ha for v in (crop, built))
            often = add(((occ >= 10) & (occ < cfg.permanent_occurrence)).astype("float32")) / size
            weights = W.days_per_image(dates)
            for z in range(1, n + 1):
                seen = [k for k in range(len(dates)) if share[k, z] >= 0.05] or [int(np.argmax(share[:, z]))]
                zones.append(FloodZone(
                    id=z, area_ha=float(size[z] * r.map_grid.cell_ha), lat=float(lat[z]), lon=float(lon[z]),
                    first=dates[seen[0]], last=dates[seen[-1]], days=float(weights[share[:, z] >= 0.25].sum()),
                    people=float(who[z]), cropland_ha=float(fields[z]), built_ha=float(houses[z]),
                    share_seasonal=float(often[z])))
        zones.sort(key=lambda z: -z.people if pop is not None else -z.area_ha)
        r.zones, r.zone_labels = zones, lab
        notes = []
        if peak is not None and st["flood_max_km2"] > 0:
            pk = r.by_date[peak]
            text = (f"Largest flood extent on {dates[peak]}: {pk['flood_km2']:,.1f} km²"
                    + (f", with about {pk['people']:,.0f} people living in it or right beside it"
                       if pk["people"] is not None else "")
                    + (f", including {pk['cropland_ha']:,.0f} ha of cropland" if pk["cropland_ha"] else "") + ".")
            notes.append(Note("impact", WARN, text) if r.clear else Note("impact", INFO, unclear_text(r)))
            notes += [Note("impact", INFO, t) for t in water_texts(r)]
            notes.append(Note("impact", INFO,
                              f"Land {'flooded' if r.clear else 'that looked flooded'} on at least one image: "
                              f"{st['flood_max_km2']:,.1f} km² in {len(zones)} zone{'s' if len(zones) != 1 else ''} of "
                              f"{cfg.min_zone_ha:g} ha or more"
                              + (f"; about {st['people_max']:,.0f} people live in them or right beside them"
                                 if st["people_max"] is not None else "") + ("." if r.clear else ". Much of it is probably a mistake.")))
            seasonal = sum(z.area_ha * z.share_seasonal for z in zones) / max(sum(z.area_ha for z in zones), 1e-9)
            notes.append(Note("impact", INFO,
                              f"{seasonal:.0%} of the flooded land floods often in the JRC record (seasonal floodplain); "
                              f"the rest floods rarely in it. The record is built from Landsat, which seldom sees "
                              f"through monsoon clouds, so it undercounts monsoon floods: 'rarely' may still mean most "
                              f"monsoons."))
        else:
            notes.append(Note("impact", GOOD, "No flooding beyond the driest image's water and permanent water was "
                                              "found in this period."))
        if st.get("flooded_veg_max_km2"):
            notes.append(Note("impact", INFO,
                              f"Possible water under plants (between grass, reeds and drowned crops both channels fall, "
                              f"under trees HH rises): {st['flooded_veg_max_km2']:,.1f} km² at some time in the period, not "
                              "counted as flood. A weak sign: in photographs of two Indian floodplains about half of such "
                              "land was wet."))
        self.emit("impact", f"Found {len(zones)} flood zones", notes)

    # ------------------------------------------------------------------ outputs
    def figures(self) -> None:
        from . import figures as F

        r = self.result
        self.emit("figures", "Drawing maps")
        for name, fn in F.ALL.items():
            try:
                r.figures[name] = {t: fn(r, t) for t in ("light", "dark")}
            except F.Skip:
                continue

    def extent_map(self) -> np.ndarray:
        """1 = flood, 2 = possible water under plants, 3 = normal water, 4 = rice planting; 0 = dry."""
        r = self.result
        out = np.zeros(r.map_grid.shape, dtype="uint8")
        if r.rice is not None:
            out[r.rice.any(axis=0)] = FLOOD_CODES["rice_planting"]
        out[r.permanent | r.water[r.ref_index]] = FLOOD_CODES["normal_water"]
        if r.flooded_veg is not None:
            out[r.flooded_veg.any(axis=0)] = FLOOD_CODES["flooded_vegetation"]
        out[r.flood.any(axis=0)] = FLOOD_CODES["flood"]
        return out

    def write_outputs(self) -> Path:
        from .. import provenance
        from .report import build_report

        r, cfg = self.result, self.cfg
        out = cfg.run_dir
        out.mkdir(parents=True, exist_ok=True)
        tags = {k.upper(): v for k, v in provenance().items()}
        layers = [("flood_extent", self.extent_map().astype("float32"), r.map_grid), ("days_flooded", r.days, r.map_grid)]
        if r.peak_index is not None:
            layers.append((f"water_{r.dates[r.peak_index]}", r.water[r.peak_index].astype("float32"), r.map_grid))
        layers.append(("nisar_copol_db_driest", r.co_pol[r.ref_index], r.grid))
        for key, arr, grid in layers:
            path = out / f"{key}.tif"
            grid.da(arr, key).rio.to_raster(path, driver="GTiff", compress="deflate", tags=tags)
            r.outputs[key] = str(path)
        if r.by_date:
            import csv

            path = out / "flood_by_date.csv"
            with path.open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(r.by_date[0]))
                w.writeheader()
                w.writerows(r.by_date)
            r.outputs["by_date_csv"] = str(path)
        if r.zones:
            import csv

            path = out / "flood_zones.csv"
            rows = [z.to_row() for z in r.zones]
            with path.open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            r.outputs["zones_csv"] = str(path)
            gj = out / "flood_zones.geojson"
            gj.write_text(json.dumps(zones_geojson(r), default=str))
            r.outputs["zones_geojson"] = str(gj)
        fig_dir = out / "figures"
        fig_dir.mkdir(exist_ok=True)
        for name, themes in r.figures.items():
            (fig_dir / f"{name}.png").write_bytes(themes["light"])
        (out / "metrics.json").write_text(json.dumps(summary(r), indent=2, default=str))
        r.outputs["metrics"] = str(out / "metrics.json")
        report = out / "report.html"
        report.write_text(build_report(r), encoding="utf-8")
        r.outputs["report"] = str(report)
        self.emit("report", f"Wrote the report, maps and tables to {out}")
        return report

    def run(self) -> FloodResult:
        self.search()
        self.load()
        self.reference()
        self.water()
        self.result.fine_db = None  # the small cells were only needed to map the water
        self.impacts()
        self.figures()
        self.write_outputs()
        return self.result


def unclear_text(r: FloodResult) -> str:
    """What to say when the largest flood is no larger than the app's own mistakes."""
    pk = r.by_date[r.peak_index]
    return (f"No clear flood between {r.dates[0]} and {r.dates[-1]}: the most was {pk['flood_km2']:,.1f} km² of land under "
            f"water on {r.dates[r.peak_index]}, and on an ordinary image up to {r.stats['error_km2']:,.0f} km² of dry land "
            "looks like water here by mistake.")


def water_texts(r: FloodResult) -> list[str]:
    """What else to say about the water: rice planting, images too recent to tell, shallow water."""
    st, pk, out = r.stats, r.by_date[r.peak_index], []
    if st.get("rice_km2", 0) >= 1:
        out.append(f"Rice planting is not counted as flood: on {st['rice_date']}, {st['rice_km2']:,.0f} km² of fields stood "
                   "under water, and within weeks their echo rose as only a young rice crop's does. Where rice is sown "
                   "thinly, some of these fields may still be in the flood figures.")
    if not r.clear:
        return out
    if r.rice_judged is not None and pk["rice_km2"] is None and (pk["cropland_ha"] or 0) > 50 * pk["flood_km2"]:
        out.append(f"The image of {r.dates[r.peak_index]} is too recent to tell a flood from rice fields filled for "
                   "planting (in India mostly June to August). An image five weeks later would show whether rice grew "
                   "there. Until then, compare with a photograph or with local reports.")
    flood, open_km2 = pk["flood_km2"], pk["open_km2"]
    if open_km2 is not None and open_km2 < 0.9 * flood:
        out.append(f"About {open_km2:,.0f} km² of the flood is as dark as open water. The other {flood - open_km2:,.0f} km² is "
                   "shallow or patchy water, some of it with plants in it.")
    low, high = st.get("peak_range_km2") or (flood, flood)
    if high - low > 0.05 * flood:
        out.append(f"The size is not exact, because shallow water has no sharp edge: with a water level {W.LEVEL_SURE_DB:g} dB "
                   f"lower or higher it would be {low:,.0f} or {high:,.0f} km².")
    return out


def zones_geojson(r: FloodResult, calm_m: float = 0.0, most: int | None = None) -> dict:
    """Outlines of the flood zones in degrees, true to about one map cell. With ``calm_m`` they are for looking at: gaps and
    inlets narrower than twice that are closed, and holes left out. ``most``: only the first so many zones."""
    import rasterio.features
    import shapely
    from pyproj import Transformer
    from shapely.geometry import mapping, shape
    from shapely.ops import unary_union

    tr, feats, shapes = Transformer.from_crs(r.grid.crs, "EPSG:4326", always_xy=True), [], {}

    def degrees(xy):
        return np.round(np.column_stack(tr.transform(xy[:, 0], xy[:, 1])), 5)  # 5 decimals are about a metre

    if r.zones:
        for g, v in rasterio.features.shapes(r.zone_labels.astype("int32"), mask=r.zone_labels > 0, connectivity=8,
                                             transform=r.map_grid.transform):
            shapes.setdefault(int(v), []).append(shape(g))
    for z in r.zones[:most]:
        if z.id in shapes:
            outline = unary_union(shapes[z.id]).simplify(r.map_grid.res)
            if calm_m:
                closed = outline.buffer(calm_m, quad_segs=2).buffer(-calm_m, quad_segs=2)
                outline = unary_union([shapely.Polygon(p.exterior) for p in getattr(closed, "geoms", [closed])]).simplify(
                    2 * r.map_grid.res)
            outline = shapely.transform(outline, degrees)
            feats.append({"type": "Feature", "geometry": mapping(outline), "properties": z.to_row()})
    return {"type": "FeatureCollection", "features": feats}


def summary(r: FloodResult) -> dict:
    from .. import provenance

    return {
        "software": provenance(),
        "config": r.config.to_dict(),
        "images": [{"date": str(s.date), "name": s.name, "track": s.track, "direction": s.direction,
                    "frame": s.frame, "valid_fraction": round(s.valid_fraction, 3)} for s in r.scenes],
        "driest_image": str(r.dates[r.ref_index]) if r.ref_index is not None else None,
        "water_levels_db": [round(float(v), 2) for v in (r.levels if r.levels is not None else [])],
        "water_checks": [c.to_dict() if c is not None else None for c in r.checks],
        "by_date": r.by_date,
        "stats": r.stats,
        "zones": [z.to_row() for z in r.zones],
        "notes": [n.to_dict() for n in r.notes],
        "citations": {**R.CITATIONS},
    }
