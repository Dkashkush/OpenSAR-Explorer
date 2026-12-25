# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Flood run for one area: find NISAR GCOV images, map water on each date, separate floods from normal water,
count the people, fields and built-up land affected, and write maps, tables and a report.

All tracks over the area are used. They are read and mapped one after the other, each judged by itself, and only then put in
order of time (see ``water``)."""

from __future__ import annotations

import functools
import json
import math
import os
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime
from pathlib import Path
from typing import Callable

import numpy as np

from ..aoi import AOI
from ..biomass.analysis import label_zones, spatial_blocks
from ..biomass.gcov import (Backscatter, GCOVStages, NoGCOVError, Stack, StageEvent, choose_tracks, parse_gcov_name,
                            thin_dates)
from ..memory import give_back
from ..notes import GOOD, INFO, WARN, Note
from ..products import Product
from . import reference as R
from . import water as W

__all__ = ["FloodConfig", "FloodPipeline", "FloodResult", "FloodZone", "Masks", "NoGCOVError", "Track", "summary"]

FLOOD_CODES = {"flood": 1, "flooded_vegetation": 2, "normal_water": 3, "rice_planting": 4}
CLEAR = 1.5  # a flood is clear when it is at least this many times the land that looks like water by mistake
SEES = 0.9  # a second track must see at least this share of what the first one sees
SECOND_LOOK = 4  # days: how close another track's pass must be to look at the same flood again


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
    max_dates: int = 60  # images in all, spread over the tracks and the period
    all_tracks: bool = True  # False: only the track that suits the area best (quicker, fewer images)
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


class Masks:
    """A yes/no map for every image, eight cells to a byte: with dozens of images plain arrays would not fit."""

    def __init__(self, shape, bits=()):
        self.shape, self.bits = tuple(shape), list(bits)

    @staticmethod
    def pack(mask: np.ndarray) -> np.ndarray:
        return np.packbits(mask)

    def _whole(self, bits: np.ndarray) -> np.ndarray:
        return np.unpackbits(bits, count=self.shape[0] * self.shape[1]).reshape(self.shape).view(bool)

    def __len__(self) -> int:
        return len(self.bits)

    def __getitem__(self, k: int) -> np.ndarray:
        return self._whole(self.bits[k])

    def any(self, axis: int | None = None):
        """With ``axis=0`` the map of cells marked on at least one image, otherwise whether any cell is."""
        ever = functools.reduce(np.bitwise_or, self.bits)
        return self._whole(ever) if axis == 0 else bool(ever.any())

    def twice(self) -> np.ndarray:
        """The map of cells marked on at least two images."""
        once = again = np.zeros_like(self.bits[0])
        for b in self.bits:
            once, again = once | b, again | (once & b)
        return self._whole(again)


@dataclass
class Track:
    """One track: the same ground, always seen from the same side and at the same angle."""

    number: int | None
    direction: str | None  # ASCENDING (flying north) or DESCENDING
    frames: str
    images: int
    driest: date  # its driest image ...
    normal: np.ndarray  # ... and the water that is always there or was there on that image (map cells)
    level_db: float
    error_km2: float = 0.0  # dry land that looks like water by mistake on an ordinary image

    def to_dict(self) -> dict:
        return {"track": self.number, "direction": self.direction, "frames": self.frames, "images": self.images,
                "driest_image": str(self.driest), "water_level_db": round(self.level_db, 2),
                "error_km2": round(self.error_km2, 1)}


@dataclass
class _Look:
    """One image after its water is mapped by itself. Maps are packed; "coarse" ones have the cells of the analysis."""

    scene: Backscatter
    start: datetime
    track: int  # index into the tracks
    level: float
    check: W.WaterCheck | None
    db: np.ndarray  # the co-polarised channel on the cells of the analysis, half precision
    water: np.ndarray
    new: np.ndarray  # water that is not normally there ...
    core: np.ndarray  # ... and its clearly dark cells
    steps: bytes  # the image in steps around its level, compressed: to map it again with a slightly different level
    open: np.ndarray | None  # cells as dark as the rivers and lakes of the image
    grew: np.ndarray | None  # coarse: a young rice crop shows up here afterwards
    fields: np.ndarray | None  # coarse: fields being planted, by this track alone
    judged: bool
    plants: np.ndarray | None  # coarse: possible water under plants
    ordinary: bool  # one of the drier images of its track


@dataclass
class FloodResult:
    config: FloodConfig
    products: list[Product] = field(default_factory=list)
    scenes: list[Backscatter] = field(default_factory=list)  # the images of all tracks, in order of time
    tracks: list[Track] = field(default_factory=list)  # the one that suits the area best comes first
    track_of: list[int] = field(default_factory=list)  # per image, its track (index into ``tracks``)
    grid: R.Grid | None = None  # cells of the analysis: backscatter, levels, reference maps
    map_grid: R.Grid | None = None  # cells of the maps: the same area, split finer
    co_pol: np.ndarray | None = None  # (image, y, x) HH (or VV, else HV) in dB on the cells of the analysis
    ref: dict = field(default_factory=dict)
    test: np.ndarray | None = None
    checks: list = field(default_factory=list)  # WaterCheck per image (None where it could not be checked)
    levels: np.ndarray | None = None  # water level per image (dB)
    # on the map cells, one map per image:
    water: Masks | None = None
    flood: Masks | None = None  # land under water, without rice planting
    rice: Masks | None = None  # fields under water because rice was being planted
    flooded_veg: Masks | None = None  # possible water under plants
    open_water: Masks | None = None  # flood water as dark as the rivers and lakes of that image
    rice_judged: np.ndarray | None = None  # per image, whether later images allow to tell rice planting from a flood
    permanent: np.ndarray | None = None
    ref_index: int | None = None  # the driest image of the first track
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
        for name in ("co_pol", "test", "water", "flood", "rice", "flooded_veg", "open_water", "permanent", "days",
                     "zone_labels"):
            setattr(self, name, None)
        self.tracks = [replace(t, normal=None) for t in self.tracks]
        self.ref = {}
        give_back()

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
    def normal(self) -> np.ndarray:
        """The rivers and lakes: water that is always there or was there on the first track's driest image."""
        return self.tracks[0].normal

    def look(self, k: int) -> str:
        """Which pass image ``k`` is, for people: 'track 98, flying north'."""
        s = self.scenes[k]
        way = {"ASCENDING": ", flying north", "DESCENDING": ", flying south"}.get(s.direction or "", "")
        return f"track {s.track}{way}" if s.track is not None else "its only track"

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
        return most > 0 and most >= CLEAR * self.stats.get("error_km2", 0.0)  # of the track that saw it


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
        self.groups: list[list[Product]] = []  # the images of each track, the best track first
        self.looks: list[_Look] = []

    def emit(self, stage: str, message: str, notes: list[Note] | None = None, progress=None):
        notes = notes or []
        self.result.notes.extend(notes)
        self.on_event(StageEvent(stage, message, notes, progress))

    # ------------------------------------------------------------------ search
    def search(self) -> list[Product]:
        """The images of every track that covers the area (or only of the best one)."""
        cfg = self.cfg
        found = self.find()
        self.on_event(StageEvent("search", f"Found {len(found)} NISAR files; looking which tracks really see the area"))
        groups, notes = choose_tracks(found, SEES, look=self.really_seen, one=not cfg.all_tracks)
        dates = [len({p.date1 for p in g}) for g in groups]
        if 0 < cfg.max_dates < sum(dates):
            share = cfg.max_dates / sum(dates)
            groups = [thin_dates(g, max(min(n, 4), round(n * share))) for g, n in zip(groups, dates)]
            notes.append(Note("search", INFO, f"{sum(dates)} images are available; {sum(len({p.date1 for p in g}) for g in groups)} "
                                              "spread over the period are used, to keep the run quick. Raise 'Images to use' "
                                              "for more."))
        self.groups = groups
        self.result.products = kept = sorted((p for g in groups for p in g), key=lambda p: (p.date1, p.track or 0, p.frame or 0))
        n = len({(p.track, p.date1) for p in kept})
        if n < 3:
            notes.append(Note("search", WARN, f"Only {n} image(s): {self.min_dates_note}."))
        self.emit("search", f"Selected {n} NISAR GCOV images ({kept[0].date1} to {kept[-1].date1})", notes)
        return kept

    # ------------------------------------------------------------------ reference data
    def reference(self) -> None:
        r, cfg, grid = self.result, self.cfg, self.result.grid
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

    # ------------------------------------------------------------------ water, track by track
    def map_floods(self) -> None:
        """Read and map the tracks one after the other (each needs its own levels, and memory stays small), then put their
        images together."""
        r = self.result
        self.announce(r.products)
        done, total = 0, len(r.products)
        for n, group in enumerate(self.groups):
            name = f"track {group[0].track}"
            try:
                stack, notes = self.stack(group, r.grid, done, total)
                if n == 0:
                    r.grid, r.map_grid = stack.grid, stack.map_grid or stack.grid
                self.emit("load", f"Read the {len(stack.scenes)} images of {name}", notes)
                if n == 0:
                    self.reference()
                self.water(stack)
            except (NoGCOVError, ValueError) as e:
                if n == 0:
                    raise
                self.emit("load", f"Left out {name}", [Note("load", WARN, f"NISAR's {name} could not be used: {e}")])
            done += len(group)
            stack = None  # let go of its images before the next track is read
            give_back()
        self.join()

    def water(self, s: Stack) -> None:
        """Map the water on every image of one track: with its own level, against its own driest image, and with its own look
        at rice and plants."""
        r, cfg = self.result, self.cfg
        occ = r.ref.get("occurrence")
        if occ is None:
            raise RuntimeError("The JRC Global Surface Water record could not be read, so water cannot be told from "
                               "land reliably here. Try again later.")
        wc = r.ref.get("worldcover")
        known_water, self.dry_land, self.level_used = W.reference_classes(occ, wc)
        if r.test is None:
            r.test = spatial_blocks(r.grid.shape, max(3, round(2000 / self.cell_m)), seed=cfg.seed)
        name = f"track {s.scenes[0].track}"
        # images that cannot be compared with the others: too little of the area, or water as bright as land
        if self.looks:
            most = float(np.median([a.scene.valid_fraction for a in self.looks]))
            s = self._without(s, np.array([c.valid_fraction < SEES * most for c in s.scenes]),
                              f"{name} sees too little of the area on these dates")
        own = [W.check_image(c, known_water, self.dry_land, r.test) for c in self._co(s)]
        bad = W.unusable(own)
        s = self._without(s, bad, f"wind or heavy rain had made the water almost as bright as the land ({name})")
        own, cube, dates = [c for c, b in zip(own, bad) if not b], self._co(s), s.dates
        if self.looks and len(cube) < 3:  # too few to tell what is normal on this track
            raise ValueError(f"only {len(cube)} image(s) of it are usable")
        levels, base, _ = W.common_levels(cube, own, known_water)
        valid = np.isfinite(cube)
        ordinary = W.drier_images(W.water_maps(cube, levels), valid)
        # the driest image is chosen with one common level, so a level moved for wind cannot make an image "drier"
        ref = W.reference_index(W.water_maps(cube, np.full(len(cube), base)), valid)
        permanent = np.nan_to_num(occ) >= cfg.permanent_occurrence
        if wc is not None:
            permanent |= np.nan_to_num(wc["water"]) >= 0.5
        crop = None if wc is None else np.nan_to_num(wc["crop"]) >= 0.5

        fine, cell = s.fine_db if s.fine_db is not None else cube.astype("float16"), r.map_grid.res

        def calm(k: int) -> None:
            fine[k] = W.despeckle(fine[k], cell)

        self._on_cores(calm, range(len(cube)))
        r.permanent = r.on_map(permanent)
        normal = r.permanent | W.map_water(fine[ref], levels[ref], cell)
        both = all(a is not None and np.isfinite(a).any() for a in (s.hh_db, s.hv_db)) and len(cube) > 1
        size = self._around
        grew, judged = None, np.zeros(len(cube), bool)
        if both:
            parts = [W.crop_after(s.hh_db[:, i], s.hv_db[:, i], dates, None if crop is None else crop[i]) + (keep,)
                     for i, keep in W.strips(len(crop) if crop is not None else cube.shape[1], 2)]
            grew, judged = np.concatenate([g[:, keep] for g, _, keep in parts], axis=1), parts[0][1]
        wet = np.zeros(cube.shape, "float16")  # the share of each cell under water, without rice planting

        def look(k: int) -> _Look:
            level = levels[k]
            water, new, core = self._mapped(fine[k], level, normal)
            dark = W.as_dark_as_open_water(fine[k], water, r.permanent)
            fields = W.planted(grew[k], r.share(new) >= 0.25, size) if both and judged[k] else None
            wet[k] = r.share(water if fields is None else water & ~r.on_map(fields))
            start = parse_gcov_name(s.scenes[k].name).get("start") or datetime.combine(dates[k], datetime.min.time())
            return _Look(
                scene=s.scenes[k], start=start, track=len(r.tracks), level=float(level),
                check=W.score(cube[k], level, known_water, self.dry_land, r.test, own[k]), db=cube[k].astype("float16"),
                water=Masks.pack(water), new=Masks.pack(new), core=Masks.pack(core),
                steps=zlib.compress(W.in_steps(fine[k], level).tobytes(), 1),
                open=None if dark is None else Masks.pack(dark), grew=Masks.pack(grew[k]) if both else None,
                fields=None if fields is None else Masks.pack(fields), judged=bool(judged[k]), plants=None,
                ordinary=bool(ordinary[k]))

        looks = self._on_cores(look, range(len(cube)))
        trees = wc is not None and s.hh_db is not None and np.isfinite(s.hh_db).any() and len(cube) > 1
        if both or trees:
            plants, reach = np.zeros(cube.shape, bool), max(1, round(1000 / self.cell_m))
            for i, keep in W.strips(cube.shape[1], reach + 5):
                found, never = np.zeros((len(cube), len(wet[0, i]), cube.shape[2]), bool), ~permanent[i]
                if both:  # low plants in water: both channels fell; not where rice was being planted, once that is known
                    found = W.water_under_plants(s.hh_db[:, i], s.hv_db[:, i], levels, wet[:, i], ordinary, self.cell_m)
                    found &= never & judged[:, None, None]
                    found &= ~np.stack([W.planted(g, a, size) for g, a in zip(grew[:, i], found)])
                if trees:  # HH rises. Cropland is left out: rice paddies are flooded on purpose
                    tall = sum(np.nan_to_num(wc[k][i]) for k in ("tree", "mangrove", "wetland") if k in wc) >= 0.5
                    near = wet[:, i] >= 0.5
                    found |= W.flooded_vegetation(s.hh_db[:, i], ordinary, tall & never, near, cfg.rise_db,
                                                  cube_hv_db=None if s.hv_db is None else s.hv_db[:, i],
                                                  near_water=near | ~never, near_cells=reach)
                plants[:, i.start + keep.start:i.start + keep.stop] = found[:, keep]
            for a, p in zip(looks, plants):
                a.plants = Masks.pack(p)
        first = s.scenes[0]
        r.tracks.append(Track(first.track, first.direction, str(first.frame), len(looks), dates[ref], normal, base))
        self.looks += looks
        self.emit("water", f"Mapped the water on {len(looks)} images of {name}")

    def _mapped(self, img_db: np.ndarray, level: float, normal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Water on one image at this level, the part of it that is not normally there, and the clearly dark cells."""
        cell = self.result.map_grid.res
        water, core = W.map_water(img_db, level, cell), img_db < level - W.CORE_DB
        return water, W.new_water(water, normal, core, cell), core

    def _on_cores(self, work: Callable, items) -> list:
        """The same work on several images at once, on up to four processor cores (two for large maps, to need less memory)."""
        cells = self.result.map_grid.shape[0] * self.result.map_grid.shape[1]
        with ThreadPoolExecutor(min(4 if cells < 4e6 else 2, os.cpu_count() or 1)) as pool:
            return list(pool.map(work, items))

    @property
    def _around(self) -> int:
        """Cells of the analysis within about 100 m: the majority there decides whether a field was being planted."""
        return max(3, 2 * round(100 / self.cell_m) + 1)

    @staticmethod
    def _co(s: Stack) -> np.ndarray:
        """HH (or VV) when the images have it, else HV: water is darkest in the co-polarised channel."""
        return s.hh_db if s.hh_db is not None and np.isfinite(s.hh_db).any() else s.hv_db

    def _without(self, s: Stack, out: np.ndarray, why: str) -> Stack:
        """The images that are not marked, and a note on the others."""
        if not out.any():
            return s
        if out.all():
            raise ValueError(why)
        days = ", ".join(f"{d.day} {d:%B}" for d, o in zip(s.dates, out) if o)
        self.emit("water", f"Left out {out.sum()} image(s)", [Note("water", WARN, f"Not used, image of {days}: {why}.")])
        return s.keep(~out)

    def join(self) -> None:
        """Put the images of all tracks in order of time, share what the tracks know about rice, and find the floods."""
        r, shape = self.result, self.result.map_grid.shape
        self.looks.sort(key=lambda a: a.start)
        looks, self.looks = self.looks, []
        coarse, fine = Masks(r.grid.shape)._whole, Masks(shape)._whole
        r.scenes, r.track_of = [a.scene for a in looks], [a.track for a in looks]
        r.levels, r.checks = np.array([a.level for a in looks]), [a.check for a in looks]
        r.rice_judged, r.co_pol = np.array([a.judged for a in looks]), np.stack([a.db for a in looks])
        r.ref_index = next(k for k, a in enumerate(looks) if a.track == 0 and a.scene.date == r.tracks[0].driest)
        r.water = Masks(shape, [a.water for a in looks])
        r.flood, r.rice, r.flooded_veg = Masks(shape), Masks(shape), Masks(shape)
        both = any(a.grew is not None for a in looks)

        def seen_planted(a: _Look) -> np.ndarray:
            """Fields that the other tracks saw being planted within a few weeks of this image."""
            out = np.zeros(r.grid.shape, bool)
            for b in looks:
                if b.track != a.track and b.fields is not None and abs((b.scene.date - a.scene.date).days) <= W.RICE_SHARED:
                    out |= coarse(b.fields)
            return out

        def split(a: _Look, new, core, others) -> tuple[np.ndarray, np.ndarray]:
            """New water told apart: flood, and rice fields being planted."""
            if not both:
                return new, np.zeros(shape, bool)
            under = r.share(new) >= 0.25
            fields = others & under
            if a.fields is not None:
                fields |= W.planted(coarse(a.grew), under, self._around)
            rice = r.on_map(fields) & new
            return W.patches(new & ~rice, core, r.map_grid.res), rice

        errors, sizes, planted_by_others = [0.0] * len(r.tracks), [], []
        for a in looks:
            others = seen_planted(a)
            planted_by_others.append(others)
            flood, rice = split(a, fine(a.new), fine(a.core), others)
            water = fine(a.water)
            sizes.append(int(flood.sum()))
            r.flood.bits.append(Masks.pack(flood))
            r.rice.bits.append(Masks.pack(rice))
            if a.plants is not None:
                veg = r.on_map(coarse(a.plants) & ~others) & ~water & ~r.tracks[a.track].normal
                r.flooded_veg.bits.append(Masks.pack(veg))
            if a.ordinary:
                error = W.ordinary_error(r.share(water & ~rice)[None], np.ones(1, bool), self.dry_land)
                errors[a.track] = max(errors[a.track], error)
        if not both:
            r.rice = None
        if len(r.flooded_veg) != len(looks):
            r.flooded_veg = None
        km2 = r.map_grid.cell_ha / 100
        for t, e in zip(r.tracks, errors):
            t.error_km2 = float(e * (~t.normal).sum() * km2)
        r.open_water = None if any(a.open is None for a in looks) else Masks(
            shape, [np.bitwise_and(a.open, f) for a, f in zip(looks, r.flood.bits)])
        most = int(np.argmax(sizes))
        r.stats["error_km2"] = r.tracks[looks[most].track].error_km2
        if sizes[most]:  # shallow water has no sharp edge: how much the size hangs on the level
            a = looks[most]
            img = W.from_steps(np.frombuffer(zlib.decompress(a.steps), "uint8").reshape(shape), a.level)
            r.stats["peak_range_km2"] = [float(split(a, *self._mapped(img, a.level + d, r.tracks[a.track].normal)[1:],
                                                     planted_by_others[most])[0].sum() * km2)
                                         for d in (-W.LEVEL_SURE_DB, W.LEVEL_SURE_DB)]
            r.stats["second_look"] = self._second_look(looks, most)
        self.emit("water", "Put the images in order of time", self._water_notes(looks))

    def _second_look(self, looks: list[_Look], k: int) -> dict | None:
        """How much of the largest flood another track saw within a few days: after it if possible, else before it."""
        r, a = self.result, looks[k]
        near = [(b.scene.date - a.scene.date).days for b in looks]
        close = [i for i, b in enumerate(looks) if b.track != a.track and abs(near[i]) <= SECOND_LOOK]
        if not close:
            return None
        i = min(close, key=lambda i: (near[i] < 0, abs(near[i])))
        b = looks[i]
        flood = r.flood[k] & ~r.tracks[b.track].normal
        if not flood.any():
            return None
        return dict(date=str(b.scene.date), track=b.scene.track, days=near[i],
                    share=float((r.water[i] & flood).sum() / flood.sum()), other_side=a.scene.direction != b.scene.direction)

    def _water_notes(self, looks: list[_Look]) -> list[Note]:
        """How well water is told from land, and which images the floods are compared with."""
        r, notes = self.result, []
        # scored on the drier images: on a flood day, never-wet land may truly be under water
        ok = [a.check for a in looks if a.check is not None and a.ordinary] or [a.check for a in looks if a.check is not None]
        if ok:
            det = float(np.median([c.detection for c in ok]))
            fa = float(np.median([c.false_alarm for c in ok]))
            ba = float(np.median([c.balanced_accuracy for c in ok]))
            gap = float(np.median([c.land_db - c.water_db for c in ok]))
            r.stats.update(water_detection=det, water_false_alarm=fa, water_balanced_accuracy=ba,
                           water_level_db=r.tracks[0].level_db, water_land_gap_db=gap, known_water_level=self.level_used)
            lvl = GOOD if ba >= 0.9 else (INFO if ba >= 0.75 else WARN)
            known = "permanent" if self.level_used >= 90 else f"usually (at least {self.level_used}% of the time)"
            notes.append(Note("water", lvl,
                              f"Water is {gap:.0f} dB darker than dry land in NISAR's co-polarised channel here. On "
                              f"held-out blocks the app finds {det:.0%} of the water the JRC record shows as {known} "
                              f"water, and calls {fa:.0%} of never-wet land water (median over the drier images, "
                              f"where never-wet land should be dry; balanced accuracy {ba:.0%})."))
        if len(looks) > 1:
            driest = [f"{t.driest.day} {t.driest:%B %Y}" + (f" (track {t.number})" if len(r.tracks) > 1 else "") for t in r.tracks]
            notes.append(Note("water", INFO, f"Driest image: {' and '.join(driest)}. Floods are water that is not there on "
                                             "that image" + (" of the same track" if len(r.tracks) > 1 else "")
                                             + " and is not permanent water."))
            wet = [t.driest for t in r.tracks if 6 <= t.driest.month <= 9]
            if wet and self.aoi.bounds[1] > 5:
                notes.append(Note("water", WARN, f"The driest image ({wet[0]:%d %b}) is itself in the monsoon, so water "
                                                 "already there that day is treated as normal and not counted as flood. "
                                                 "NISAR images over India start in June 2026, so a dry-season image "
                                                 "comes from about November onwards."))
        return notes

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
            row = {"date": str(d), "track": r.scenes[k].track, "direction": r.scenes[k].direction,
                   "water_km2": float(r.water[k].sum() * km2), "flood_km2": float(f.sum() * km2),
                   "open_km2": float(r.open_water[k].sum() * km2) if r.open_water is not None else None,
                   "rice_km2": float(r.rice[k].sum() * km2) if r.rice is not None and r.rice_judged[k] else None,
                   "people": people(f), "cropland_ha": land(crop, f), "built_ha": land(built, f),
                   "flooded_veg_km2": float(r.flooded_veg[k].sum() * km2) if r.flooded_veg is not None else None}
            r.by_date.append(row)
        ever = r.flood.any(axis=0)
        r.days = W.duration_days(r.flood, dates)
        st = r.stats
        st.update(flood_max_km2=float(ever.sum() * km2), flood_twice_km2=float(r.flood.twice().sum() * km2), people_max=people(ever),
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
                              f"{cfg.min_zone_ha:g} ha or more; on two images or more: {st['flood_twice_km2']:,.1f} km²"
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
        out[r.normal] = FLOOD_CODES["normal_water"]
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
        layers.append(("nisar_copol_db_driest", r.co_pol[r.ref_index].astype("float32"), r.grid))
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
        self.map_floods()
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
    look = st.get("second_look")
    if look:
        n, side = abs(look["days"]), "from the other side" if look["other_side"] else "at another angle"
        when = "On the same day" if n == 0 else f"{n} day{'s' if n > 1 else ''} {'later' if look['days'] > 0 else 'earlier'}"
        out.append(f"{when} NISAR's track {look['track']}, which looks {side}, saw water on {look['share']:.0%} of it"
                   + (" already." if look["days"] < 0 else "."))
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
        "tracks": [t.to_dict() for t in r.tracks],
        "water_levels_db": [round(float(v), 2) for v in (r.levels if r.levels is not None else [])],
        "water_checks": [c.to_dict() if c is not None else None for c in r.checks],
        "by_date": r.by_date,
        "stats": r.stats,
        "zones": [z.to_row() for z in r.zones],
        "notes": [n.to_dict() for n in r.notes],
        "citations": {**R.CITATIONS},
    }
