# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Landslides from NISAR backscatter: fresh scars on slopes after heavy rain or an earthquake.

A landslide strips the trees, shrubs or crops off a slope and leaves bare soil and rock. NISAR's cross-polarised
L-band signal (HV) comes mostly from the vegetation itself (the wave bouncing around inside the canopy), so it falls
by several dB where a slope has failed, and stays low for months. The method:

1. Take the NISAR images just before the trigger date (a cloudburst, a week of heavy rain, an earthquake) and just
   after it, and the median HV of each 40 m cell on each side (medians of several images remove radar speckle).
2. A possible scar is a cell on a slope of at least ``min_slope_deg``, forested before (ESA WorldCover tree cover
   and an HV level forest has), whose HV fell by at least ``drop_db``, by more than its normal ups and downs between
   images (a two-sample t score of at least ``z_min`` when each side has two or more images). Patches of at least
   ``min_area_ha`` are kept.
3. Two checks with no event in them tell how much of that is noise:
   * the "no-event" test: the same rule between two groups of images on the same side of the trigger date
     (earlier vs later "before" images, earlier vs later "after" images). Scars found there are false alarms, so
     they give the false-alarm rate to expect on the real comparison;
   * flat ground: drops of the same size in flat forest, where landslides cannot happen (clearing, flooding): the
     background of other changes.

Only forested slopes are checked. On grass, shrub and crop slopes the HV signal is weak and changes with the
seasons (growth, drying, freezing) as much as a landslide would change it. The first runs over Kullu (Himachal
Pradesh, 2026 monsoon) counted them and reported 17 scars; Sentinel-2 images showed every one that could be checked
to be an open grass slope that had simply greened and dried. The no-event test cannot catch this when the 'before'
and 'after' images come from different seasons, because each side is compared with itself.

Limits: slopes facing the radar can be squeezed together (layover) and slopes facing away can be hidden (shadow); a
cell there may be missing or unreliable. Landslides narrower than about two cells (80 m) are not mapped reliably.
Clearing, fire or harvest on a slope look like a scar; the checks above say how common that is in the area.
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Callable

import numpy as np

from ..aoi import AOI
from ..biomass.analysis import label_zones
from ..biomass.gcov import Backscatter, GCOVStages, NoGCOVError, StageEvent
from ..notes import GOOD, INFO, WARN, Note
from ..products import Product
from . import reference as R
from . import terrain as T

__all__ = ["LandslideConfig", "LandslidePipeline", "LandslideResult", "NoGCOVError", "Scar", "scar_cells",
           "split_dates", "summary"]

FOREST_HV_DB = -16.0  # forest returns more L-band HV than this; grass, crops and bare ground mostly return less
SNOW_ELEVATION_M = 3000  # above this, snow and frozen trees in autumn and spring can mimic a scar...
WINTER_ELEVATION_M = 2000  # ... and above this from December to February
SEASON_END = (11, 15)  # a whole monsoon is judged on images up to 15 November, before the trees freeze


@dataclass
class LandslideConfig:
    aoi: list | str | None = None
    name: str = "landslide_area"
    event_date: date | str | None = None  # the rain or earthquake that may have set slopes off
    trigger: str = "rain"  # rain or earthquake (wording only)
    before_days: int = 75  # look for images this many days before the event...
    after_days: int = 90  # ...and after it
    max_before: int = 4
    max_after: int = 4
    after_pick: str = "nearest"  # nearest: just after the event; latest: end of the period (a whole season's slides)
    resolution_m: float = 40.0
    frequency: str = "A"
    flight_direction: str | None = None
    gcov_source: str = "ASF"
    gcov_dir: str | None = None
    min_slope_deg: float = 15.0
    drop_db: float = 3.0
    z_min: float = 2.0
    min_area_ha: float = 1.0
    reference_files: dict = field(default_factory=dict)
    output_dir: str = "outputs"
    seed: int = 7
    extra: dict = field(default_factory=dict)
    earthdata_token: str | None = field(default=None, repr=False)  # per run; never written out

    def __post_init__(self):
        if isinstance(self.event_date, str):
            self.event_date = date.fromisoformat(self.event_date)
        if self.event_date is None:
            raise ValueError("event_date (the day of the heavy rain or earthquake) is required")
        if self.gcov_source not in ("ASF", "LOCAL"):
            raise ValueError("gcov_source must be ASF or LOCAL")
        if self.gcov_source == "LOCAL" and not self.gcov_dir:
            raise ValueError("gcov_dir is required when gcov_source is LOCAL")
        if self.resolution_m < 20:
            raise ValueError("resolution_m must be at least 20 m (the GCOV posting is 10-20 m)")
        if self.trigger not in ("rain", "earthquake"):
            raise ValueError("trigger must be rain or earthquake")
        if self.after_pick not in ("nearest", "latest"):
            raise ValueError("after_pick must be nearest or latest")

    # the shared GCOV search stage reads these
    @property
    def start(self) -> date:
        return self.event_date - timedelta(days=self.before_days)

    @property
    def end(self) -> date:
        last = self.event_date + timedelta(days=self.after_days)
        winter = date(self.event_date.year, *SEASON_END)
        # A season's slides are compared with the last images of the period. In December the frozen trees of Kullu echoed
        # up to 4.5 dB weaker than in June and passed for four small scars; photographs showed the forest still standing.
        return min(last, winter) if self.after_pick == "latest" and winter > self.event_date else last

    @property
    def max_dates(self) -> int:
        return 500  # keep them all; the images nearest the event on each side are picked afterwards

    def get_aoi(self) -> AOI:
        if self.aoi is None:
            raise ValueError("No area configured")
        return AOI.parse(self.aoi, name=self.name)

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.name

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("earthdata_token", None)
        d["event_date"] = str(self.event_date)
        return d


@dataclass
class Scar:
    id: int
    area_ha: float
    lat: float
    lon: float
    slope_deg: float
    slope_max_deg: float
    elevation_m: float
    drop_db: float
    people_near: float  # people living within 250 m (HRSL)
    built_near_ha: float
    label: str  # clear (drop at least 2 dB beyond the rule) or possible

    def to_row(self) -> dict:
        return {"scar": self.id, "label": self.label, "area_ha": round(self.area_ha, 2), "lat": round(self.lat, 5),
                "lon": round(self.lon, 5), "slope_deg": round(self.slope_deg, 1),
                "slope_max_deg": round(self.slope_max_deg, 1), "elevation_m": round(self.elevation_m),
                "hv_drop_db": round(self.drop_db, 1), "people_within_250m": round(self.people_near),
                "built_within_250m_ha": round(self.built_near_ha, 2)}


@dataclass
class LandslideResult:
    config: LandslideConfig
    products: list[Product] = field(default_factory=list)
    scenes: list[Backscatter] = field(default_factory=list)
    grid: R.Grid | None = None
    hv_db: np.ndarray | None = None
    hh_db: np.ndarray | None = None
    before: list[int] = field(default_factory=list)  # image indices before the event
    after: list[int] = field(default_factory=list)
    ref: dict = field(default_factory=dict)
    slope: np.ndarray | None = None
    eligible: np.ndarray | None = None  # steep, forested before, seen on both sides
    drop: np.ndarray | None = None  # HV before minus after (dB)
    scars: np.ndarray | None = None  # final scar cells (patches of min size)
    scar_labels: np.ndarray | None = None
    zones: list[Scar] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    notes: list[Note] = field(default_factory=list)
    figures: dict = field(default_factory=dict)
    outputs: dict = field(default_factory=dict)

    @property
    def dates(self) -> list[date]:
        return [s.date for s in self.scenes]

    @property
    def synthetic(self) -> bool:
        return bool(self.config.extra.get("synthetic"))


# ---------------------------------------------------------------------- analysis
def split_dates(dates: list[date], event: date, max_before: int, max_after: int,
                after_pick: str = "nearest") -> tuple[list[int], list[int]]:
    """Indices of the images just before the event and just after it (``after_pick='latest'``: the last ones of the
    period instead). Images on the event day itself are left out: the satellite may have passed before or after the
    slope failed."""
    before = [k for k, d in enumerate(dates) if d < event][-max_before:] if max_before else []
    later = [k for k, d in enumerate(dates) if d > event]
    after = (later[-max_after:] if after_pick == "latest" else later[:max_after]) if max_after else []
    return before, after


def _side(cube: np.ndarray, idx: list[int]):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sub = cube[idx]
        return np.nanmedian(sub, axis=0), np.nanvar(sub, axis=0, ddof=1) if len(idx) > 1 else None, \
            np.isfinite(sub).sum(axis=0)


def background(change: np.ndarray, mask: np.ndarray, block: int) -> np.ndarray:
    """The typical change around each cell: the median over ``mask`` cells in blocks of ``block`` cells, smoothed
    over the neighbouring blocks and brought back to the grid. Change shared by a whole area (snow, frozen or wet
    ground, crops greening or drying) is in it; a landslide, a few hectares in a block, is not."""
    from scipy import ndimage

    ny, nx = change.shape
    b = max(2, int(block))
    by, bx = -(-ny // b), -(-nx // b)
    v = np.full((by * b, bx * b), np.nan, dtype="float64")
    v[:ny, :nx] = np.where(mask, change, np.nan)
    v = v.reshape(by, b, bx, b).transpose(0, 2, 1, 3).reshape(by, bx, b * b)
    enough = np.isfinite(v).sum(axis=2) >= 0.15 * b * b
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.where(enough, np.nanmedian(v, axis=2), np.nan)
        fill = float(np.nanmedian(med)) if np.isfinite(med).any() else 0.0
    med = ndimage.uniform_filter(np.where(np.isfinite(med), med, fill), size=3, mode="nearest")
    up = ndimage.zoom(med, b, order=1, mode="nearest")[:ny, :nx]
    return np.pad(up, ((0, ny - up.shape[0]), (0, nx - up.shape[1])), mode="edge")


def scar_cells(hv_db: np.ndarray, first: list[int], second: list[int], eligible: np.ndarray, drop_db: float = 3.0,
               z_min: float = 2.0, around: tuple[np.ndarray, int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(cells whose HV fell enough from the ``first`` images to the ``second``, the fall in dB). With ``around``
    (mask, block size in cells), the fall is measured against the typical change of the surrounding mask cells
    (see ``background``)."""
    m1, v1, n1 = _side(hv_db, first)
    m2, v2, n2 = _side(hv_db, second)
    drop = m1 - m2
    if around is not None:
        drop = drop - background(drop, around[0], around[1])
    flag = eligible & np.isfinite(drop) & (drop >= drop_db) & (n1 > 0) & (n2 > 0)
    if v1 is not None and v2 is not None:
        with np.errstate(invalid="ignore", divide="ignore"):
            dof = np.maximum(n1 + n2 - 2, 1)
            pooled = ((n1 - 1) * np.nan_to_num(v1) + (n2 - 1) * np.nan_to_num(v2)) / dof
            se = np.sqrt(pooled * (1 / np.maximum(n1, 1) + 1 / np.maximum(n2, 1)))
            z = np.where(se > 0, drop / se, np.inf)
        flag &= (n1 < 2) | (n2 < 2) | (z >= z_min)
    return flag, drop.astype("float32")


def keep_patches(flag: np.ndarray, min_cells: int) -> np.ndarray:
    lab, _ = label_zones(flag, min_cells)
    return lab > 0


def no_event_share(hv_db: np.ndarray, before: list[int], after: list[int], eligible: np.ndarray, drop_db: float,
                   z_min: float, min_cells: int, around: tuple[np.ndarray, int] | None = None
                   ) -> tuple[float | None, int]:
    """Share of the eligible cells flagged when the same rule compares two groups of images on the SAME side of the
    event (no landslide can appear between them): the false-alarm rate. Returns (share, number of tests)."""
    shares = []
    for side in (before, after):
        if len(side) >= 2:
            h = len(side) // 2
            g1, g2 = side[:h], side[h:]
            for a, b in ((g1, g2), (g2, g1)):  # a drop either way is a false alarm
                f, _ = scar_cells(hv_db, a, b, eligible, drop_db, z_min, around)
                shares.append(keep_patches(f, min_cells).sum() / max(int(eligible.sum()), 1))
    return (float(np.mean(shares)) if shares else None), len(shares)


# ---------------------------------------------------------------------- pipeline
class LandslidePipeline(GCOVStages):
    min_dates_note = "a landslide needs images both before and after the event"

    def __init__(self, cfg: LandslideConfig, on_event: Callable[[StageEvent], None] | None = None):
        self.cfg = cfg
        self.aoi = cfg.get_aoi()
        self.result = LandslideResult(config=cfg)
        self.on_event = on_event or (lambda e: None)
        self._asf_session = None

    def emit(self, stage: str, message: str, notes: list[Note] | None = None, progress=None):
        notes = notes or []
        self.result.notes.extend(notes)
        self.on_event(StageEvent(stage, message, notes, progress))

    def pick(self) -> None:
        """Keep the images nearest the event on each side."""
        r, cfg = self.result, self.cfg
        dates = sorted({p.date1 for p in r.products})
        b, a = split_dates(dates, cfg.event_date, cfg.max_before, cfg.max_after, cfg.after_pick)
        keep = {dates[k] for k in b + a}
        if not b or not a:
            side = "before" if not b else "after"
            raise NoGCOVError(f"No NISAR image was found {side} {cfg.event_date} within {cfg.before_days if not b else cfg.after_days} "
                              "days on this track, so slopes cannot be compared. NISAR images over India start in "
                              "June 2026; choose an event after that, or wait for the next pass.")
        r.products = [p for p in r.products if p.date1 in keep]
        self.emit("search", f"Using {len(b)} image(s) before and {len(a)} after {cfg.event_date}",
                  [Note("search", INFO if min(len(b), len(a)) >= 2 else WARN,
                        f"Before: {', '.join(str(dates[k]) for k in b)}. After: {', '.join(str(dates[k]) for k in a)}."
                        + ("" if min(len(b), len(a)) >= 2 else " With one image on a side, radar speckle is not "
                                                                 "averaged out there, so expect more false alarms."))])

    def reference(self) -> None:
        r, cfg, grid = self.result, self.cfg, self.result.grid
        files = cfg.reference_files or {}
        offline = bool(files)
        notes = []
        try:
            r.ref["dem"] = T.elevation(grid, [files["dem"]] if files.get("dem") else None)
        except OSError as e:
            raise RuntimeError(f"The Copernicus elevation model could not be read ({str(e)[:160]}), so slopes are "
                               "unknown. Try again later.") from e
        r.slope = T.slope_deg(r.ref["dem"], grid.res)
        for key, label, reader in (("worldcover", "ESA WorldCover", R.worldcover),
                                   ("population", "the HRSL population map", R.population)):
            if offline and not files.get(key):
                continue
            try:
                r.ref[key] = reader(grid, [files[key]] if files.get(key) else None)
            except OSError as e:
                notes.append(Note("reference", WARN, f"{label} could not be read ({str(e)[:160]})."))
        steep = np.nanmean(r.slope >= cfg.min_slope_deg)
        notes.append(Note("reference", INFO, f"Copernicus DEM: heights {np.nanmin(r.ref['dem']):,.0f}-"
                                             f"{np.nanmax(r.ref['dem']):,.0f} m; {steep:.0%} of the area is steeper "
                                             f"than {cfg.min_slope_deg:g}°."))
        self.emit("reference", "Added elevation, slope, land cover and population", notes)

    def detect(self) -> None:
        r, cfg = self.result, self.cfg
        r.before, r.after = split_dates(r.dates, cfg.event_date, cfg.max_before, cfg.max_after, cfg.after_pick)
        hv = r.hv_db
        before_med = _side(hv, r.before)[0]
        wc = r.ref.get("worldcover")
        forest = before_med >= FOREST_HV_DB
        if wc is not None:
            forest &= (np.nan_to_num(wc["tree"]) + np.nan_to_num(wc["mangrove"])) >= 0.5
        seen = np.isfinite(hv[r.before]).any(axis=0) & np.isfinite(hv[r.after]).any(axis=0)
        steep = np.nan_to_num(r.slope) >= cfg.min_slope_deg
        flat = np.isfinite(r.slope) & (r.slope < 5)
        r.eligible = steep & forest & seen
        skipped_km2 = float((steep & seen & ~forest).sum() * r.grid.cell_ha / 100)
        min_cells = max(1, math.ceil(cfg.min_area_ha / r.grid.cell_ha))
        around = (forest & seen, max(2, round(1500 / r.grid.res)))  # the typical change within ~1.5 km
        raw = _side(hv, r.before)[0] - _side(hv, r.after)[0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            regional = float(np.nanmedian(raw[forest & seen])) if (forest & seen).any() else 0.0
        flag, r.drop = scar_cells(hv, r.before, r.after, r.eligible, cfg.drop_db, cfg.z_min, around)
        r.scars = keep_patches(flag, min_cells)
        elig = int(r.eligible.sum())
        share = float(r.scars.sum() / max(elig, 1))
        fa, n_tests = no_event_share(hv, r.before, r.after, r.eligible, cfg.drop_db, cfg.z_min, min_cells, around)
        flat_forest = flat & forest & seen
        fflag, _ = scar_cells(hv, r.before, r.after, flat_forest, cfg.drop_db, cfg.z_min, around)
        flat_share = (float(keep_patches(fflag, min_cells).sum() / int(flat_forest.sum())) if flat_forest.any()
                      else None)
        ha = r.grid.cell_ha
        st = r.stats
        st.update(regional_change_db=regional, eligible_km2=elig * ha / 100, not_checked_km2=skipped_km2,
                  scar_ha=float(r.scars.sum() * ha),
                  scar_share=share,
                  no_event_share=fa, no_event_tests=n_tests, flat_share=flat_share,
                  expected_false_ha=(fa * elig * ha) if fa is not None else None,
                  n_before=len(r.before), n_after=len(r.after))
        if fa is not None:
            st["signal_ratio"] = share / fa if fa > 0 else (math.inf if share > 0 else None)
        notes = [Note("detect", INFO, f"Checked {elig * ha / 100:,.1f} km² of forested slopes steeper than "
                                      f"{cfg.min_slope_deg:g}° seen before and after {cfg.event_date}.")]
        if skipped_km2 >= 0.1:
            notes.append(Note("detect", INFO, f"Not checked: {skipped_km2:,.1f} km² of steep grass, shrub, crop or bare "
                                              "slopes. Their radar signal changes with the seasons as much as a "
                                              "landslide would change it, so a landslide there would be missed."))
        if fa is not None and fa == 0 and share == 0:
            notes.append(Note("detect", GOOD, "No scars across the event, and none in the no-event check (images on "
                                              "the same side of the event): the slopes look unchanged."))
        elif fa is not None:
            exp = fa * elig * ha
            ratio = st.get("signal_ratio")
            lvl = GOOD if (ratio is not None and ratio >= 3) else (INFO if ratio is not None and ratio >= 1.5 else WARN)
            verdict = ("well above" if lvl == GOOD else "above" if lvl == INFO else "close to")
            notes.append(Note("detect", lvl,
                              f"No-event check: comparing images on the same side of the event (where no new landslide "
                              f"can appear) flags {fa:.2%} of these slopes, about {exp:,.1f} ha of false alarms to "
                              f"expect. Across the event: {share:.2%} ({st['scar_ha']:,.1f} ha), {verdict} that "
                              "noise level."))
        else:
            notes.append(Note("detect", WARN, "Only one image on each side of the event: the no-event check needs two "
                                              "on at least one side, so the false-alarm rate is unknown."))
        if abs(regional) >= 1.0:
            notes.append(Note("detect", INFO, f"The whole area's forest signal {'fell' if regional > 0 else 'rose'} by "
                                              f"{abs(regional):.1f} dB between the two sets of images (season: snow, "
                                              "frozen or wet ground, crops). Each slope is measured against the change "
                                              "around it (within about 1.5 km), so this shared change is not counted."))
        if flat_share is not None:
            notes.append(Note("detect", INFO, f"In flat forest, where landslides cannot happen, {flat_share:.2%} shows "
                                              "a drop as large (clearing, flooding): other changes that can look "
                                              "like a scar."))
        unreliable = (fa is not None and fa > 0.01) or (flat_share is not None and flat_share > 0.02)
        st["reliable"] = not unreliable
        if unreliable:
            notes.append(Note("detect", WARN, "Much of the land changed between these images for other reasons, so "
                                              "these scars are uncertain: treat them as places to check, and prefer "
                                              "images closer to the event or from the same season."))
        self.emit("detect", "Compared the slopes before and after the event", notes)

    def impacts(self) -> None:
        from scipy import ndimage

        r, cfg = self.result, self.cfg
        grid = r.grid
        ha = grid.cell_ha
        lab, n = label_zones(r.scars, 1)
        lon, lat = grid.lonlat()
        pop = r.ref.get("population")
        wc = r.ref.get("worldcover")
        built = np.nan_to_num(wc["built"]) if wc is not None else None
        near = max(1, round(250 / grid.res))
        zones = []
        for z in range(1, n + 1):
            sel = lab == z
            ring = ndimage.binary_dilation(sel, iterations=near)
            d = float(np.nanmedian(r.drop[sel]))
            zones.append(Scar(id=z, area_ha=float(sel.sum() * ha), lat=float(lat[sel].mean()), lon=float(lon[sel].mean()),
                              slope_deg=float(np.nanmean(r.slope[sel])), slope_max_deg=float(np.nanmax(r.slope[sel])),
                              elevation_m=float(np.nanmean(r.ref["dem"][sel])), drop_db=d,
                              people_near=float(pop[ring].sum()) if pop is not None else 0.0,
                              built_near_ha=float(built[ring].sum() * ha) if built is not None else 0.0,
                              label="clear" if d >= cfg.drop_db + 2 else "possible"))
        months = {r.dates[k].month for k in r.after}
        frost_m = (WINTER_ELEVATION_M if months & {12, 1, 2} else SNOW_ELEVATION_M if months & {10, 11, 3, 4} else np.inf)
        high = [z for z in zones if z.elevation_m > frost_m]
        for z in high:
            z.label = "possible (snow or frost?)"
        zones.sort(key=lambda z: (-z.area_ha))
        remap = np.zeros(n + 1, dtype=int)
        for i, z in enumerate(zones, start=1):
            remap[z.id] = i
            z.id = i
        r.zones, r.scar_labels = zones, remap[lab]
        st = r.stats
        st.update(n_scars=len(zones), n_clear=sum(z.label == "clear" for z in zones),
                  people_near=float(sum(z.people_near for z in zones)) if pop is not None else None,
                  largest_ha=zones[0].area_ha if zones else 0.0)
        notes = []
        if high:
            notes.append(Note("impact", INFO, f"{len(high)} scar(s) lie above {frost_m:,.0f} m and the 'after' "
                                              "images are from the cold season: snow and frozen trees can lower the "
                                              "signal like a scar, so these are labelled 'possible (snow or frost?)'."))
        if zones:
            z = zones[0]
            notes.append(Note("impact", WARN, f"{len(zones)} possible landslide scar{'s' if len(zones) != 1 else ''} "
                                              f"({st['scar_ha']:,.1f} ha; {st['n_clear']} clear). Largest: "
                                              f"{z.area_ha:,.1f} ha at {z.lat:.4f} N, {z.lon:.4f} E, on a "
                                              f"{z.slope_deg:.0f}° slope at {z.elevation_m:,.0f} m."))
            if pop is not None and st["people_near"]:
                notes.append(Note("impact", INFO, f"About {st['people_near']:,.0f} people live within 250 m of these "
                                                  "scars (HRSL; where people lived, not who was there that day)."))
        else:
            notes.append(Note("impact", GOOD, "No fresh landslide scars above the minimum size were found."))
        self.emit("impact", f"Found {len(zones)} possible scars", notes)

    def figures(self) -> None:
        from . import figures as F

        r = self.result
        self.emit("figures", "Drawing maps")
        for name, fn in F.LANDSLIDE.items():
            try:
                r.figures[name] = {t: fn(r, t) for t in ("light", "dark")}
            except F.Skip:
                continue

    def write_outputs(self) -> Path:
        from .. import provenance
        from .report import landslide_report

        r, cfg = self.result, self.cfg
        out = cfg.run_dir
        out.mkdir(parents=True, exist_ok=True)
        tags = {k.upper(): v for k, v in provenance().items()}
        before = _side(r.hv_db, r.before)[0]
        after = _side(r.hv_db, r.after)[0]
        for key, arr in (("landslide_scars", r.scars.astype("float32")), ("hv_drop_db", r.drop),
                         ("slope_deg", r.slope), ("nisar_hv_db_before", before), ("nisar_hv_db_after", after)):
            path = out / f"{key}.tif"
            r.grid.da(arr, key).rio.to_raster(path, driver="GTiff", compress="deflate", tags=tags)
            r.outputs[key] = str(path)
        if r.zones:
            import csv

            rows = [z.to_row() for z in r.zones]
            path = out / "landslide_scars.csv"
            with path.open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            r.outputs["scars_csv"] = str(path)
            gj = out / "landslide_scars.geojson"
            gj.write_text(json.dumps(zones_geojson(r), default=str))
            r.outputs["scars_geojson"] = str(gj)
        fig_dir = out / "figures"
        fig_dir.mkdir(exist_ok=True)
        for name, themes in r.figures.items():
            (fig_dir / f"{name}.png").write_bytes(themes["light"])
        (out / "metrics.json").write_text(json.dumps(summary(r), indent=2, default=str))
        r.outputs["metrics"] = str(out / "metrics.json")
        report = out / "report.html"
        report.write_text(landslide_report(r), encoding="utf-8")
        r.outputs["report"] = str(report)
        self.emit("report", f"Wrote the report, maps and tables to {out}")
        return report

    def run(self) -> LandslideResult:
        self.search()
        self.pick()
        self.load()
        self.reference()
        self.detect()
        self.impacts()
        self.figures()
        self.write_outputs()
        return self.result


def zones_geojson(r) -> dict:
    """Polygons of labelled patches (``r.scar_labels`` / ``r.zones``), in longitude-latitude."""
    import rasterio.features
    from pyproj import Transformer
    from shapely.geometry import mapping, shape
    from shapely.ops import transform, unary_union

    tr = Transformer.from_crs(r.grid.crs, "EPSG:4326", always_xy=True).transform
    feats = []
    for z in r.zones:
        sel = r.scar_labels == z.id
        polys = [shape(g) for g, v in rasterio.features.shapes(sel.astype("uint8"), mask=sel,
                                                                transform=r.grid.transform) if v == 1]
        if polys:
            feats.append({"type": "Feature", "geometry": mapping(transform(tr, unary_union(polys))),
                          "properties": z.to_row()})
    return {"type": "FeatureCollection", "features": feats}


def summary(r: LandslideResult) -> dict:
    from .. import provenance

    return {
        "software": provenance(),
        "config": r.config.to_dict(),
        "images": [{"date": str(s.date), "name": s.name, "track": s.track, "direction": s.direction,
                    "frame": s.frame, "valid_fraction": round(s.valid_fraction, 3),
                    "side": "before" if k in r.before else "after" if k in r.after else None}
                   for k, s in enumerate(r.scenes)],
        "stats": r.stats,
        "scars": [z.to_row() for z in r.zones],
        "notes": [n.to_dict() for n in r.notes],
        "citations": {"dem": T.CITATION, "hrsl": R.CITATIONS["hrsl"]},
    }
