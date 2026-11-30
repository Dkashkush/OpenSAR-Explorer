# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Earthquakes: how the ground moved, where buildings may be damaged, and which slopes failed.

1. The event comes from the USGS earthquake catalogue (time, place, magnitude, depth), or is typed in.
2. Ground movement: a NISAR interferogram (L2 GUNW) whose first image is before the earthquake and second after it
   shows the shift of the ground between them along the radar's line of sight, to about a centimetre. The pair
   spanning the event with the shortest gap is used (the less time, the less else has changed). Movement is
   measured relative to the edges of the area, away from the epicentre.
3. Possible building damage (a damage proxy, not a damage survey):
   * backscatter: a standing building and the ground in front of it form a corner that returns the radar wave
     strongly in HH ("double bounce"); when it collapses, that corner is gone. Built-up cells (ESA WorldCover)
     whose HH changed by at least ``damage_db`` across the event, more than between images with no event between
     them, are flagged;
   * coherence (when interferograms exist): a town normally looks the same from pass to pass (high coherence);
     rubble does not. A coherence drop of at least 0.3 from the pair before the event to the pair across it, in
     built-up cells, is flagged as well.
4. Triggered landslides: the landslide tool, with the earthquake as the trigger.

Each part runs when its data exist; the notes say what was used.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import numpy as np

from ..biomass.gcov import NoGCOVError, StageEvent
from ..notes import GOOD, INFO, WARN, Note
from ..products import Product
from . import reference as R
from .landslide import LandslideConfig, LandslidePipeline, LandslideResult, _side

__all__ = ["INDIA_REGION", "QuakeConfig", "QuakeEvent", "QuakePipeline", "QuakeResult", "area_around",
           "choose_pairs", "parse_usgs", "rupture_km", "summary", "usgs_events"]

USGS_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"
INDIA_REGION = (66.0, 5.0, 100.0, 38.0)  # India and its neighbours (Himalaya, Hindu Kush, Myanmar arc, Andamans)
CITATION_USGS = "U.S. Geological Survey, Earthquake Hazards Program: ComCat earthquake catalogue (public domain)."


@dataclass
class QuakeEvent:
    id: str
    time: datetime
    lat: float
    lon: float
    depth_km: float
    magnitude: float
    place: str = ""
    url: str = ""

    @property
    def date(self) -> date:
        return self.time.date()

    def label(self) -> str:
        return f"M{self.magnitude:.1f} · {self.place or f'{self.lat:.2f} N, {self.lon:.2f} E'} · {self.time:%d %b %Y}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["time"] = self.time.isoformat()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "QuakeEvent":
        d = dict(d)
        t = d.get("time")
        if isinstance(t, str):
            t = datetime.fromisoformat(t)
        elif isinstance(t, date) and not isinstance(t, datetime):
            t = datetime(t.year, t.month, t.day, tzinfo=timezone.utc)
        d["time"] = t
        d.setdefault("id", f"manual_{t:%Y%m%d}_{d['lat']:.2f}_{d['lon']:.2f}")
        d.setdefault("depth_km", 10.0)
        return cls(**{k: d[k] for k in ("id", "time", "lat", "lon", "depth_km", "magnitude", "place", "url") if k in d})


def parse_usgs(gj: dict) -> list[QuakeEvent]:
    out = []
    for f in gj.get("features", []):
        p, g = f.get("properties") or {}, (f.get("geometry") or {}).get("coordinates") or [None, None, None]
        if p.get("mag") is None or g[0] is None:
            continue
        out.append(QuakeEvent(id=str(f.get("id")), time=datetime.fromtimestamp(p["time"] / 1000, tz=timezone.utc),
                              lat=float(g[1]), lon=float(g[0]), depth_km=float(g[2] or 0), magnitude=float(p["mag"]),
                              place=str(p.get("place") or ""), url=str(p.get("url") or "")))
    return out


def usgs_events(bounds=INDIA_REGION, start: date | None = None, end: date | None = None, min_magnitude: float = 4.5,
                limit: int = 60, timeout: float = 30) -> list[QuakeEvent]:
    """Earthquakes from the USGS catalogue in (west, south, east, north), largest first."""
    import requests

    w, s, e, n = bounds
    params = {"format": "geojson", "minlatitude": s, "maxlatitude": n, "minlongitude": w, "maxlongitude": e,
              "minmagnitude": min_magnitude, "orderby": "magnitude", "limit": limit}
    if start:
        params["starttime"] = str(start)
    if end:
        params["endtime"] = str(end + timedelta(days=1))
    resp = requests.get(USGS_URL, params=params, timeout=timeout)
    resp.raise_for_status()
    return parse_usgs(resp.json())


def rupture_km(magnitude: float) -> float:
    """Typical surface rupture length (Wells & Coppersmith 1994, all fault types): about 13 km for M6, 49 km for M7."""
    return 10 ** (-2.44 + 0.59 * magnitude)


def area_around(ev: QuakeEvent, half_km: float | None = None, max_half_km: float = 30.0) -> list[float]:
    """A box centred on the epicentre, about one rupture length each way (10-``max_half_km`` km)."""
    h = half_km if half_km else float(np.clip(rupture_km(ev.magnitude), 10.0, max_half_km))
    dlat = h / 111.32
    dlon = h / (111.32 * max(math.cos(math.radians(ev.lat)), 0.2))
    return [round(ev.lon - dlon, 4), round(ev.lat - dlat, 4), round(ev.lon + dlon, 4), round(ev.lat + dlat, 4)]


def _coverage(products: list[Product]) -> float | None:
    """Share of the area inside the products' footprints (None when the footprints are unknown)."""
    parts = [p.extra["cover"] for p in products if "cover" in (p.extra or {})]
    if not parts:
        return None
    from shapely.ops import unary_union

    return float(unary_union(parts).area / next(p.extra["aoi_area"] for p in products if "cover" in p.extra))


def pair_groups(products: list[Product], event_day: date) -> list[tuple[list[Product], list[Product], float | None]]:
    """Candidate interferograms across the event, best first: (frames of one pass and pair of dates, frames of the
    pair before the event on the same pass, share of the area their footprints cover). Ranked by that share, then
    by the shortest gap, then by ending soonest after the event."""
    across = [p for p in products if p.date1 and p.date2 and p.date1 < event_day < p.date2]
    groups: dict = {}
    for p in across:
        groups.setdefault((p.geometry_key, p.date1, p.date2), []).append(p)

    def rank(item):
        _, ps = item
        c = _coverage(ps)
        return (-(c if c is not None else 0.0), ps[0].span_days, ps[0].date2)

    out = []
    for (gk, _, _), ps in sorted(groups.items(), key=rank):
        before = [p for p in products if p.geometry_key == gk and p.date2 and p.date2 < event_day]
        pre: list[Product] = []
        if before:
            best = min(before, key=lambda p: (p.span_days, -p.date2.toordinal()))
            pre = [p for p in before if (p.date1, p.date2) == (best.date1, best.date2)]
        out.append((ps, pre, _coverage(ps)))
    return out


def choose_pairs(products: list[Product], event_day: date) -> tuple[Product | None, Product | None]:
    """(best pair across the event, the pair before it on the same pass), see ``pair_groups``."""
    groups = pair_groups(products, event_day)
    if not groups:
        return None, None
    co, pre, _ = groups[0]
    return co[0], (pre[0] if pre else None)


@dataclass
class QuakeConfig:
    event: QuakeEvent | dict | None = None
    aoi: list | str | None = None  # default: a box around the epicentre
    name: str = "earthquake"
    before_days: int = 75
    after_days: int = 60
    resolution_m: float = 40.0
    flight_direction: str | None = None
    gcov_source: str = "ASF"
    gcov_dir: str | None = None
    gunw_source: str = "ASF"  # ASF, LOCAL or NONE
    gunw_dir: str | None = None
    damage_db: float = 3.0
    coherence_drop: float = 0.3
    min_slope_deg: float = 15.0
    drop_db: float = 3.0
    min_area_ha: float = 1.0
    reference_files: dict = field(default_factory=dict)
    output_dir: str = "outputs"
    seed: int = 7
    extra: dict = field(default_factory=dict)
    earthdata_token: str | None = field(default=None, repr=False)  # per run; never written out

    def __post_init__(self):
        if isinstance(self.event, dict):
            self.event = QuakeEvent.from_dict(self.event)
        if self.event is None:
            raise ValueError("an earthquake (event) is required")
        if self.aoi is None:
            self.aoi = area_around(self.event)
        if self.gunw_source not in ("ASF", "LOCAL", "NONE"):
            raise ValueError("gunw_source must be ASF, LOCAL or NONE")
        if self.gunw_source == "LOCAL" and not self.gunw_dir:
            raise ValueError("gunw_dir is required when gunw_source is LOCAL")

    def landslide_config(self) -> LandslideConfig:
        return LandslideConfig(aoi=self.aoi, name=self.name, event_date=self.event.date, trigger="earthquake",
                               before_days=self.before_days, after_days=self.after_days,
                               resolution_m=self.resolution_m, flight_direction=self.flight_direction,
                               gcov_source=self.gcov_source, gcov_dir=self.gcov_dir, min_slope_deg=self.min_slope_deg,
                               drop_db=self.drop_db, min_area_ha=self.min_area_ha,
                               reference_files=self.reference_files, output_dir=self.output_dir, seed=self.seed,
                               extra=self.extra, earthdata_token=self.earthdata_token)

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.name

    def get_aoi(self):
        from ..aoi import AOI

        return AOI.parse(self.aoi, name=self.name)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("earthdata_token", None)
        d["event"] = self.event.to_dict()
        return d


@dataclass
class QuakeResult:
    config: QuakeConfig
    ls: LandslideResult | None = None
    grid: R.Grid | None = None
    los: np.ndarray | None = None  # line-of-sight shift across the event (m, + = toward the satellite)
    coh_co: np.ndarray | None = None
    coh_pre: np.ndarray | None = None
    co_pair: dict | None = None
    pre_pair: dict | None = None
    built: np.ndarray | None = None  # built-up share per cell
    hh_change: np.ndarray | None = None  # HH after minus before (dB)
    damage: np.ndarray | None = None  # possible damage cells (backscatter or coherence)
    stats: dict = field(default_factory=dict)
    notes: list[Note] = field(default_factory=list)
    figures: dict = field(default_factory=dict)
    outputs: dict = field(default_factory=dict)

    @property
    def event(self) -> QuakeEvent:
        return self.config.event

    @property
    def synthetic(self) -> bool:
        return bool(self.config.extra.get("synthetic"))

    def epicentre_xy(self) -> tuple[float, float]:
        from pyproj import Transformer

        return Transformer.from_crs("EPSG:4326", self.grid.crs, always_xy=True).transform(self.event.lon, self.event.lat)


def _on_grid(da, grid) -> np.ndarray:
    """Interferogram layers (80 m) resampled onto the analysis grid (bilinear)."""
    out = da.rio.reproject_match(grid.da(np.zeros(grid.shape, "float32"), "t"), resampling=1)
    v = np.asarray(out.values, dtype="float32")
    nod = out.rio.nodata
    return np.where(v == nod, np.nan, v) if nod is not None and np.isfinite(nod) else v


class QuakePipeline:
    def __init__(self, cfg: QuakeConfig, on_event: Callable[[StageEvent], None] | None = None):
        self.cfg = cfg
        self.result = QuakeResult(config=cfg)
        self.on_event = on_event or (lambda e: None)
        self.ls = LandslidePipeline(cfg.landslide_config(), on_event=self._forward)
        self.aoi = self.ls.aoi

    def _forward(self, ev: StageEvent) -> None:
        stage = {"detect": "slides", "impact": "slides"}.get(ev.stage, ev.stage)
        self.on_event(StageEvent(stage, ev.message, ev.notes, ev.progress))

    def emit(self, stage: str, message: str, notes: list[Note] | None = None, progress=None):
        notes = notes or []
        self.result.notes.extend(notes)
        self.on_event(StageEvent(stage, message, notes, progress))

    # ------------------------------------------------------------------ backscatter: landslides and damage
    def radar(self) -> None:
        r, ev = self.result, self.cfg.event
        self.emit("event", f"{ev.label()}", [Note("event", INFO,
              f"M{ev.magnitude:.1f} earthquake at {ev.time:%H:%M} UTC on {ev.time:%d %B %Y}, {ev.depth_km:.0f} km deep, "
              f"{ev.lat:.3f} N, {ev.lon:.3f} E{f' ({ev.place})' if ev.place else ''}. Typical rupture length for this "
              f"size: about {rupture_km(ev.magnitude):.0f} km.")]
                  + ([Note("event", INFO, f"At {ev.depth_km:.0f} km this is a deep earthquake: the ground surface usually "
                                          "moves too little to measure, and damage is spread thinly over a wide area.")]
                     if ev.depth_km > 70 else []))
        ls = self.ls
        try:
            ls.search()
            ls.pick()
            ls.load()
            ls.reference()
            ls.detect()
            ls.impacts()
        except NoGCOVError as e:
            self.emit("search", "No radar images on both sides of the earthquake",
                      [Note("search", WARN, f"Backscatter images: {e} Damage from backscatter and triggered "
                                            "landslides are skipped.")])
            return
        r.ls, r.grid = ls.result, ls.result.grid

    # ------------------------------------------------------------------ interferograms: ground movement, coherence
    def _gunw_products(self) -> list[Product]:
        cfg, ev = self.cfg, self.cfg.event
        if cfg.gunw_source == "LOCAL":
            from ..search import scan_local

            return [p for p in scan_local(cfg.gunw_dir, "NISAR") if p.product_type == "GUNW"]
        from ..search import search_nisar

        return search_nisar(self.aoi, ev.date - timedelta(days=cfg.before_days), ev.date + timedelta(days=cfg.after_days),
                            cfg.flight_direction)

    def _read_gunw(self, p: Product):
        from ..readers.nisar import read_nisar_gunw

        if p.local_path is not None:
            return read_nisar_gunw(p.local_path, self.aoi, name=p.name, align_pieces=False)
        from ..remote import open_remote

        # pieces are kept as unwrapped: across a rupture the two sides really moved by more than half a cycle
        with open_remote(p.url, self.ls._session()) as f:
            return read_nisar_gunw(f, self.aoi, name=p.name, align_pieces=False)

    def deformation(self) -> None:
        r, cfg, ev = self.result, self.cfg, self.cfg.event
        if cfg.gunw_source == "NONE":
            return
        try:
            products = self._gunw_products()
        except Exception as e:  # search service down: the rest of the run still stands
            self.emit("deformation", "Interferograms could not be searched",
                      [Note("deformation", WARN, f"NISAR interferogram search failed ({str(e)[:160]}).")])
            return
        groups = pair_groups(products, ev.date)
        if not groups:
            self.emit("deformation", "No interferogram spans the earthquake yet",
                      [Note("deformation", INFO, f"No NISAR interferogram (GUNW) with one image before and one after "
                                                 f"{ev.date} was found over the area ({len(products)} pair(s) searched). "
                                                 "Ground movement needs one; ASF publishes them some days after the "
                                                 "second pass.")])
            return
        from ..remote import AccessError

        best, tried, failed = None, 0, []
        for co_ps, pre_ps, _ in groups[:3]:  # the best-covering pass first; stop once one covers enough
            ifgs = []
            for prod in co_ps:
                try:
                    ifgs.append(self._read_gunw(prod))
                except AccessError:
                    raise
                except (OSError, ValueError, KeyError) as e:
                    failed.append(f"{prod.name}: {str(e)[:120]}")
            if not ifgs:
                continue
            tried += 1
            if r.grid is None:
                r.grid = R.Grid.around(self.aoi, str(ifgs[0].los.rio.crs), cfg.resolution_m)
            los = np.full(r.grid.shape, np.nan, "float32")
            coh = np.full(r.grid.shape, np.nan, "float32")
            for ifg in ifgs:  # frames of one pass: fill the gaps of the first from the next
                los = np.where(np.isnan(los), _on_grid(ifg.los, r.grid), los)
                coh = np.where(np.isnan(coh), _on_grid(ifg.coherence, r.grid), coh)
            share = float(np.isfinite(los).mean())
            if best is None or share > best[0]:
                best = (share, ifgs, los, coh, co_ps, pre_ps)
            if share >= 0.3:
                break
        if best is None:
            self.emit("deformation", "The interferogram could not be read",
                      [Note("deformation", WARN, "Could not read the interferograms: " + "; ".join(failed[:2]))])
            return
        _, ifgs, los, r.coh_co, co_ps, pre = best
        ifg = ifgs[0]
        r.co_pair = {"name": " + ".join(p.name for p in co_ps), "date1": str(ifg.date1), "date2": str(ifg.date2),
                     "direction": ifg.flight_direction, "incidence_deg": ifg.incidence_deg, "frames": len(ifgs),
                     "passes_tried": tried}
        # movement relative to the far field: cells in the outer part of the area with good coherence
        X, Y = np.meshgrid(r.grid.x, r.grid.y)
        ex, ey = r.epicentre_xy()
        dist = np.hypot(X - ex, Y - ey)
        far = (dist >= 0.5 * np.nanmax(dist)) & np.isfinite(los) & (np.nan_to_num(r.coh_co) >= 0.35)
        if far.sum() < 50:
            far = np.isfinite(los)
        r.los = (los - float(np.nanmedian(los[far]))).astype("float32")
        cm = r.los * 100
        ha = r.grid.cell_ha
        moved = np.isfinite(cm) & (np.abs(cm) >= 5)
        st = r.stats
        pieces = (ifg.extras or {}).get("pieces") or {}
        st.update(los_toward_cm=float(np.nanpercentile(cm, 99.9)), los_away_cm=float(np.nanpercentile(cm, 0.1)),
                  moved_5cm_km2=float(moved.sum() * ha / 100), pair_days=(ifg.date2 - ifg.date1).days,
                  coherence_median=float(np.nanmedian(r.coh_co)), gunw_valid_share=float(np.isfinite(cm).mean()),
                  gunw_pieces=pieces.get("pieces"), gunw_main_piece_share=pieces.get("main_fraction"))
        notes = [Note("deformation", WARN if moved.any() else INFO,
                      f"Interferogram {ifg.date1} → {ifg.date2} ({st['pair_days']} days, spanning the earthquake): the "
                      f"ground moved up to {st['los_toward_cm']:.1f} cm toward the satellite and "
                      f"{-st['los_away_cm']:.1f} cm away from it, relative to the edges of the area; "
                      f"{st['moved_5cm_km2']:,.1f} km² moved 5 cm or more.")]
        if st["gunw_valid_share"] < 0.3:
            notes.append(Note("deformation", WARN, f"The best interferogram covers only {st['gunw_valid_share']:.0%} of "
                                                   f"the area ({tried} pass(es) tried): the ground movement shown may "
                                                   "miss the fault. Wait for more passes, or move the area."))
        notes.append(Note("deformation", INFO, f"The interferogram covers {st['gunw_valid_share']:.0%} of the area"
                                               + (f" in {st['gunw_pieces']} separately unwrapped piece(s), the largest "
                                                  f"{st['gunw_main_piece_share']:.0%} of it; values in different pieces "
                                                  "can differ by whole cycles (about 12 cm), so compare within a piece"
                                                  if st.get("gunw_pieces") and st["gunw_pieces"] > 1 else "") + "."))
        notes.extend(n for n in ifg.notes if n.level == WARN)
        if pre:
            try:
                coh = np.full(r.grid.shape, np.nan, "float32")
                for prod in pre:
                    ip = self._read_gunw(prod)
                    coh = np.where(np.isnan(coh), _on_grid(ip.coherence, r.grid), coh)
                r.coh_pre = coh
                r.pre_pair = {"name": " + ".join(p.name for p in pre), "date1": str(ip.date1), "date2": str(ip.date2)}
            except (OSError, ValueError, KeyError) as e:
                notes.append(Note("deformation", INFO, f"The pair before the earthquake could not be read ({e}); "
                                                       "coherence change is skipped."))
        self.emit("deformation", "Measured how the ground moved", notes)

    # ------------------------------------------------------------------ damage proxy
    def damage(self) -> None:
        r, cfg = self.result, self.cfg
        if r.grid is None:
            return
        wc = r.ls.ref.get("worldcover") if r.ls is not None else None
        if wc is None and self.cfg.reference_files.get("worldcover") is None:
            try:
                wc = R.worldcover(r.grid)
            except OSError:
                wc = None
        if wc is None:
            self.emit("damage", "Built-up land unknown", [Note("damage", WARN, "ESA WorldCover could not be read, so "
                                                                               "built-up land is unknown.")])
            return
        r.built = np.nan_to_num(wc["built"]).astype("float32")
        town = r.built >= 0.3
        ha = r.grid.cell_ha
        st = r.stats
        flags = np.zeros(r.grid.shape, bool)
        notes = []
        st["built_km2"] = float(town.sum() * ha / 100)
        if r.ls is not None and r.ls.hh_db is not None and np.isfinite(r.ls.hh_db).any():
            from .landslide import keep_patches

            hh, b, a = r.ls.hh_db, r.ls.before, r.ls.after
            r.hh_change = (_side(hh, a)[0] - _side(hh, b)[0]).astype("float32")
            bs = town & np.isfinite(r.hh_change) & (np.abs(r.hh_change) >= cfg.damage_db)
            bs = keep_patches(bs, 2)
            # the same rule between images on one side of the event: how often towns change this much anyway
            fa = []
            for side in (b, a):
                if len(side) >= 2:
                    h = len(side) // 2
                    c = _side(hh, side[h:])[0] - _side(hh, side[:h])[0]
                    fa.append(keep_patches(town & np.isfinite(c) & (np.abs(c) >= cfg.damage_db), 2).sum()
                              / max(int(town.sum()), 1))
            st["damage_backscatter_ha"] = float(bs.sum() * ha)
            st["damage_backscatter_share"] = float(bs.sum() / max(int(town.sum()), 1))
            st["damage_no_event_share"] = float(np.mean(fa)) if fa else None
            ordinary = fa and st["damage_backscatter_share"] <= 2 * st["damage_no_event_share"]
            extra = (f" Between images with no event in between, {st['damage_no_event_share']:.1%} of built-up land "
                     "changes as much." if fa else "")
            if ordinary:  # no more than the towns change anyway: not counted as damage
                notes.append(Note("damage", GOOD, f"Backscatter: {st['damage_backscatter_share']:.1%} of built-up land "
                                                  f"changed by {cfg.damage_db:g} dB or more in HH across the earthquake, "
                                                  f"no more than usual.{extra} No sign of damage from backscatter."))
            else:
                flags |= bs
                notes.append(Note("damage", WARN if bs.any() else GOOD,
                                  f"Backscatter: {st['damage_backscatter_ha']:,.1f} ha of built-up land "
                                  f"({st['damage_backscatter_share']:.1%}) changed by {cfg.damage_db:g} dB or more in "
                                  f"HH across the earthquake.{extra}"))
        if r.coh_co is not None and r.coh_pre is not None:
            drop = r.coh_pre - r.coh_co
            ch = town & np.isfinite(drop) & (drop >= cfg.coherence_drop) & (r.coh_pre >= 0.5)
            st["damage_coherence_ha"] = float(ch.sum() * ha)
            flags |= ch
            notes.append(Note("damage", WARN if ch.any() else GOOD,
                              f"Coherence: {st['damage_coherence_ha']:,.1f} ha of built-up land that was stable before "
                              f"the earthquake lost {cfg.coherence_drop:g} or more coherence across it."))
        r.damage = flags
        st["damage_ha"] = float(flags.sum() * ha)
        pop = r.ls.ref.get("population") if r.ls is not None else None
        if pop is not None:
            st["damage_people"] = float(pop[flags].sum())
        if notes:
            notes.append(Note("damage", INFO, "A damage proxy points to where to look first; it is not a damage "
                                              "survey. Construction, demolition and parked vehicles also change "
                                              "the signal."))
        self.emit("damage", "Looked for signs of damage in built-up areas", notes)

    # ------------------------------------------------------------------ outputs
    def figures(self) -> None:
        from . import figures as F

        r = self.result
        self.emit("figures", "Drawing maps")
        for name, fn in F.QUAKE.items():
            try:
                r.figures[name] = {t: fn(r, t) for t in ("light", "dark")}
            except F.Skip:
                continue
        if r.ls is not None:
            for name, fn in F.LANDSLIDE.items():
                try:
                    r.figures[f"slides_{name}"] = {t: fn(r.ls, t) for t in ("light", "dark")}
                except F.Skip:
                    continue

    def write_outputs(self) -> Path:
        from .. import provenance
        from .landslide import zones_geojson
        from .report import quake_report

        r, cfg = self.result, self.cfg
        out = cfg.run_dir
        out.mkdir(parents=True, exist_ok=True)
        tags = {k.upper(): v for k, v in provenance().items()}
        layers = []
        if r.los is not None:
            layers += [("los_shift_cm", r.los * 100), ("coherence_across", r.coh_co)]
        if r.damage is not None:
            layers.append(("possible_damage", r.damage.astype("float32")))
        if r.hh_change is not None:
            layers.append(("hh_change_db", r.hh_change))
        if r.ls is not None:
            layers += [("landslide_scars", r.ls.scars.astype("float32")), ("slope_deg", r.ls.slope)]
        for key, arr in layers:
            path = out / f"{key}.tif"
            r.grid.da(arr, key).rio.to_raster(path, driver="GTiff", compress="deflate", tags=tags)
            r.outputs[key] = str(path)
        if r.ls is not None and r.ls.zones:
            gj = out / "landslide_scars.geojson"
            gj.write_text(json.dumps(zones_geojson(r.ls), default=str))
            r.outputs["scars_geojson"] = str(gj)
        fig_dir = out / "figures"
        fig_dir.mkdir(exist_ok=True)
        for name, themes in r.figures.items():
            (fig_dir / f"{name}.png").write_bytes(themes["light"])
        (out / "metrics.json").write_text(json.dumps(summary(r), indent=2, default=str))
        r.outputs["metrics"] = str(out / "metrics.json")
        report = out / "report.html"
        report.write_text(quake_report(r), encoding="utf-8")
        r.outputs["report"] = str(report)
        self.emit("report", f"Wrote the report, maps and tables to {out}")
        return report

    def run(self) -> QuakeResult:
        self.radar()
        self.deformation()
        if self.result.grid is None:
            raise NoGCOVError(f"No NISAR images or interferograms span {self.cfg.event.date} over this area yet. NISAR "
                              "images over India start in June 2026; ASF publishes new ones a few days after each "
                              "pass.")
        self.damage()
        self.figures()
        self.write_outputs()
        return self.result


def summary(r: QuakeResult) -> dict:
    from .. import provenance

    return {
        "software": provenance(),
        "config": r.config.to_dict(),
        "event": r.event.to_dict(),
        "interferogram_across": r.co_pair,
        "interferogram_before": r.pre_pair,
        "stats": r.stats,
        "landslides": None if r.ls is None else {"stats": r.ls.stats, "scars": [z.to_row() for z in r.ls.zones]},
        "notes": [n.to_dict() for n in r.notes] + ([n.to_dict() for n in r.ls.notes] if r.ls is not None else []),
        "citations": {"usgs": CITATION_USGS, "hrsl": R.CITATIONS["hrsl"]},
    }
