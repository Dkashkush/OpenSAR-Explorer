# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""The demos: five made-up places with known answers.

Each place is invented and written in the real satellite file formats, with something hidden in it: a sinking city,
a cleared patch of forest, a flood. Because we know what was hidden, a demo can say whether the app found it, and
whether it reported something that is not there. Nothing in a demo is a real place, a real event or a real result;
real results are in docs/real-data-results.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

__all__ = ["DEMOS", "Check", "Demo", "run_demo"]


@dataclass(frozen=True)
class Check:
    """One hidden thing: what it is, what was hidden, what the app found, and whether that is right."""

    what: str
    hidden: str
    found: str
    ok: bool


@dataclass(frozen=True)
class Demo:
    key: str
    name: str  # the made-up place
    tool: str  # what it shows
    page: str  # the app page that does the same for a real place
    module: str  # page colours
    icon: str
    story: str
    picture: str  # what the colours of its picture mean (static/img/demo_<key>.webp)
    hidden: tuple[str, ...]
    config: Callable[[str], object]  # output folder -> run configuration
    check: Callable[[object], list[Check]]


def _mesh(grid) -> tuple[np.ndarray, np.ndarray]:
    return np.meshgrid(grid.x, grid.y)


def _near(value: float, truth: float, tol: float) -> bool:
    return bool(np.isfinite(value) and abs(value - truth) <= tol)


# ---------------------------------------------------------------------- ground motion
def _motion_config(out: str):
    from .demo import demo_config

    return demo_config(output_dir=out)


def _motion_check(res) -> list[Check]:
    from .demo import DEMO_BBOX, Scene
    from .aoi import AOI

    scene = Scene(AOI.from_bbox(*DEMO_BBOX, name="demo"))
    da = res.rates[0].rate
    X, Y = np.meshgrid(da.x, da.y)
    Z = scene.vertical_rate(X, Y) * 1000

    def look(centre, radius):
        sel = np.hypot(X - centre[0], Y - centre[1]) < radius
        out = {}
        for rm in res.rates:
            v = rm.rate.values[sel] * 1000
            out[rm.sensor] = float(np.nanmedian(v)) if np.isfinite(v).mean() > 0.2 else float("nan")
        return float(np.median(Z[sel])), out

    def words(rates: dict) -> str:
        return "; ".join(f"{s}: {abs(v):.0f} mm a year" if np.isfinite(v) else f"{s}: cannot see through the trees"
                         for s, v in rates.items())

    t_city, city = look(scene.city, 700)
    t_slide, slide = look(scene.slide, 450)
    from pyproj import Transformer

    tr = Transformer.from_crs("EPSG:4326", scene.crs, always_xy=True)
    false = [h for h in res.comparison.hotspots
             if min(np.hypot(*np.subtract(tr.transform(h.lon, h.lat), scene.city)) / 9000,
                    np.hypot(*np.subtract(tr.transform(h.lon, h.lat), scene.slide)) / 4000) > 1]
    return [
        Check("City sinking over a groundwater field", f"{abs(t_city):.0f} mm a year at its centre", words(city),
              all(_near(v, t_city, 12) for v in city.values())),
        Check("Slow landslide under forest", f"{abs(t_slide):.0f} mm a year", words(slide),
              _near(slide.get("NISAR", float("nan")), t_slide, 12)),
        Check("Places that do not move", "nothing to report",
              f"{len(false)} false alarm{'s' if len(false) != 1 else ''}"
              + (f" ({sum(h.area_km2 for h in false):.0f} km², from noise in the atmosphere)" if false else ""),
              not false),
    ]


# ---------------------------------------------------------------------- forest
def _forest_config(out: str):
    from .biomass.demo import forest_demo_config

    return forest_demo_config(output_dir=out)


def _forest_check(r) -> list[Check]:
    from .biomass.demo import CHANGE_INDEX, DEMO_DATES, ForestScene

    scene = ForestScene.for_bbox()
    X, Y = np.meshgrid(np.arange(r.grid.x[0], r.grid.x[-1], 20.0), np.arange(r.grid.y[0], r.grid.y[-1], -20.0))
    m = scene.masks(X, Y)
    ha = {k: float(m[k].sum() * 0.04) for k in ("new", "unmapped", "old")}
    by = {k: [z for z in r.zones if z.kind == k] for k in ("new", "unmapped", "hansen")}

    def words(zones, extra="") -> str:
        return (f"{sum(z.area_ha for z in zones):.0f} ha{extra}" if zones else "not found")

    a, b = DEMO_DATES[CHANGE_INDEX - 1], DEMO_DATES[CHANGE_INDEX]
    when = f", dated {by['new'][0].when.replace('between ', '').replace(' and ', ' to ')}" if by["new"] else ""
    extra = sum(len(v) for v in by.values()) - 3
    return [
        Check("Mine extension cleared during the monsoon", f"{ha['new']:.0f} ha, {a} to {b}", words(by["new"], when),
              len(by["new"]) == 1 and _near(by["new"][0].area_ha, ha["new"], 0.15 * ha["new"])),
        Check("Patch cut in early 2026, on no global map yet", f"{ha['unmapped']:.0f} ha", words(by["unmapped"]),
              len(by["unmapped"]) == 1 and _near(by["unmapped"][0].area_ha, ha["unmapped"], 0.2 * ha["unmapped"])),
        Check("Old mine cut, already on the global map", f"{ha['old']:.0f} ha", words(by["hansen"]),
              len(by["hansen"]) == 1 and _near(by["hansen"][0].area_ha, ha["old"], 0.1 * ha["old"])),
        Check("Standing forest", "nothing to report", f"{max(extra, 0)} false alarms", extra <= 0),
    ]


# ---------------------------------------------------------------------- flood
def _flood_config(out: str):
    from .disaster.demo import flood_demo_config

    return flood_demo_config(output_dir=out)


def _flood_check(r) -> list[Check]:
    from .disaster.demo import CHANNEL_M, FLOOD_REACH_M, STORM, FloodScene

    scene = FloodScene.for_bbox()
    X, Y = _mesh(r.map_grid)
    m, d = scene.masks(X, Y), np.abs(scene.distance(X, Y))
    km = r.map_grid.cell_ha / 100

    def truth(when):
        reach = FLOOD_REACH_M[when]
        wet = (d < reach) & ~m["forest"] & ~m["village"] & ~m["river"]
        if reach >= 3000:
            wet |= m["village"] & (d < 3000) & (d > 2000) | m["channel"]
        return float(wet.sum() * km)

    k = r.peak_index
    hidden = [truth(d) for d in r.dates]
    found = [row["flood_km2"] for row in r.by_date]
    dry = max((f for h, f in zip(hidden, found) if h == 0), default=0.0)
    trees, seen = float((m["forest_strip"] | m["reeds"]).sum() * km), float(r.stats.get("flooded_veg_max_km2") or 0)
    arm = m["channel"]
    length = arm.sum() * r.map_grid.res**2 / CHANNEL_M  # metres
    share = float(r.water[k][arm].mean())
    fields, left_out = float(m["paddy"].sum() * km), float(r.stats.get("rice_km2") or 0)
    return [
        Check("Monsoon flood at its largest", f"{max(hidden):.0f} km²", f"{found[k]:.0f} km² on {r.dates[k].day} {r.dates[k]:%B}",
              _near(found[k], max(hidden), 0.05 * max(hidden))),
        Check(f"An old river arm, {CHANNEL_M} m wide, that fills with the flood", f"{100 * round(length / 100)} m long",
              f"{100 * round(share * length / 100)} m of it", share > 0.9),
        Check("Water standing under riverside trees and between reeds", f"{trees:.0f} km²", f"{seen:.0f} km²",
              _near(seen, trees, 0.2 * trees)),
        Check("Rice fields filled for planting, which look like a flood", f"{fields:.0f} km², not a flood",
              f"{left_out:.0f} km², counted apart", _near(left_out, fields, 0.15 * fields)),
        Check("Passes with no flood", "nothing to report", f"{dry:.1f} km² at most", dry < 0.5),
        Check("A pass spoilt by a storm", "must not be used", "left out" if STORM not in r.dates else "used",
              STORM not in r.dates),
    ]


# ---------------------------------------------------------------------- landslides
def _landslide_config(out: str):
    from .disaster.demo import landslide_demo_config

    return landslide_demo_config(output_dir=out)


def _landslide_check(r) -> list[Check]:
    from .disaster.demo import LS_SCARS, HillScene

    scene = HillScene.for_bbox()
    X, Y = _mesh(r.grid)
    ha = r.grid.cell_ha
    steep = np.nan_to_num(r.slope) >= r.config.min_slope_deg
    scars = [scene.scar(X, Y, i) for i in range(len(LS_SCARS))]
    from scipy.ndimage import binary_dilation

    def got(i):
        near = binary_dilation(scars[i], iterations=2)
        return sum(z.area_ha for z in r.zones if (near & (r.scar_labels == z.id)).any())

    any_scar = binary_dilation(np.any(scars, axis=0), iterations=2)
    false = [z for z in r.zones if not (any_scar & (r.scar_labels == z.id)).any()]
    big, small = float((scars[0] & steep).sum() * ha), [float((s & steep).sum() * ha) for s in scars[1:]]
    return [
        Check("A 2 km debris flow", f"{big:.0f} ha on the steep part of the slope", f"{got(0):.0f} ha",
              _near(got(0), big, 0.25 * big)),
        Check("Two smaller slides", " and ".join(f"{v:.0f} ha" for v in small),
              " and ".join(f"{got(i):.0f} ha" for i in (1, 2)),
              all(_near(got(i + 1), v, max(1.0, 0.3 * v)) for i, v in enumerate(small))),
        Check("Look-alikes: felled forest, harvested fields, a pasture drying out", "not landslides",
              f"{len(false)} reported by mistake" if false else "none reported", not false),
    ]


# ---------------------------------------------------------------------- earthquake
def _quake_config(out: str):
    from .disaster.demo import quake_demo_config

    return quake_demo_config(output_dir=out)


def _quake_check(r) -> list[Check]:
    from .disaster.demo import LS_SCARS, QuakeScene

    scene = QuakeScene.for_bbox()
    X, Y = _mesh(r.grid)
    t = scene.shift(X, Y) * 100
    hidden, found = float(t.max() - t.min()), r.stats.get("los_toward_cm", np.nan) - r.stats.get("los_away_cm", np.nan)
    block = float(np.pi * 200 ** 2 / 1e4)
    n = r.ls.stats.get("n_scars", 0) if r.ls is not None else 0
    return [
        Check("Ground lifted on one side, dropped on the other", f"{hidden:.0f} cm between the two", f"{found:.0f} cm",
              _near(found, hidden, 3)),
        Check("A collapsed block in one village", f"{block:.0f} ha", f"{r.stats.get('damage_ha', 0):.0f} ha",
              _near(r.stats.get("damage_ha", np.nan), block, 0.3 * block)),
        Check("Slopes set off by the shaking", f"{len(LS_SCARS)}", f"{n}", n == len(LS_SCARS)),
    ]


DEMOS: dict[str, Demo] = {d.key: d for d in (
    Demo("flood", "A river in flood", "Floods", "Disasters", "disaster", "🌊",
         "A meandering river crosses farmland with four villages. Early in July farmers fill rice fields with water for "
         "planting, which looks like a flood and must not be reported as one. The real flood rises in mid-July, reaches "
         "two of the villages, stands under trees and between reeds, fills an old river arm only 60 m wide, and is gone by "
         "the end of August. Two tracks of the satellite pass over, four days apart. Only the second one sees the crest, and "
         "a storm spoils one of its images.",
         "Bright blue is flooded land on 30 July, dark blue the river itself, green the water standing under trees and "
         "between reeds, yellow the rice fields planted in July.",
         ("A flood at its largest on 30 July, between two passes of the first track", "An old river arm, only 60 m wide",
          "Water standing under trees and between reeds", "Rice fields filled with water for planting",
          "Passes with no flood at all, and one spoilt by a storm"), _flood_config, _flood_check),
    Demo("landslide", "Hills after a cloudburst", "Landslides", "Disasters", "disaster", "⛰️",
         "Forested hills above a farmed valley. After a cloudburst on 30 July three slopes fail. Three other changes "
         "look similar and must not be reported.",
         "Red marks the slopes the app reported. The pale patches are the look-alikes.",
         ("One long debris flow and two smaller slides", "Forest felled before the rain",
          "Harvested fields, and a steep pasture that dries out"), _landslide_config, _landslide_check),
    Demo("quake", "A magnitude 6.4 earthquake", "Earthquakes", "Disasters", "disaster", "🌍",
         "The same hills, shaken by a thrust earthquake. The ground lifts on one side of the fault and drops on the "
         "other, part of a village collapses and three slopes fail.",
         "Red moved toward the satellite, blue away from it, with a line every 2 cm. The dark spot is the collapsed "
         "block.",
         ("Ground shifted by several centimetres", "A collapsed village block", "Three failed slopes"),
         _quake_config, _quake_check),
    Demo("motion", "A sinking city", "Ground motion", "Ground Motion", "motion", "🛰️",
         "A city sinks as its groundwater is pumped out, and a hillside creeps under thick forest. Two satellites "
         "watch: NISAR's long waves pass through leaves, Sentinel-1's short waves do not.",
         "NISAR on the left, Sentinel-1 on the right. Red is sinking; grey is where the satellite sees no steady "
         "signal.",
         ("A city sinking by up to 10 cm a year", "A slow landslide hidden under forest",
          "Everything else standing still"), _motion_config, _motion_check),
    Demo("forest", "A forest beside a mine", "Forests & biomass", "Forests & Biomass", "forest", "🌳",
         "A deciduous forest of varying density with a river, fields and an old mine cut. During the monsoon the "
         "mine is extended into the forest.",
         "Darker green holds more wood. Red is the new clearing, orange a patch no global map shows, violet the old "
         "mine.",
         ("New clearing for the mine, on a known date", "A patch cut early in 2026 that no global map shows",
          "The old cut, which the global map does show"), _forest_config, _forest_check),
)}


def run_demo(key: str, output_dir: str):
    """Run one demo from start to finish without the web page; returns its result (then ``DEMOS[key].check(result)``)."""
    if key == "motion":
        from .pipeline import Pipeline as Run
    elif key == "forest":
        from .biomass.pipeline import ForestPipeline as Run
    elif key == "flood":
        from .disaster.pipeline import FloodPipeline as Run
    elif key == "landslide":
        from .disaster.landslide import LandslidePipeline as Run
    else:
        from .disaster.quake import QuakePipeline as Run
    return Run(DEMOS[key].config(output_dir)).run()
