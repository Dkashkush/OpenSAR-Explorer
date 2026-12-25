# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Plain-language summary and the self-contained HTML report of a flood run."""

from __future__ import annotations

import html
from datetime import datetime

from .. import __author__, __copyright__
from ..biomass.report import _md, _notes_html
from ..notes import GOOD, INFO, WARN
from ..report import CSS, LEVEL_LABEL, _img
from . import reference as R
from . import water as W


ARROWS = {"ASCENDING": "↑", "DESCENDING": "↓"}  # flying north, flying south


def plain_summary(r) -> list[tuple[str, str]]:
    from .pipeline import unclear_text, water_texts

    out: list[tuple[str, str]] = []
    st, dates = r.stats, r.dates
    if r.synthetic:
        out.append((INFO, "This is the synthetic demo: a made-up river floodplain written in the real NISAR file "
                          "format."))
    if st.get("flood_max_km2") and not r.clear:
        out.append((GOOD, unclear_text(r)))
        out += [(INFO, t) for t in water_texts(r)]
    elif st.get("flood_max_km2"):
        pk = r.by_date[r.peak_index]
        people = (f" About **{pk['people']:,.0f} people** live in it or right beside it." if pk.get("people") is not None
                  else "")
        out.append((WARN, f"**Largest flood on {dates[r.peak_index]}: {pk['flood_km2']:,.1f} km² of land under "
                          f"water**.{people}"))
        out += [(INFO, t) for t in water_texts(r)]
        extra = []
        if st.get("cropland_max_ha"):
            extra.append(f"{st['cropland_max_ha']:,.0f} ha of cropland")
        if st.get("built_max_ha"):
            extra.append(f"{st['built_max_ha']:,.0f} ha of built-up land")
        total = (f"Between {dates[0]} and {dates[-1]}, {st['flood_max_km2']:,.1f} km² was flooded at least once"
                 + (f" ({', '.join(extra)})" if extra else "")
                 + (f", {st['flood_twice_km2']:,.1f} km² of it on two images or more" if st.get("flood_twice_km2") else "") + ".")
        out.append((INFO, total))
        if r.zones:
            z = r.zones[0]
            who = f"{z.people:,.0f} people, " if z.people else ""
            out.append((INFO, f"Most affected place: around {z.lat:.4f} N, {z.lon:.4f} E ({who}{z.area_ha:,.0f} ha), "
                              f"under water from {z.first} to {z.last}, up to about {z.days:.0f} days."))
    else:
        out.append((GOOD, f"No flooding was found between {dates[0]} and {dates[-1]} beyond the normal rivers and "
                          "lakes."))
        out += [(INFO, t) for t in (water_texts(r) if r.by_date else [])]
    if st.get("flooded_veg_max_km2"):
        out.append((INFO, f"Another {st['flooded_veg_max_km2']:,.1f} km² may have been water under plants (reeds, drowned "
                          "crops, trees) at some time. It is a weak sign and not counted as flood: in photographs of two "
                          "Indian floodplains, about half of such land was wet."))
    if "water_balanced_accuracy" in st:
        out.append((GOOD if st["water_balanced_accuracy"] >= 0.9 else INFO,
                    f"Checked against the 40-year JRC water record on parts of the area not used for training: "
                    f"NISAR finds {st['water_detection']:.0%} of the known water and calls {st['water_false_alarm']:.0%} "
                    "of dry land wet."))
    out.append((INFO, "Satellite pictures, not live: each image shows the moment NISAR passed. For warnings and "
                      "relief, follow IMD, CWC and your state disaster management authority."))
    return out


def build_report(r) -> str:
    e = html.escape
    cfg, st = r.config, r.stats
    w, s, ea, n = cfg.get_aoi().bounds
    fig = r.figures
    tiles = []
    if r.clear:
        tiles += [(f"{st['flood_max_km2']:,.1f} km²", "Flooded at least once"), (st["peak_date"], "Largest flood")]
    else:
        tiles.append(("none", "Clear flood"))
    if st.get("rice_km2"):
        tiles.append((f"{st['rice_km2']:,.0f} km²", "Rice planting, not counted"))
    if r.clear and st.get("people_max") is not None:
        tiles.append((f"{st['people_max']:,.0f}", "People in or beside flooded land"))
    if r.clear and st.get("cropland_max_ha") is not None:
        tiles.append((f"{st['cropland_max_ha']:,.0f} ha", "Cropland flooded"))
    if "water_balanced_accuracy" in st:
        tiles.append((f"{st['water_balanced_accuracy']:.0%}", "Water check, held-out"))
    tiles_html = "".join(f'<div class="tile"><div class="v">{e(v)}</div><div class="k">{e(k)}</div></div>'
                         for v, k in tiles)
    summary = "".join(f'<li><span class="tag {LEVEL_LABEL.get(lv, LEVEL_LABEL["info"])[0]}">'
                      f'{LEVEL_LABEL.get(lv, LEVEL_LABEL["info"])[1]}</span><span>{_md(t)}</span></li>'
                      for lv, t in plain_summary(r))
    def num(v, nd=0):
        return "" if v is None else f"{v:,.{nd}f}"

    driest = {(t.number, t.driest) for t in r.tracks}
    rows = "".join(
        f"<tr><td>{e(d['date'])}{' (driest of its track)' if (d['track'], r.dates[i]) in driest else ''}</td>"
        f"<td>{e(str(d['track'] or ''))} {ARROWS.get(d['direction'] or '', '')}</td><td>{num(d['water_km2'], 1)}</td>"
        f"<td>{num(d['flood_km2'], 1)}</td><td>{num(d['open_km2'], 1)}</td>"
        f"<td>{'too early to tell' if d['rice_km2'] is None else num(d['rice_km2'], 1)}</td>"
        f"<td>{num(d['flooded_veg_km2'], 1)}</td>"
        f"<td>{num(d['people'])}</td><td>{num(d['cropland_ha'])}</td>"
        f"<td>{'' if r.levels is None else num(float(r.levels[i]), 1)}</td></tr>"
        for i, d in enumerate(r.by_date))
    by_date = ('<div class="scroll"><table><thead><tr><th>Image</th><th>Track</th><th>Water (km²)</th><th>Flood (km²)</th>'
               "<th>of it open water (km²)</th><th>Rice planting, not counted (km²)</th>"
               "<th>Possible water under plants (km²)</th><th>People in or beside the flood</th>"
               "<th>Cropland flooded (ha)</th><th>Water level (dB)</th></tr></thead>"
               f"<tbody>{rows}</tbody></table></div>")
    zrows = "".join(f"<tr><td>{z.id}</td><td>{z.area_ha:,.0f}</td><td>{z.lat:.4f}, {z.lon:.4f}</td><td>{z.first} → "
                    f"{z.last}</td><td>{z.days:.0f}</td><td>{z.people:,.0f}</td><td>{z.cropland_ha:,.0f}</td>"
                    f"<td>{z.share_seasonal:.0%}</td></tr>" for z in r.zones[:60])
    zones = ('<div class="scroll"><table><thead><tr><th>#</th><th>Area (ha)</th><th>Lat, lon</th><th>Flooded</th>'
             "<th>Days</th><th>People</th><th>Cropland (ha)</th><th>Usually floods</th></tr></thead>"
             f"<tbody>{zrows}</tbody></table></div>") if r.zones else "<p>No flood zones above the minimum size.</p>"

    def block(key, alt, width=None):
        if key not in fig:
            return ""
        style = f' style="max-width:{width}px;margin-top:12px"' if width else ' style="margin-top:12px"'
        return f"<div{style}>{_img(fig[key], alt)}</div>"

    sections = [("Flood maps", block("maps", "Driest image, largest flood and flooded land") + _notes_html(r, {"impact"})
                 + zones),
                ("Image by image", block("timeline", "Flooded area and people through time", 760) + by_date),
                ("Water detection and its check", block("check", "Water vs land backscatter", 640)
                 + _notes_html(r, {"water"})),
                ("Data", _notes_html(r, {"search", "load", "reference"}))]
    body = "".join(f'<h2>{i + 1} · {e(t)}</h2><div class="card">{c}</div>' for i, (t, c) in enumerate(sections) if c)
    method = (
        "<p>Calm water reflects the radar wave away like a mirror, so it is the darkest surface in NISAR's "
        "co-polarised (HH) image. For every image, the level separating water from land is learned over the area "
        "itself, from places the JRC Global Surface Water record shows as almost always water and places it never "
        "saw wet, on 70 % of the area (2 km blocks); the other 30 % checks it. NISAR comes back over the same track every 12 "
        "days, and neighbouring tracks see the same ground on other days, from another side. All tracks that cover the area "
        "are used, each judged by itself (its own levels, its own driest image), because the angle changes the brightness; "
        "then the images are put in order of time. Images on which wind or heavy rain made the water almost as bright as the "
        "land are left out. "
        f"This is done on cells of {r.grid.res:.0f} m, where radar speckle hardly matters. The water is then mapped on cells of "
        f"{r.map_grid.res:.0f} m, so that narrow channels show. Dry sand and smooth crops can be nearly as dark as water, so a "
        f"dark cell counts only within {W.CORE_REACH_M:.0f} m of a core at least {W.CORE_DB:g} dB below the level, in patches of "
        f"at least {W.PATCH_HA:g} ha. A flood is water that is not there on "
        "the driest image of the period and is not permanent water. Farmers also fill rice fields with water for "
        "planting. Those fields are told apart by the images that follow (36 to 120 days later): the young crop's upright "
        f"stems stand in water, so HH rises at least {W.RICE_RISE_DB:g} dB and ends up at least {W.RICE_GAP_DB:g} dB above HV, "
        "which a drained field does not do. They are counted apart, unless the crop already stood there before the water "
        f"came. What one track learns about rice also counts for another track's images within {W.RICE_SHARED} days.</p><p><strong>Water under plants</strong> is a weaker sign, so it is shown apart and not counted as flood. Between "
        "low plants (grass, reeds, drowned crops) the radar wave still reaches the water: HH falls at least "
        f"{W.PLANTS_DROP_HH:g} dB and HV at least {W.PLANTS_DROP_HV:g} dB below their level on the drier images, but not as far as "
        f"over open water, within {W.PLANTS_REACH_M:.0f} m of mapped water. Under trees and tall plants the opposite happens: the "
        f"wave bounces off the water and the stems, and HH rises by at least {cfg.rise_db:g} dB (and at least 2 dB more than HV, "
        "which growing leaves also raise). That is reported in forest, wetland and mangrove only.</p>"
        "<p>People are counted from "
        "the HRSL map (where people lived, not who was there on the day). Most of them live at the edge of the flooded land, "
        "because houses stand on higher ground. Cropland and built-up land come from ESA "
        "WorldCover 2021.</p><p><strong>Limits.</strong> Each image is a snapshot when NISAR passed (every few days); "
        "floods between passes are missed. Wind, heavy rain and wet sand can make land or water look different; "
        "steep slopes facing away from the radar can look dark like water. Not a warning system: follow IMD, CWC and "
        "your state disaster management authority.</p>")
    refs = [html.escape(R.CITATIONS[k]) for k in ("jrc", "hrsl")]
    refs.insert(0, "NISAR L2 GCOV data: NASA/ISRO, distributed by the Alaska Satellite Facility (ASF) DAAC."
                if not r.synthetic else "Synthetic demo data generated by OpenSAR Explorer (not real measurements).")
    refs.append("Land cover: Zanaga, D. et al. (2022). ESA WorldCover 10 m 2021 v200. CC BY 4.0.")
    banner = ('<p class="banner"><strong>Synthetic demo data.</strong> A simulated river floodplain built to show how '
              "the tool works; not real measurements of this location.</p>" if r.synthetic else "")
    files = "".join(f"<li><code>{e(k)}</code>: {e(str(v))}</li>" for k, v in r.outputs.items())
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OpenSAR Explorer: Flood report</title><style>{CSS}</style></head>
<body><main>
<p class="sub" style="margin:0 0 2px">OpenSAR Explorer · Disasters module (floods) · created by {e(__author__)} ·
{e(__copyright__)}</p>
<h1>Floods: {e(cfg.name)}</h1>
<p class="sub">Area {w:.3f}–{ea:.3f}°E, {s:.3f}–{n:.3f}°N · map cells {r.map_grid.res:.0f} m · NISAR L2 GCOV,
{len(r.scenes)} images{f" from {r.dates[0]} to {r.dates[-1]}" if r.scenes else ""} · generated
{datetime.now():%Y-%m-%d %H:%M}</p>
{banner}
<div class="tiles">{tiles_html}</div>
<h2>In short</h2><div class="card"><ul class="notes">{summary}</ul></div>
{body}
<h2>Method and limits</h2><div class="card">{method}</div>
<h2>References and data credits</h2><div class="card"><ol>{"".join(f"<li>{x}</li>" for x in refs)}</ol></div>
<h2>Files</h2><div class="card"><ul>{files}</ul></div>
</main></body></html>"""


# ---------------------------------------------------------------------- shared page and the landslide report
def page(module: str, title: str, sub: str, tiles: list[tuple[str, str]], summary: list[tuple[str, str]],
         sections: list[tuple[str, str]], method: str, refs: list[str], outputs: dict, banner: str = "") -> str:
    e = html.escape
    tiles_html = "".join(f'<div class="tile"><div class="v">{e(v)}</div><div class="k">{e(k)}</div></div>'
                         for v, k in tiles)
    items = "".join(f'<li><span class="tag {LEVEL_LABEL.get(lv, LEVEL_LABEL["info"])[0]}">'
                    f'{LEVEL_LABEL.get(lv, LEVEL_LABEL["info"])[1]}</span><span>{_md(t)}</span></li>'
                    for lv, t in summary)
    body = "".join(f'<h2>{i + 1} · {e(t)}</h2><div class="card">{c}</div>' for i, (t, c) in enumerate(sections) if c)
    files = "".join(f"<li><code>{e(k)}</code>: {e(str(v))}</li>" for k, v in outputs.items())
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OpenSAR Explorer: {e(module)} report</title><style>{CSS}</style></head>
<body><main>
<p class="sub" style="margin:0 0 2px">OpenSAR Explorer · Disasters module ({e(module.lower())}) · created by
{e(__author__)} · {e(__copyright__)}</p>
<h1>{e(title)}</h1>
<p class="sub">{sub} · generated {datetime.now():%Y-%m-%d %H:%M}</p>
{banner}
<div class="tiles">{tiles_html}</div>
<h2>In short</h2><div class="card"><ul class="notes">{items}</ul></div>
{body}
<h2>Method and limits</h2><div class="card">{method}</div>
<h2>References and data credits</h2><div class="card"><ol>{"".join(f"<li>{x}</li>" for x in refs)}</ol></div>
<h2>Files</h2><div class="card"><ul>{files}</ul></div>
</main></body></html>"""


def _block(fig: dict, key: str, alt: str, width=None) -> str:
    if key not in fig:
        return ""
    style = f' style="max-width:{width}px;margin-top:12px"' if width else ' style="margin-top:12px"'
    return f"<div{style}>{_img(fig[key], alt)}</div>"


def landslide_summary(r) -> list[tuple[str, str]]:
    st, cfg = r.stats, r.config
    out: list[tuple[str, str]] = []
    if r.synthetic:
        out.append((INFO, "This is the synthetic demo: made-up forested hills written in the real NISAR file format."))
    what = "the earthquake" if cfg.trigger == "earthquake" else "the heavy rain"
    if r.zones:
        z = r.zones[0]
        out.append((WARN, f"**{len(r.zones)} possible landslide scar{'s' if len(r.zones) != 1 else ''}, "
                          f"{st['scar_ha']:,.1f} ha in all**, appeared on forested slopes after {what} of "
                          f"{cfg.event_date:%d %B %Y}."))
        out.append((INFO, f"Largest: {z.area_ha:,.1f} ha around {z.lat:.4f} N, {z.lon:.4f} E, a {z.slope_deg:.0f}° slope "
                          f"at {z.elevation_m:,.0f} m; the forest signal fell by {z.drop_db:.0f} dB."))
        if st.get("people_near"):
            out.append((INFO, f"About {st['people_near']:,.0f} people live within 250 m of the scars."))
    else:
        out.append((GOOD, f"No fresh landslide scars above {cfg.min_area_ha:g} ha were found after {what} of "
                          f"{cfg.event_date:%d %B %Y}."))
    fa = st.get("no_event_share")
    if fa is not None:
        ratio = st.get("signal_ratio")
        if ratio is not None and ratio != float("inf"):
            lvl = GOOD if ratio >= 3 else (INFO if ratio >= 1.5 else WARN)
            out.append((lvl, f"Checked against images with no event between them: {ratio:.1f}× more slope changed "
                             f"across the event than the noise level (about {st['expected_false_ha']:,.1f} ha of "
                             "false alarms expected)."))
    out.append((INFO, "Radar sees through cloud, so slopes can be checked during the monsoon. Field checks and "
                      "your state disaster management authority have the final word."))
    return out


def landslide_report(r) -> str:
    from . import terrain as T

    e = html.escape
    cfg, st = r.config, r.stats
    w, s, ea, n = cfg.get_aoi().bounds
    tiles = [(str(st.get("n_scars", 0)), "Possible scars"), (f"{st.get('scar_ha', 0):,.1f} ha", "Scar area")]
    if st.get("people_near") is not None:
        tiles.append((f"{st['people_near']:,.0f}", "People within 250 m"))
    if st.get("signal_ratio") not in (None, float("inf")):
        tiles.append((f"{st['signal_ratio']:.1f}×", "Above the no-event rate"))
    tiles.append((f"{cfg.event_date:%d %b %Y}", "Event date"))
    rows = "".join(f"<tr><td>{z.id}</td><td>{e(z.label)}</td><td>{z.area_ha:,.1f}</td><td>{z.lat:.4f}, {z.lon:.4f}</td>"
                   f"<td>{z.slope_deg:.0f}° (max {z.slope_max_deg:.0f}°)</td><td>{z.elevation_m:,.0f}</td>"
                   f"<td>{z.drop_db:.1f}</td><td>{z.people_near:,.0f}</td></tr>" for z in r.zones[:80])
    table = ('<div class="scroll"><table><thead><tr><th>#</th><th>Label</th><th>Area (ha)</th><th>Lat, lon</th>'
             "<th>Slope</th><th>Height (m)</th><th>HV drop (dB)</th><th>People within 250 m</th></tr></thead>"
             f"<tbody>{rows}</tbody></table></div>") if r.zones else "<p>No scars above the minimum size.</p>"
    dates = "".join(f"<li>{d}: {'before' if k in r.before else 'after'}</li>" for k, d in enumerate(r.dates))
    sections = [("Landslide map", _block(r.figures, "maps", "Before, after and possible scars") + _notes_html(r, {"impact"})
                 + table),
                ("How sure: signal vs noise", _block(r.figures, "check", "Signal vs no-event check", 640)
                 + _notes_html(r, {"detect"})),
                ("Data", f"<ul>{dates}</ul>" + _notes_html(r, {"search", "load", "reference"}))]
    method = (
        "<p>A landslide strips the trees off a slope. NISAR's cross-polarised L-band signal (HV) comes mostly from "
        "trunks and branches, so it falls by several dB where a slope has failed. The median HV of the images before the "
        f"event is compared with the images after it, cell by cell ({cfg.resolution_m:.0f} m). A possible scar is a "
        f"forested slope steeper than {cfg.min_slope_deg:g}° (Copernicus DEM) whose HV fell by at least "
        f"{cfg.drop_db:g} dB, more than its normal ups and downs (t score ≥ {cfg.z_min:g}), in patches of at least "
        f"{cfg.min_area_ha:g} ha. The same rule between images on the same side of the event, where no new landslide "
        "can appear, gives the false-alarm rate.</p><p><strong>Limits.</strong> Grass, shrub, crop and bare slopes are "
        "not checked: their radar signal changes with the seasons as much as a landslide would change it. Slopes "
        "facing the radar can be squeezed (layover) and slopes facing away hidden (shadow). Clearing or fire in a "
        "forest looks like a scar: compare with a recent camera image. Landslides narrower than about two cells are "
        "missed. Not a warning system: follow IMD, GSI "
        "(landslide early warning) and your state disaster management authority.</p>")
    refs = ["NISAR L2 GCOV data: NASA/ISRO, distributed by the Alaska Satellite Facility (ASF) DAAC."
            if not r.synthetic else "Synthetic demo data generated by OpenSAR Explorer (not real measurements).",
            html.escape(T.CITATION), html.escape(R.CITATIONS["hrsl"]),
            "Land cover: Zanaga, D. et al. (2022). ESA WorldCover 10 m 2021 v200. CC BY 4.0."]
    banner = ('<p class="banner"><strong>Synthetic demo data.</strong> Simulated forested hills built to show how the '
              "tool works; not real measurements of this location.</p>" if r.synthetic else "")
    sub = (f"Area {w:.3f}–{ea:.3f}°E, {s:.3f}–{n:.3f}°N · grid {cfg.resolution_m:.0f} m · NISAR L2 GCOV, "
           f"{len(r.before)} image(s) before and {len(r.after)} after {cfg.event_date}")
    return page("Landslides", f"Landslides: {cfg.name}", sub, tiles, landslide_summary(r), sections, method, refs,
                r.outputs, banner)


def quake_summary(r) -> list[tuple[str, str]]:
    st, ev = r.stats, r.event
    out: list[tuple[str, str]] = []
    if r.synthetic:
        out.append((INFO, "This is the synthetic demo: a made-up earthquake in made-up hills, written in the real NISAR "
                          "file formats."))
    out.append((INFO, f"**M{ev.magnitude:.1f} earthquake on {ev.time:%d %B %Y}** at {ev.lat:.3f} N, {ev.lon:.3f} E, "
                      f"{ev.depth_km:.0f} km deep{f' ({ev.place})' if ev.place else ''}."))
    if "los_toward_cm" in st:
        out.append((WARN if st["moved_5cm_km2"] > 0 else INFO,
                    f"**The ground moved up to {max(st['los_toward_cm'], -st['los_away_cm']):.1f} cm** along the radar's "
                    f"line of sight; {st['moved_5cm_km2']:,.1f} km² moved 5 cm or more."))
    else:
        out.append((INFO, "Ground movement: no NISAR interferogram spanning the earthquake was available."))
    if st.get("damage_ha"):
        who = f", where about {st['damage_people']:,.0f} people live" if st.get("damage_people") else ""
        out.append((WARN, f"**Possible damage in {st['damage_ha']:,.1f} ha of built-up land**{who}: places to check "
                          "first, not a damage survey."))
    elif r.damage is not None:
        out.append((GOOD, "No sign of damage in built-up land."))
    if r.ls is not None:
        out.extend(x for x in landslide_summary(r.ls)[:2] if not x[1].startswith("This is the synthetic demo"))
    out.append((INFO, "For official information follow the National Center for Seismology (NCS), NDMA and your state "
                      "disaster management authority."))
    return out


def quake_report(r) -> str:
    from . import terrain as T
    from .quake import CITATION_USGS

    e = html.escape
    cfg, st, ev = r.config, r.stats, r.event
    w, s, ea, n = cfg.get_aoi().bounds
    tiles = [(f"M{ev.magnitude:.1f}", f"{ev.time:%d %b %Y}")]
    if "los_toward_cm" in st:
        tiles.append((f"{max(st['los_toward_cm'], -st['los_away_cm']):.1f} cm", "Largest ground shift"))
    if r.damage is not None:
        tiles.append((f"{st.get('damage_ha', 0):,.1f} ha", "Possible damage"))
    if r.ls is not None:
        tiles.append((str(r.ls.stats.get("n_scars", 0)), "Possible landslides"))
    fig = r.figures
    sections = [("Ground movement", _block(fig, "motion", "Ground shift and coherence") + _notes_html(r, {"deformation"})),
                ("Possible damage", _block(fig, "damage", "Possible damage in built-up land", 720)
                 + _notes_html(r, {"damage"}))]
    if r.ls is not None:
        rows = "".join(f"<tr><td>{z.id}</td><td>{z.area_ha:,.1f}</td><td>{z.lat:.4f}, {z.lon:.4f}</td>"
                       f"<td>{z.slope_deg:.0f}°</td><td>{z.drop_db:.1f}</td><td>{z.people_near:,.0f}</td></tr>"
                       for z in r.ls.zones[:60])
        table = ('<div class="scroll"><table><thead><tr><th>#</th><th>Area (ha)</th><th>Lat, lon</th><th>Slope</th>'
                 f"<th>HV drop (dB)</th><th>People within 250 m</th></tr></thead><tbody>{rows}</tbody></table></div>"
                 if r.ls.zones else "<p>No landslide scars above the minimum size.</p>")
        sections.append(("Triggered landslides", _block(fig, "slides_maps", "Landslides") + _notes_html(r.ls, {"impact", "detect"})
                         + table))
        sections.append(("Data", _notes_html(r.ls, {"search", "load", "reference"}) + _notes_html(r, {"search"})))
    method = (
        "<p><strong>Ground movement.</strong> A NISAR interferogram (L2 GUNW) with one image before and one after the "
        "earthquake measures how far the ground moved toward or away from the satellite between them (L-band, 24 cm "
        "wavelength, so it keeps working over vegetation). Movement is shown relative to the outer part of the area. "
        "<strong>Possible damage.</strong> In built-up cells (ESA WorldCover) a change of at least "
        f"{cfg.damage_db:g} dB in HH backscatter across the earthquake (collapsed buildings lose the strong "
        "building-ground corner reflection), or a coherence drop of at least "
        f"{cfg.coherence_drop:g} where the town was stable before. <strong>Landslides.</strong> Forested slopes whose "
        "HV backscatter fell by several dB across the earthquake (see the landslide tool).</p><p><strong>Limits."
        "</strong> One viewing direction shows one component of the movement. The ionosphere can add smooth "
        "centimetre-scale ramps at L-band. A damage proxy is not a damage survey: construction and demolition also "
        "change the signal. Not an alert system: follow NCS, NDMA and your state disaster management authority.</p>")
    refs = ["NISAR L2 GCOV and GUNW data: NASA/ISRO, distributed by the Alaska Satellite Facility (ASF) DAAC."
            if not r.synthetic else "Synthetic demo data generated by OpenSAR Explorer (not real measurements).",
            html.escape(CITATION_USGS), html.escape(T.CITATION), html.escape(R.CITATIONS["hrsl"]),
            "Land cover: Zanaga, D. et al. (2022). ESA WorldCover 10 m 2021 v200. CC BY 4.0.",
            "Wells, D. L. & Coppersmith, K. J. (1994). New empirical relationships among magnitude, rupture length, "
            "rupture width, rupture area, and surface displacement. BSSA 84(4), 974-1002."]
    banner = ('<p class="banner"><strong>Synthetic demo data.</strong> A simulated earthquake built to show how the '
              "tool works; not real measurements of this location.</p>" if r.synthetic else "")
    sub = f"Area {w:.3f}–{ea:.3f}°E, {s:.3f}–{n:.3f}°N · grid {cfg.resolution_m:.0f} m · {e(ev.label())}"
    return page("Earthquakes", f"Earthquake: {cfg.name}", sub, tiles, quake_summary(r), sections, method, refs,
                r.outputs, banner)
