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


def plain_summary(r) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    st, dates = r.stats, r.dates
    if r.synthetic:
        out.append((INFO, "This is the synthetic demo: a made-up river floodplain written in the real NISAR file "
                          "format."))
    if st.get("flood_max_km2"):
        pk = r.by_date[r.peak_index]
        people = f", home to about **{pk['people']:,.0f} people**" if pk.get("people") is not None else ""
        out.append((WARN, f"**Largest flood on {dates[r.peak_index]}: {pk['flood_km2']:,.1f} km² of land under "
                          f"water**{people}."))
        extra = []
        if st.get("cropland_max_ha"):
            extra.append(f"{st['cropland_max_ha']:,.0f} ha of cropland")
        if st.get("built_max_ha"):
            extra.append(f"{st['built_max_ha']:,.0f} ha of built-up land")
        total = (f"Between {dates[0]} and {dates[-1]}, {st['flood_max_km2']:,.1f} km² was flooded at least once"
                 + (f" ({', '.join(extra)})" if extra else "") + ".")
        out.append((INFO, total))
        if r.zones:
            z = r.zones[0]
            who = f"{z.people:,.0f} people, " if z.people else ""
            out.append((INFO, f"Most affected place: around {z.lat:.4f} N, {z.lon:.4f} E ({who}{z.area_ha:,.0f} ha), "
                              f"under water from {z.first} to {z.last}, up to about {z.days:.0f} days."))
    else:
        out.append((GOOD, f"No flooding was found between {dates[0]} and {dates[-1]} beyond the normal rivers and "
                          "lakes."))
    if st.get("flooded_veg_max_km2"):
        out.append((INFO, f"NISAR also sees possible water under trees or tall crops on up to "
                          f"{st['flooded_veg_max_km2']:,.1f} km² (L-band radar can; most satellites cannot)."))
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
    if st.get("flood_max_km2") is not None:
        tiles.append((f"{st['flood_max_km2']:,.1f} km²", "Flooded at least once"))
    if st.get("peak_date"):
        tiles.append((st["peak_date"], "Largest flood"))
    if st.get("people_max") is not None:
        tiles.append((f"{st['people_max']:,.0f}", "People living in flooded land"))
    if st.get("cropland_max_ha") is not None:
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

    rows = "".join(
        f"<tr><td>{e(d['date'])}{' (driest)' if i == r.ref_index else ''}</td><td>{num(d['water_km2'], 1)}</td>"
        f"<td>{num(d['flood_km2'], 1)}</td><td>{num(d['people'])}</td><td>{num(d['cropland_ha'])}</td>"
        f"<td>{'' if r.levels is None else num(float(r.levels[i]), 1)}</td></tr>"
        for i, d in enumerate(r.by_date))
    by_date = ('<div class="scroll"><table><thead><tr><th>Image</th><th>Water (km²)</th><th>Flood (km²)</th>'
               "<th>People in flooded land</th><th>Cropland flooded (ha)</th><th>Water level (dB)</th></tr></thead>"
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
        "saw wet, on 70 % of the area (2 km blocks); the other 30 % checks it. A flood is water that is not there on "
        "the driest image of the period and is not permanent water. Under trees and tall crops, water makes L-band "
        "radar brighter instead (the wave bounces off the water and the stems); a rise of at least "
        f"{cfg.rise_db:g} dB on vegetated land is reported as possible flooded vegetation. People are counted from "
        "the HRSL map (where people lived, not who was there on the day); cropland and built-up land from ESA "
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
<p class="sub">Area {w:.3f}–{ea:.3f}°E, {s:.3f}–{n:.3f}°N · grid {cfg.resolution_m:.0f} m · NISAR L2 GCOV,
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
