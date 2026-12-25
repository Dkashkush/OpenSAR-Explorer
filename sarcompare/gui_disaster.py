# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Disasters page of the web app: floods (where land went under water, for how long, who lives there), landslides
(fresh scars on slopes after heavy rain) and earthquakes (how the ground moved, possible damage, triggered
landslides)."""

from __future__ import annotations

from datetime import date, timedelta

import streamlit as st

from sarcompare.gui import (ICON, ONLINE, check_area, check_form, choose_area, demo_button, download_grid,
                            friendly_error, results_title, session_id, show_map, show_notes, step, token_step)

STAGES = {"search": "Finding NISAR images", "load": "Reading the radar images",
          "reference": "Adding the water record, land cover and population", "water": "Mapping water on every image",
          "impact": "Finding floods and who they affect", "figures": "Drawing maps", "report": "Writing the report"}
GCOV_START = date(2026, 6, 1)
PASSES = {"All tracks (recommended)": (True, None), "One track only (quicker)": (False, None),
          "Tracks flying north (ascending)": (True, "ASCENDING"), "Tracks flying south (descending)": (True, "DESCENDING")}


def monsoon_start(day: date) -> date:
    """1 June of the latest monsoon on that day: until the end of May that is the one of the year before."""
    return max(GCOV_START, date(day.year - (day.month < 6), 6, 1))


def choose_flood_period(n: int):
    step(n, "When?", "Include the flood and some drier weeks after it: floods are found by comparing with the "
                     "driest image of the period.")
    today = date.today()
    start = monsoon_start(today)
    end = min(today, date(start.year + 1, 1, 31))  # some of the dry season to compare with, not the whole year
    monsoon = f"The {start.year} monsoon (June to {'now' if end == today else 'January'})"
    choice = st.radio("Flood period", [monsoon, "Last 2 months", "Choose dates"], horizontal=True,
                      label_visibility="collapsed", key="d_period")
    if choice == monsoon:
        return start, end
    if choice == "Last 2 months":
        return max(GCOV_START, today - timedelta(days=61)), today
    c1, c2 = st.columns(2)
    return (c1.date_input("From", GCOV_START, min_value=GCOV_START, key="d_from"),
            c2.date_input("To", today, min_value=GCOV_START, key="d_to"))


def flood_settings():
    with st.expander("⚙️ Advanced settings (most people can skip this)"):
        c1, c2, c3 = st.columns(3)
        res = c1.select_slider("Map cell size (m)", [20, 40, 80], value=20, key="d_res",
                               help="20 m shows channels from about 60 m width on. 40 and 80 m are quicker, but miss "
                                    "many narrow channels.")
        passes = c1.selectbox("Satellite passes", list(PASSES), key="d_dir",
                              help="NISAR comes back over the same track every 12 days. Neighbouring tracks see the same place "
                                   "on other days, so using them all is more likely to catch the peak of a flood.")
        top = 40 if ONLINE else 100
        dates = c2.slider("Images to use", 4, top, 40 if ONLINE else 60, key="d_dates",
                          help="In all, spread over the tracks and the period. More images catch short floods but take longer.")
        min_ha = c3.select_slider("Smallest flood zone (ha)", [1, 5, 10, 25, 50], value=5, key="d_minha")
    every, direction = PASSES[passes]
    return dict(res=float(res), all_tracks=every, direction=direction, dates=dates, min_ha=float(min_ha))


def _out() -> str:
    return f"outputs/{session_id()}" if ONLINE else "outputs"


def build_flood_config(bbox, period, token, adv):
    from sarcompare.disaster.pipeline import FloodConfig

    cfg = FloodConfig(name="my_flood_area", aoi=list(bbox), start=period[0], end=period[1], output_dir=_out(),
                      flight_direction=adv["direction"], all_tracks=adv["all_tracks"], max_dates=adv["dates"])
    cfg.earthdata_token = token or None  # per session; never os.environ
    cfg.resolution_m, cfg.min_zone_ha = adv["res"], adv["min_ha"]
    return cfg


def run_flood(cfg):
    from sarcompare.disaster.pipeline import FloodPipeline

    boxes = {}

    def on_event(ev):
        if ev.stage not in boxes:
            boxes[ev.stage] = st.status(STAGES.get(ev.stage, ev.stage), expanded=False)
        boxes[ev.stage].write(f"**{ev.message}**")
        show_notes(ev.notes, boxes[ev.stage])

    try:
        with st.spinner("Working… real data take a few minutes."):
            result = FloodPipeline(cfg, on_event).run()
            if not result.synthetic:  # the Demos page first compares the maps with what was hidden in them
                result.slim()
    except Exception as e:  # a friendly message instead of a traceback
        for b in boxes.values():
            b.update(state="error")
        st.error(friendly_error(e))
        return None
    for b in boxes.values():
        b.update(state="complete", expanded=False)
    return result


def show_flood_results(r):
    from sarcompare.disaster.report import ARROWS, plain_summary
    from sarcompare.disaster.webmap import flood_map

    results_title(r.synthetic)
    with st.container(border=True, key="in_short"):
        st.markdown("#### In short")
        for level, text in plain_summary(r):
            st.markdown(f"{ICON.get(level, 'ℹ️')} {text}")
    stt = r.stats
    m = st.columns(5 if r.clear else 3)
    if r.clear:
        peak = r.by_date[r.peak_index]
        day = r.dates[r.peak_index]

        def km2(v):
            return "n/a" if v is None else f"{v:,.0f} km²" if v >= 100 else f"{v:,.1f} km²"

        m[0].metric(f"Flood on {day.day} {day:%b}", km2(peak["flood_km2"]),
                    help=f"Land under water on {day}, the image with the most flooded land.")
        m[1].metric("People in or beside it", "n/a" if peak["people"] is None else f"{peak['people']:,.0f}",
                    help="From the HRSL population map: where people live, not who was there on the day.")
        m[2].metric("Cropland under it", km2(None if peak["cropland_ha"] is None else peak["cropland_ha"] / 100))
        m[3].metric("Flooded at least once", km2(stt["flood_max_km2"]), help="On any image of the period.")
    else:
        m[0].metric("Largest flood", "none clear", help="No image shows clearly more water on land than the app finds by "
                                                        "mistake on an ordinary day.")
        m[1].metric("Rice planting, not a flood", f"{stt['rice_km2']:,.0f} km²" if stt.get("rice_km2") else "none seen",
                    help=f"The most on one image, {stt['rice_date']}" if stt.get("rice_km2") else None)
    m[-1].metric("Water check", f"{stt['water_balanced_accuracy']:.0%}" if "water_balanced_accuracy" in stt else "n/a",
                 help="How well known water and dry land are told apart, on parts of the area not used for training.")
    with st.container(border=True, key="panel_flood_map"):
        st.markdown("#### Map")
        st.caption("Dark navy = normal rivers and lakes; blue = flooded land (darker = longer); yellow = rice fields being "
                   "planted, not counted as flood; teal = possible water under plants, a weak sign. Click a zone for details.")
        show_map(r.web_map or flood_map(r).get_root().render())  # built by the app; values in it are escaped
    if r.zones:
        with st.expander(f"{'Flood zones' if r.clear else 'Patches that looked flooded, many probably by mistake'} "
                         f"({len(r.zones)}), most people first", expanded=r.clear):
            st.dataframe([{"Zone": z.id, "Area (ha)": round(z.area_ha), "Latitude": round(z.lat, 4),
                           "Longitude": round(z.lon, 4), "Under water": f"{z.first} → {z.last}",
                           "Days": round(z.days), "People": round(z.people), "Cropland (ha)": round(z.cropland_ha),
                           "Usually floods": f"{z.share_seasonal:.0%}"} for z in r.zones[:200]],
                         hide_index=True, width="stretch")
    st.markdown('<div class="section"><h2>More detail</h2></div>', unsafe_allow_html=True)
    tabs = st.tabs(["⬇️ Download", "Maps", "Image by image", "Water check", "Data used", "All notes"])
    fig = r.figures
    with tabs[1]:
        if "maps" in fig:
            st.image(fig["maps"]["light"], width="stretch")
            st.caption("Left: the driest image. Middle: the image with the most flooded land; the paler blue is shallow or "
                       "patchy water, and yellow is rice fields being planted. Right: land flooded at least once, by how "
                       "long it stayed under water.")
    with tabs[2]:
        if "timeline" in fig:
            st.image(fig["timeline"]["light"], width="stretch")
        driest = {(t.number, t.driest) for t in r.tracks}
        st.dataframe([{"Image": d["date"] + (" (driest)" if (d["track"], r.dates[i]) in driest else ""),
                       "Track": f"{d['track'] or ''} {ARROWS.get(d['direction'] or '', '')}".strip(),
                       "Water (km²)": round(d["water_km2"], 1),
                       "Flood (km²)": round(d["flood_km2"], 1),
                       "of it open water (km²)": None if d["open_km2"] is None else round(d["open_km2"], 1),
                       "Rice planting (km²)": None if d["rice_km2"] is None else round(d["rice_km2"], 1),
                       "Possible water under plants (km²)": None if d["flooded_veg_km2"] is None
                       else round(d["flooded_veg_km2"], 1),
                       "People": None if d["people"] is None else round(d["people"]),
                       "Cropland (ha)": None if d["cropland_ha"] is None else round(d["cropland_ha"])}
                      for i, d in enumerate(r.by_date)], hide_index=True, width="stretch")
        if len(r.tracks) > 1:
            st.caption("↑ flying north, ↓ flying south. Each track is compared with its own driest image, because backscatter "
                       "changes with the viewing angle.")
        st.caption("The thin line on the largest flood shows its size if the water level were 0.5 dB lower or higher. Rice "
                   "planting and possible water under plants are not counted as flood. Where the rice number is missing, the "
                   "image is too recent: the young crop shows about five weeks later.")
    with tabs[3]:
        if "check" in fig:
            st.image(fig["check"]["light"], width="stretch")
        show_notes([n for n in r.notes if n.stage == "water"])
    with tabs[4]:
        st.dataframe([{"Date": str(s.date), "Track": s.track, "Pass": s.direction, "Frame": s.frame,
                       "Valid": f"{s.valid_fraction:.0%}"} for s in r.scenes], hide_index=True, width="stretch")
        show_notes([n for n in r.notes if n.stage in ("search", "load", "reference")])
    with tabs[5]:
        for stage, title in STAGES.items():
            notes = [n for n in r.notes if n.stage == stage]
            if notes:
                st.markdown(f"#### {title}")
                show_notes(notes)
    with tabs[0]:
        from pathlib import Path

        rep = Path(r.outputs.get("report", ""))
        if rep.is_file():
            st.download_button("⬇️ Download the full report (HTML, opens in any browser)", rep.read_bytes(),
                               file_name=rep.name, type="primary", key="d_dl_report")
        st.markdown("**Maps for GIS software (QGIS, ArcGIS), the zones (CSV, GeoJSON) and the numbers (CSV, JSON)**")
        download_grid({k: v for k, v in r.outputs.items() if k != "report"}, "d_dl")


def page_flood():
    from sarcompare.disaster.webmap import FLOOD_PLACES

    demo_button("flood")
    with st.container(border=True, key="step_d_area"):
        bbox = choose_area(FLOOD_PLACES, ns="d_", hint="Pick an example floodplain, or search a place and draw a box "
                                                       "over it. 100-1,500 km² works best.")
    with st.container(border=True, key="step_d_period"):
        period = choose_flood_period(2)
    with st.container(border=True, key="step_d_token"):
        token = token_step(3)
    adv = flood_settings()
    with st.container(border=True, key="step_d_run"):
        step(4, "Run", "This usually takes 3-8 minutes.")
        if st.button("▶ Map floods", type="primary", key="d_run"):
            problem = check_form(bbox, token, 3, period)
            if problem:
                st.warning(problem)
            else:
                try:
                    cfg = build_flood_config(bbox, period, token, adv)
                    check_area(cfg)
                except ValueError as e:
                    st.warning(str(e))
                else:
                    result = run_flood(cfg)
                    if result is not None:
                        st.session_state["flood_result"] = result
    if st.session_state.get("flood_result") is not None:
        show_flood_results(st.session_state["flood_result"])


# ====================================================================== shared
HAZARDS = {"🌊 Floods": "flood", "⛰️ Landslides": "landslide", "🌍 Earthquakes": "quake"}
LS_STAGES = {"search": "Finding NISAR images before and after", "load": "Reading the radar images",
             "reference": "Adding elevation, slope, land cover and population", "detect": "Comparing the slopes",
             "impact": "Finding scars and who lives near them", "figures": "Drawing maps", "report": "Writing the report"}
EQ_STAGES = {"event": "The earthquake", "search": "Finding NISAR images before and after",
             "load": "Reading the radar images", "reference": "Adding elevation, land cover and population",
             "slides": "Looking for triggered landslides", "deformation": "Measuring how the ground moved",
             "damage": "Looking for signs of damage", "figures": "Drawing maps", "report": "Writing the report"}


def _run(make, stages: dict):
    boxes = {}

    def on_event(ev):
        if ev.stage not in boxes:
            boxes[ev.stage] = st.status(stages.get(ev.stage, ev.stage), expanded=False)
        boxes[ev.stage].write(f"**{ev.message}**")
        show_notes(ev.notes, boxes[ev.stage])

    try:
        with st.spinner("Working… real data take a few minutes."):
            result = make(on_event).run()
    except Exception as e:  # a friendly message instead of a traceback
        for b in boxes.values():
            b.update(state="error")
        st.error(friendly_error(e))
        return None
    for b in boxes.values():
        b.update(state="complete", expanded=False)
    return result


def _in_short(items):
    with st.container(border=True, key="in_short"):
        st.markdown("#### In short")
        for level, text in items:
            st.markdown(f"{ICON.get(level, 'ℹ️')} {text}")


def _downloads(r, key: str):
    from pathlib import Path

    rep = Path(r.outputs.get("report", ""))
    if rep.is_file():
        st.download_button("⬇️ Download the full report (HTML, opens in any browser)", rep.read_bytes(),
                           file_name=rep.name, type="primary", key=f"{key}_report")
    st.markdown("**Maps for GIS software (QGIS, ArcGIS), the scars (GeoJSON) and the numbers (JSON)**")
    download_grid({k: v for k, v in r.outputs.items() if k != "report"}, key)


def _scar_table(zones):
    st.dataframe([{"Scar": z.id, "Label": z.label, "Area (ha)": round(z.area_ha, 1), "Latitude": round(z.lat, 4),
                   "Longitude": round(z.lon, 4), "Slope (°)": round(z.slope_deg), "Height (m)": round(z.elevation_m),
                   "HV drop (dB)": round(z.drop_db, 1), "People within 250 m": round(z.people_near)}
                  for z in zones[:300]], hide_index=True, width="stretch")


# ====================================================================== landslides
def landslide_settings():
    with st.expander("⚙️ Advanced settings (most people can skip this)"):
        c1, c2, c3 = st.columns(3)
        res = c1.select_slider("Map cell size (m)", [20, 40], value=40, key="l_res",
                               help="40 m keeps radar speckle low; 20 m shows smaller slides but more false alarms.")
        slope = c1.slider("Slopes steeper than (°)", 10, 30, 15, key="l_slope")
        drop = c2.select_slider("Vegetation signal drop (dB)", [2.0, 3.0, 4.0, 5.0], value=3.0, key="l_drop",
                                help="How much NISAR's HV signal must fall. Larger = fewer, surer scars.")
        n = c2.slider("Images on each side", 1, 4, 3, key="l_n", help="More images average out radar speckle.")
        min_ha = c3.select_slider("Smallest scar (ha)", [0.5, 1.0, 2.0, 5.0], value=1.0, key="l_minha")
        direction = c3.selectbox("Satellite pass", ["Any", "ASCENDING", "DESCENDING"], key="l_dir")
    return dict(res=float(res), slope=float(slope), drop=float(drop), n=n, min_ha=float(min_ha),
                direction=None if direction == "Any" else direction)


def choose_landslide_event(n: int):
    step(n, "When?", "Landslides are found by comparing NISAR images before and after a heavy-rain day (or a whole "
                     "monsoon).")
    today = date.today()
    start = monsoon_start(today - timedelta(days=60))  # a new monsoon needs some weeks before there is anything to compare
    choice = st.radio("Event", ["A heavy-rain day", f"The whole {start.year} monsoon (June to mid-November)"],
                      horizontal=True, label_visibility="collapsed", key="l_when")
    first = GCOV_START + timedelta(days=13)
    if choice == "A heavy-rain day":
        default = max(first, min(today - timedelta(days=30), date(start.year, 8, 1)))
        day = st.date_input("Day of the heavy rain (or cloudburst)", default, min_value=first, max_value=today,
                            key="l_day")
        return dict(event_date=day, before_days=60, after_days=75, after_pick="nearest")
    return dict(event_date=start + timedelta(days=20), before_days=30, after_days=max(30, (today - start).days),
                after_pick="latest")


def build_landslide_config(bbox, when, token, adv):
    from sarcompare.disaster.landslide import LandslideConfig

    cfg = LandslideConfig(name="my_landslide_area", aoi=list(bbox), output_dir=_out(),
                          flight_direction=adv["direction"], **when)
    cfg.earthdata_token = token or None  # per session; never os.environ
    cfg.resolution_m = adv["res"]
    cfg.max_before = cfg.max_after = adv["n"]
    cfg.min_slope_deg, cfg.drop_db, cfg.min_area_ha = adv["slope"], adv["drop"], adv["min_ha"]
    return cfg


def show_landslide_results(r):
    from sarcompare.disaster.report import landslide_summary
    from sarcompare.disaster.webmap import landslide_map

    results_title(r.synthetic)
    _in_short(landslide_summary(r))
    stt = r.stats
    m = st.columns(4)
    m[0].metric("Possible scars", f"{stt.get('n_scars', 0)}", help=f"{stt.get('n_clear', 0)} clear (a large drop)")
    m[1].metric("Scar area", f"{stt.get('scar_ha', 0):,.1f} ha")
    m[2].metric("People within 250 m", f"{stt['people_near']:,.0f}" if stt.get("people_near") is not None else "n/a")
    ratio = stt.get("signal_ratio")
    m[3].metric("Signal vs noise", f"{ratio:.1f}×" if ratio not in (None, float("inf")) else "n/a",
                help="How much more slope changed across the event than between images with no event in between.")
    with st.container(border=True, key="panel_ls_map"):
        st.markdown("#### Map")
        st.caption("Red = possible landslide scar (click for details). Layers: the slopes checked, and how much the "
                   "forest signal fell.")
        show_map(landslide_map(r).get_root().render())  # built by the app; values in it are escaped
    if r.zones:
        with st.expander(f"Scars ({len(r.zones)}), largest first", expanded=True):
            _scar_table(r.zones)
    st.markdown('<div class="section"><h2>More detail</h2></div>', unsafe_allow_html=True)
    tabs = st.tabs(["⬇️ Download", "Maps", "How sure", "Data used", "All notes"])
    fig = r.figures
    with tabs[1]:
        if "maps" in fig:
            st.image(fig["maps"]["light"], width="stretch")
            st.caption("Left and middle: NISAR's HV signal (bright = forest) before and after. Right: possible "
                       "scars on the forested slopes that were checked.")
    with tabs[2]:
        if "check" in fig:
            st.image(fig["check"]["light"], width="stretch")
        show_notes([n for n in r.notes if n.stage == "detect"])
    with tabs[3]:
        st.dataframe([{"Date": str(s.date), "Side": "before" if k in r.before else "after", "Track": s.track,
                       "Pass": s.direction, "Frame": s.frame, "Valid": f"{s.valid_fraction:.0%}"}
                      for k, s in enumerate(r.scenes)], hide_index=True, width="stretch")
        show_notes([n for n in r.notes if n.stage in ("search", "load", "reference")])
    with tabs[4]:
        for stage, title in LS_STAGES.items():
            notes = [n for n in r.notes if n.stage == stage]
            if notes:
                st.markdown(f"#### {title}")
                show_notes(notes)
    with tabs[0]:
        _downloads(r, "l_dl")


def page_landslide():
    from sarcompare.disaster.landslide import LandslidePipeline
    from sarcompare.disaster.webmap import LANDSLIDE_PLACES

    demo_button("landslide")
    with st.container(border=True, key="step_l_area"):
        bbox = choose_area(LANDSLIDE_PLACES, ns="l_", hint="Pick a hill area, or search a place and draw a box. "
                                                           "50-800 km² works best.")
    with st.container(border=True, key="step_l_when"):
        when = choose_landslide_event(2)
    with st.container(border=True, key="step_l_token"):
        token = token_step(3)
    adv = landslide_settings()
    with st.container(border=True, key="step_l_run"):
        step(4, "Run", "This usually takes 3-8 minutes.")
        if st.button("▶ Find landslides", type="primary", key="l_run"):
            problem = check_form(bbox, token, 3)
            if problem:
                st.warning(problem)
            else:
                try:
                    cfg = build_landslide_config(bbox, when, token, adv)
                    check_area(cfg)
                except ValueError as e:
                    st.warning(str(e))
                else:
                    result = _run(lambda cb: LandslidePipeline(cfg, cb), LS_STAGES)
                    if result is not None:
                        st.session_state["ls_result"] = result
    if st.session_state.get("ls_result") is not None:
        show_landslide_results(st.session_state["ls_result"])


# ====================================================================== earthquakes
@st.cache_data(ttl=3600, show_spinner=False)
def recent_quakes(min_mag: float) -> list[dict]:
    from sarcompare.disaster.quake import INDIA_REGION, usgs_events

    return [e.to_dict() for e in usgs_events(INDIA_REGION, GCOV_START, None, min_mag, limit=80)]


def choose_quake(n: int):
    from sarcompare.disaster.quake import QuakeEvent

    step(n, "Which earthquake?", "Pick one from the USGS catalogue (in and around India, since NISAR images began), "
                                 "or type one in.")
    how = st.radio("Source", ["Recent earthquakes (USGS)", "Type one in"], horizontal=True,
                   label_visibility="collapsed", key="q_how")
    if how.startswith("Recent"):
        mag = st.select_slider("Smallest magnitude", [4.5, 5.0, 5.5, 6.0], value=5.0, key="q_minmag")
        try:
            events = [QuakeEvent.from_dict(d) for d in recent_quakes(mag)]
        except Exception as e:  # catalogue unreachable: offer the manual entry
            st.warning(f"The USGS catalogue could not be reached ({str(e)[:120]}). Type the earthquake in instead.")
            events = []
        if events:
            pick = st.selectbox("Earthquake", range(len(events)), format_func=lambda i: events[i].label(),
                                key="q_pick")
            ev = events[pick]
            if ev.url:
                st.caption(f"[USGS event page]({ev.url}) · depth {ev.depth_km:.0f} km")
            return ev
        if how.startswith("Recent") and not events:
            st.info("No earthquake of that size in the region since June 2026. Lower the magnitude, or type one in.")
            return None
    c1, c2, c3, c4 = st.columns(4)
    lat = c1.number_input("Latitude", -90.0, 90.0, 27.70, format="%.3f", key="q_lat")
    lon = c2.number_input("Longitude", -180.0, 180.0, 85.30, format="%.3f", key="q_lon")
    day = c3.date_input("Date", date.today() - timedelta(days=20), key="q_day")
    mag = c4.number_input("Magnitude", 3.0, 9.5, 6.0, step=0.1, key="q_mag")
    return QuakeEvent.from_dict({"time": day.isoformat(), "lat": lat, "lon": lon, "magnitude": mag})


def build_quake_config(ev, token, adv):
    from sarcompare.disaster.quake import QuakeConfig, area_around

    cfg = QuakeConfig(event=ev, aoi=area_around(ev, max_half_km=adv["half_km"]), name="my_earthquake",
                      output_dir=_out(), resolution_m=adv["res"])
    cfg.earthdata_token = token or None  # per session; never os.environ
    return cfg


def show_quake_results(r):
    from sarcompare.disaster.report import quake_summary
    from sarcompare.disaster.webmap import quake_map

    results_title(r.synthetic)
    _in_short(quake_summary(r))
    stt = r.stats
    m = st.columns(4)
    m[0].metric("Earthquake", f"M{r.event.magnitude:.1f}", help=r.event.label())
    shift = max(stt["los_toward_cm"], -stt["los_away_cm"]) if "los_toward_cm" in stt else None
    m[1].metric("Largest ground shift", f"{shift:.1f} cm" if shift is not None else "n/a",
                help="Along the radar's line of sight, relative to the edges of the area.")
    m[2].metric("Possible damage", f"{stt.get('damage_ha', 0):,.1f} ha" if r.damage is not None else "n/a",
                help="Built-up land whose radar signal changed across the earthquake: places to check first.")
    m[3].metric("Possible landslides", f"{r.ls.stats.get('n_scars', 0)}" if r.ls is not None else "n/a")
    with st.container(border=True, key="panel_eq_map"):
        st.markdown("#### Map")
        st.caption("Star = epicentre. Red/blue = ground moved toward/away from the satellite; purple = possible "
                   "damage; red outlines = possible landslides.")
        show_map(quake_map(r).get_root().render())  # built by the app; values in it are escaped
    st.markdown('<div class="section"><h2>More detail</h2></div>', unsafe_allow_html=True)
    tabs = st.tabs(["⬇️ Download", "Ground movement", "Damage", "Landslides", "All notes"])
    fig = r.figures
    with tabs[1]:
        if "motion" in fig:
            st.image(fig["motion"]["light"], width="stretch")
        show_notes([n for n in r.notes if n.stage == "deformation"])
    with tabs[2]:
        if "damage" in fig:
            st.image(fig["damage"]["light"], width="stretch")
        show_notes([n for n in r.notes if n.stage == "damage"])
    with tabs[3]:
        if "slides_maps" in fig:
            st.image(fig["slides_maps"]["light"], width="stretch")
        if r.ls is not None:
            show_notes([n for n in r.ls.notes if n.stage in ("detect", "impact")])
            if r.ls.zones:
                _scar_table(r.ls.zones)
    with tabs[4]:
        notes = r.notes + (r.ls.notes if r.ls is not None else [])
        for stage, title in EQ_STAGES.items():
            sel = [n for n in notes if n.stage == stage or (stage == "slides" and n.stage in ("detect", "impact"))]
            if sel:
                st.markdown(f"#### {title}")
                show_notes(sel)
    with tabs[0]:
        _downloads(r, "q_dl")


def page_quake():
    from sarcompare.disaster.quake import QuakePipeline

    demo_button("quake")
    with st.container(border=True, key="step_q_event"):
        ev = choose_quake(1)
    with st.container(border=True, key="step_q_token"):
        token = token_step(2)
    with st.expander("⚙️ Advanced settings (most people can skip this)"):
        c1, c2 = st.columns(2)
        res = float(c1.select_slider("Map cell size (m)", [40, 80], value=40, key="q_res"))
        top = 24 if ONLINE else 40
        half = float(c2.slider("Largest distance from the epicentre (km)", 10, top, min(24, top), key="q_half",
                               help="The area is sized from the magnitude, up to this."))
    with st.container(border=True, key="step_q_run"):
        step(3, "Run", "This usually takes 3-10 minutes.")
        if st.button("▶ Analyse the earthquake", type="primary", key="q_run"):
            if ev is None:
                st.warning("Please choose an earthquake first (step 1).")
            elif ONLINE and not token:
                st.warning("Please paste your free NASA Earthdata token (step 2).")
            else:
                try:
                    cfg = build_quake_config(ev, token, {"res": res, "half_km": half})
                except ValueError as e:
                    st.warning(str(e))
                else:
                    result = _run(lambda cb: QuakePipeline(cfg, cb), EQ_STAGES)
                    if result is not None:
                        st.session_state["eq_result"] = result
    if st.session_state.get("eq_result") is not None:
        show_quake_results(st.session_state["eq_result"])


# ====================================================================== the page
def page_disaster():
    if "d_hazard" not in st.session_state:  # a link can open one of the three: /disasters?hazard=landslide
        asked = st.query_params.get("hazard", "flood").replace("earthquake", "quake")
        st.session_state["d_hazard"] = next((name for name, key in HAZARDS.items() if key == asked), list(HAZARDS)[0])
    with st.container(border=True, key="step_d_hazard"):
        st.markdown("#### Which hazard?")
        hazard = st.radio("Hazard", list(HAZARDS), horizontal=True, label_visibility="collapsed", key="d_hazard",
                          captions=["Where land went under water, for how long, and who lives there",
                                    "Fresh scars on forested slopes after heavy rain",
                                    "How the ground moved, possible damage, triggered landslides"])
    {"flood": page_flood, "landslide": page_landslide, "quake": page_quake}[HAZARDS[hazard]]()
