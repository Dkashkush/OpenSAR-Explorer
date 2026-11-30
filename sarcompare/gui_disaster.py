# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Disasters page of the web app: floods (where land went under water, for how long, who lives there), landslides
(fresh scars on slopes after heavy rain) and earthquakes (how the ground moved, possible damage, triggered
landslides)."""

from __future__ import annotations

from datetime import date, timedelta

import streamlit as st

from sarcompare.gui import (ICON, MAX_AOI_KM2, MODE_DEMO, MODE_REAL, ONLINE, choose_area, download_grid,
                            friendly_error, results_title, session_id, show_map, show_notes, step, token_step)

STAGES = {"search": "Finding NISAR images", "load": "Reading the radar images",
          "reference": "Adding the water record, land cover and population", "water": "Mapping water on every image",
          "impact": "Finding floods and who they affect", "figures": "Drawing maps", "report": "Writing the report"}
GCOV_START = date(2026, 6, 1)


def choose_flood_period(n: int):
    step(n, "When?", "Include the flood and some drier weeks after it: floods are found by comparing with the "
                     "driest image of the period.")
    today = date.today()
    choice = st.radio("Flood period", ["This year's monsoon (June to now)", "Last 2 months", "Choose dates"],
                      horizontal=True, label_visibility="collapsed", key="d_period")
    if choice.startswith("This year"):
        return GCOV_START, today
    if choice == "Last 2 months":
        return max(GCOV_START, today - timedelta(days=61)), today
    c1, c2 = st.columns(2)
    return (c1.date_input("From", GCOV_START, min_value=GCOV_START, key="d_from"),
            c2.date_input("To", today, min_value=GCOV_START, key="d_to"))


def flood_settings():
    with st.expander("⚙️ Advanced settings (most people can skip this)"):
        c1, c2, c3 = st.columns(3)
        res = c1.select_slider("Map cell size (m)", [20, 40, 80], value=40, key="d_res",
                               help="40 m shows village-scale flooding and keeps radar speckle low.")
        direction = c1.selectbox("Satellite pass", ["Any", "ASCENDING", "DESCENDING"], key="d_dir")
        top = 10 if ONLINE else 24
        dates = c2.slider("Images to use", 3, top, min(10, top), key="d_dates",
                          help="Spread over the period. More images catch short floods but take longer.")
        min_ha = c3.select_slider("Smallest flood zone (ha)", [1, 5, 10, 25, 50], value=5, key="d_minha")
    return dict(res=float(res), direction=None if direction == "Any" else direction, dates=dates,
                min_ha=float(min_ha))


def build_flood_config(mode, bbox, period, token, adv):
    from sarcompare.disaster.demo import flood_demo_config
    from sarcompare.disaster.pipeline import FloodConfig

    out = f"outputs/{session_id()}" if ONLINE else "outputs"
    if mode == MODE_DEMO:
        cfg = flood_demo_config(output_dir=out)
    else:
        cfg = FloodConfig(name="my_flood_area", aoi=list(bbox), start=period[0], end=period[1], output_dir=out,
                          flight_direction=adv["direction"], max_dates=adv["dates"])
        cfg.earthdata_token = token or None  # per session; never os.environ
        cfg.resolution_m = adv["res"]
    cfg.min_zone_ha = adv["min_ha"]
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
    except Exception as e:  # a friendly message instead of a traceback
        for b in boxes.values():
            b.update(state="error")
        st.error(friendly_error(e))
        return None
    for b in boxes.values():
        b.update(state="complete", expanded=False)
    return result


def show_flood_results(r):
    from sarcompare.disaster.report import plain_summary
    from sarcompare.disaster.webmap import flood_map

    results_title(r.synthetic)
    with st.container(border=True, key="in_short"):
        st.markdown("#### In short")
        for level, text in plain_summary(r):
            st.markdown(f"{ICON.get(level, 'ℹ️')} {text}")
    stt = r.stats
    m = st.columns(5)
    m[0].metric("Flooded at least once", f"{stt.get('flood_max_km2', 0):,.1f} km²")
    peak = r.dates[r.peak_index] if r.peak_index is not None and stt.get("flood_max_km2") else None
    m[1].metric(f"Largest flood ({peak:%Y})" if peak else "Largest flood", f"{peak:%d %b}" if peak else "none",
                help=f"Image with the most flooded land: {peak}" if peak else None)
    m[2].metric("People living there", f"{stt['people_max']:,.0f}" if stt.get("people_max") is not None else "n/a",
                help="From the HRSL population map: where people live, not who was there on the day.")
    m[3].metric("Cropland flooded", f"{stt['cropland_max_ha']:,.0f} ha" if stt.get("cropland_max_ha") is not None
                else "n/a")
    m[4].metric("Water check", f"{stt['water_balanced_accuracy']:.0%}" if "water_balanced_accuracy" in stt else "n/a",
                help="How well known water and dry land are told apart, on parts of the area not used for training.")
    with st.container(border=True, key="panel_flood_map"):
        st.markdown("#### Map")
        st.caption("Dark navy = normal rivers and lakes; blue = flooded land (darker = longer); teal = possible water "
                   "under vegetation. Click a zone for details.")
        show_map(flood_map(r).get_root().render())  # built by the app; values in it are escaped
    if r.zones:
        with st.expander(f"Flood zones ({len(r.zones)}), most people first", expanded=True):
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
            st.caption("Left: the driest image. Middle: the largest flood. Right: land flooded at least once, by how "
                       "long it stayed under water.")
    with tabs[2]:
        if "timeline" in fig:
            st.image(fig["timeline"]["light"], width="stretch")
        st.dataframe([{"Image": d["date"] + (" (driest)" if i == r.ref_index else ""), "Water (km²)": round(d["water_km2"], 1),
                       "Flood (km²)": round(d["flood_km2"], 1),
                       "People": None if d["people"] is None else round(d["people"]),
                       "Cropland (ha)": None if d["cropland_ha"] is None else round(d["cropland_ha"])}
                      for i, d in enumerate(r.by_date)], hide_index=True, width="stretch")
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

    with st.container(border=True, key="step_d_mode"):
        step(1, "What would you like to do?")
        modes = [MODE_DEMO, MODE_REAL]
        captions = ["No account needed. A made-up river floodplain, in the real NISAR format, shows how it works.",
                    "Maps a real flood (free NASA account)."]
        mode = st.radio("Disaster mode", modes, captions=captions, horizontal=True, label_visibility="collapsed",
                        key="d_mode")
        if mode == MODE_DEMO:
            st.info("**Demo:** a made-up river in eastern India: the monsoon flood rises in mid-July, reaches two "
                    "villages and the riverside forest, and is gone by the end of August. Just press **Run** below.")
    bbox, period, token = None, (None, None), None
    if mode == MODE_DEMO:
        n_next = 2
    else:
        with st.container(border=True, key="step_d_area"):
            bbox = choose_area(FLOOD_PLACES, ns="d_", step_no=2,
                               hint="Pick an example floodplain, or search a place and draw a box over it. "
                                    "100-1,500 km² works best.")
        with st.container(border=True, key="step_d_period"):
            period = choose_flood_period(3)
        with st.container(border=True, key="step_d_token"):
            token = token_step(4)
        n_next = 5
    adv = flood_settings()
    with st.container(border=True, key="step_d_run"):
        step(n_next, "Run", "The demo takes under a minute; a real flood 3-8 minutes.")
        if st.button("▶ Map floods", type="primary", key="d_run"):
            problem = None
            if mode == MODE_REAL and not bbox:
                problem = "Please choose an area first (step 2)."
            elif mode == MODE_REAL and ONLINE and not token:
                problem = "Please paste your free NASA Earthdata token (step 4)."
            elif mode == MODE_REAL and period[0] and period[1] and period[0] >= period[1]:
                problem = "The start date must be before the end date."
            if problem:
                st.warning(problem)
            else:
                try:
                    cfg = build_flood_config(mode, bbox, period, token, adv)
                    if ONLINE and mode == MODE_REAL and cfg.get_aoi().area_km2() > MAX_AOI_KM2:
                        raise ValueError(f"The online version handles areas up to {MAX_AOI_KM2:,.0f} km². "
                                         "Draw a smaller box, or run the app on your own computer.")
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


def _check_real(mode, bbox, token):
    if mode == MODE_REAL and not bbox:
        return "Please choose an area first (step 2)."
    if mode == MODE_REAL and ONLINE and not token:
        return "Please paste your free NASA Earthdata token."
    return None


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
    choice = st.radio("Event", ["A heavy-rain day", "The whole monsoon so far"], horizontal=True,
                      label_visibility="collapsed", key="l_when")
    first = GCOV_START + timedelta(days=13)
    if choice == "A heavy-rain day":
        default = max(first, min(today - timedelta(days=30), date(2026, 8, 1)))
        day = st.date_input("Day of the heavy rain (or cloudburst)", default, min_value=first, max_value=today,
                            key="l_day")
        return dict(event_date=day, before_days=60, after_days=75, after_pick="nearest")
    return dict(event_date=GCOV_START + timedelta(days=20), before_days=30,
                after_days=max(30, (today - GCOV_START).days), after_pick="latest")


def build_landslide_config(mode, bbox, when, token, adv):
    from sarcompare.disaster.demo import landslide_demo_config
    from sarcompare.disaster.landslide import LandslideConfig

    out = f"outputs/{session_id()}" if ONLINE else "outputs"
    if mode == MODE_DEMO:
        cfg = landslide_demo_config(output_dir=out)
    else:
        cfg = LandslideConfig(name="my_landslide_area", aoi=list(bbox), output_dir=out,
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
                   "vegetation signal fell.")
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
            st.caption("Left and middle: NISAR's HV signal (bright = vegetation) before and after. Right: possible "
                       "scars on the vegetated slopes that were checked.")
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

    with st.container(border=True, key="step_l_mode"):
        step(1, "What would you like to do?")
        mode = st.radio("Landslide mode", [MODE_DEMO, MODE_REAL], horizontal=True, label_visibility="collapsed",
                        captions=["No account needed. Made-up forested hills, in the real NISAR format.",
                                  "Checks real slopes after heavy rain (free NASA account)."], key="l_mode")
        if mode == MODE_DEMO:
            st.info("**Demo:** forested hills in the Western Ghats style. After a cloudburst on 30 July three slopes "
                    "fail, one as a 2 km debris flow. Before it, a patch of forest is cut and valley fields are "
                    "harvested: changes the checks must not mistake for landslides. Just press **Run** below.")
    bbox, when, token = None, {}, None
    if mode == MODE_DEMO:
        n_next = 2
    else:
        with st.container(border=True, key="step_l_area"):
            bbox = choose_area(LANDSLIDE_PLACES, ns="l_", step_no=2,
                               hint="Pick a hill area, or search a place and draw a box. 50-800 km² works best.")
        with st.container(border=True, key="step_l_when"):
            when = choose_landslide_event(3)
        with st.container(border=True, key="step_l_token"):
            token = token_step(4)
        n_next = 5
    adv = landslide_settings()
    with st.container(border=True, key="step_l_run"):
        step(n_next, "Run", "The demo takes under a minute; a real area 3-8 minutes.")
        if st.button("▶ Find landslides", type="primary", key="l_run"):
            problem = _check_real(mode, bbox, token)
            if problem:
                st.warning(problem)
            else:
                try:
                    cfg = build_landslide_config(mode, bbox, when, token, adv)
                    if ONLINE and mode == MODE_REAL and cfg.get_aoi().area_km2() > MAX_AOI_KM2:
                        raise ValueError(f"The online version handles areas up to {MAX_AOI_KM2:,.0f} km². "
                                         "Draw a smaller box, or run the app on your own computer.")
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


def build_quake_config(mode, ev, token, adv):
    from sarcompare.disaster.demo import quake_demo_config
    from sarcompare.disaster.quake import QuakeConfig, area_around

    out = f"outputs/{session_id()}" if ONLINE else "outputs"
    if mode == MODE_DEMO:
        return quake_demo_config(output_dir=out)
    cfg = QuakeConfig(event=ev, aoi=area_around(ev, max_half_km=adv["half_km"]), name="my_earthquake",
                      output_dir=out, resolution_m=adv["res"])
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

    with st.container(border=True, key="step_q_mode"):
        step(1, "What would you like to do?")
        mode = st.radio("Earthquake mode", [MODE_DEMO, MODE_REAL], horizontal=True, label_visibility="collapsed",
                        captions=["No account needed. A made-up M6.4 earthquake in made-up hills.",
                                  "A real earthquake from the USGS catalogue (free NASA account)."], key="q_mode")
        if mode == MODE_DEMO:
            st.info("**Demo:** an M6.4 thrust earthquake on 30 July lifts the hills by up to 18 cm, part of one "
                    "village collapses and three slopes fail. Just press **Run** below.")
    ev, token = None, None
    adv = {"res": 40.0, "half_km": 24.0 if ONLINE else 30.0}
    if mode == MODE_DEMO:
        n_next = 2
    else:
        with st.container(border=True, key="step_q_event"):
            ev = choose_quake(2)
        with st.container(border=True, key="step_q_token"):
            token = token_step(3)
        n_next = 4
        with st.expander("⚙️ Advanced settings (most people can skip this)"):
            c1, c2 = st.columns(2)
            adv["res"] = float(c1.select_slider("Map cell size (m)", [40, 80], value=40, key="q_res"))
            top = 24 if ONLINE else 40
            adv["half_km"] = float(c2.slider("Largest distance from the epicentre (km)", 10, top, min(24, top),
                                             key="q_half", help="The area is sized from the magnitude, up to this."))
    with st.container(border=True, key="step_q_run"):
        step(n_next, "Run", "The demo takes under a minute; a real earthquake 3-10 minutes.")
        if st.button("▶ Analyse the earthquake", type="primary", key="q_run"):
            if mode == MODE_REAL and ev is None:
                st.warning("Please choose an earthquake first (step 2).")
            elif mode == MODE_REAL and ONLINE and not token:
                st.warning("Please paste your free NASA Earthdata token (step 3).")
            else:
                try:
                    cfg = build_quake_config(mode, ev, token, adv)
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
    with st.container(border=True, key="step_d_hazard"):
        st.markdown("#### Which hazard?")
        hazard = st.radio("Hazard", list(HAZARDS), horizontal=True, label_visibility="collapsed", key="d_hazard",
                          captions=["Where land went under water, for how long, and who lives there",
                                    "Fresh scars on slopes after heavy rain",
                                    "How the ground moved, possible damage, triggered landslides"])
    {"flood": page_flood, "landslide": page_landslide, "quake": page_quake}[HAZARDS[hazard]]()
