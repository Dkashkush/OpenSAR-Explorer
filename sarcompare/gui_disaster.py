# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Disasters page of the web app. Floods first: where land went under water, for how long, and who lives there."""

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


def page_disaster():
    from sarcompare.disaster.webmap import FLOOD_PLACES

    with st.container(border=True, key="step_d_mode"):
        step(1, "What would you like to do?")
        modes = [MODE_DEMO, MODE_REAL]
        captions = ["No account needed. A made-up river floodplain, in the real NISAR format, shows how it works.",
                    "Maps a real flood (free NASA account)."]
        mode = st.radio("Disaster mode", modes, captions=captions, horizontal=True, label_visibility="collapsed",
                        key="d_mode")
        st.caption("Floods are available now; landslides and earthquake damage are next.")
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
