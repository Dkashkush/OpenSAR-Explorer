# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Demos page of the web app: five made-up places with known answers (see demos.py). Nothing here is a real place; the
other pages work on real places only."""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from sarcompare.gui import ONLINE, PAGES, session_id

PICTURES = Path(__file__).resolve().parents[1] / "static" / "img"


def _run_demo(key: str):
    """Run a demo with the same progress messages as a real run; its result, or None if it failed."""
    from sarcompare import gui, gui_disaster, gui_forest
    from sarcompare.demos import DEMOS

    cfg = DEMOS[key].config(f"outputs/{session_id()}" if ONLINE else "outputs")
    if key == "motion":
        return gui.run_pipeline(cfg, search_only=False)
    if key == "forest":
        return gui_forest.run_forest(cfg)
    if key == "flood":
        return gui_disaster.run_flood(cfg)
    if key == "landslide":
        from sarcompare.disaster.landslide import LandslidePipeline

        return gui_disaster._run(lambda cb: LandslidePipeline(cfg, cb), gui_disaster.LS_STAGES)
    from sarcompare.disaster.quake import QuakePipeline

    return gui_disaster._run(lambda cb: QuakePipeline(cfg, cb), gui_disaster.EQ_STAGES)


def _show(key: str, result) -> None:
    from sarcompare import gui, gui_disaster, gui_forest

    {"motion": gui.show_results, "forest": gui_forest.show_forest_results, "flood": gui_disaster.show_flood_results,
     "landslide": gui_disaster.show_landslide_results, "quake": gui_disaster.show_quake_results}[key](result)


def show_checks(checks) -> None:
    """What was hidden against what the app found."""
    right = sum(c.ok for c in checks)
    rows = "".join(f"<tr><td>{html.escape(c.what)}</td><td>{html.escape(c.hidden)}</td><td>{html.escape(c.found)}</td>"
                   f'<td class="{"yes" if c.ok else "no"}">{"✓ right" if c.ok else "✗ wrong"}</td></tr>' for c in checks)
    with st.container(border=True, key="panel_demo_check"):
        st.markdown(f"#### Did it find them? {right} of {len(checks)} right")
        st.markdown('<div class="tbl"><table class="checks"><thead><tr><th>In this made-up place</th><th>Hidden</th>'
                    f"<th>Found by the app</th><th></th></tr></thead><tbody>{rows}</tbody></table></div>",
                    unsafe_allow_html=True)


def page_demos():
    from sarcompare.demos import DEMOS

    asked = st.session_state.pop("demo_pick", None)  # the button on a tool page
    if asked is None and "demo_key" not in st.session_state:
        asked = st.query_params.get("demo")  # a link: /demos?demo=flood
    if asked in DEMOS:
        st.session_state["demo_key"] = asked
    key = st.segmented_control("Demo", list(DEMOS), format_func=lambda k: f"{DEMOS[k].icon} {DEMOS[k].tool}",
                               key="demo_key", label_visibility="collapsed",
                               **({} if "demo_key" in st.session_state else {"default": next(iter(DEMOS))}))
    if key is None:  # clicking the chosen one again clears it
        st.info("Pick a demo above.")
        return
    d = DEMOS[key]
    with st.container(border=True, key="card_demo"):
        left, right = st.columns([5, 6], gap="large")
        with left:
            picture = PICTURES / f"demo_{key}.webp"
            if picture.is_file():
                st.image(str(picture), caption=f"Made-up place. {d.picture}", width="stretch")
        with right:
            st.markdown(f"### {d.name}")
            st.markdown(d.story)
            st.markdown("**Hidden in it:**\n" + "\n".join(f"- {h}" for h in d.hidden))
            run = st.button("▶ Run this demo", type="primary", key="demo_run")
            st.caption("Takes less than a minute. No account needed.")
    if run:
        result = _run_demo(key)
        if result is not None:
            checks = d.check(result)
            if hasattr(result, "slim"):  # only now let go of the maps
                result.slim()
            st.session_state["demo_result"] = (key, result, checks)
    kept = st.session_state.get("demo_result")
    if kept is None or kept[0] != key:
        return
    show_checks(kept[2])
    if d.page in PAGES:
        st.page_link(PAGES[d.page], label=f"Now try a real place: {d.page}", icon=":material/arrow_forward:")
    _show(key, kept[1])
