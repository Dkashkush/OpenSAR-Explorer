# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Home page of the web app: what it does, in real satellite images and real results. The demos have a page of their
own."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from sarcompare import __author__
from sarcompare.ui_style import card, chips, fact, how, opening, section

PICTURES = Path(__file__).resolve().parents[1] / "static" / "img"

# page, picture (a photograph on the left, NISAR's measurement on the right), its number, where that number comes from,
# what the page does
CARDS = [
    ("Disasters", "disaster", "split_floods.webp", "12,040 people",
     "On land that was under water at least once around Morigaon, Assam, June to November 2026",
     "Floods, landslides and earthquakes: what happened, how large it was, and who lives there."),
    ("Ground Motion", "motion", "split_ground_motion.webp", "28 cm a year", "How fast Mexico City sinks by its airport",
     "Sinking and rising ground, measured by two satellites and checked against GNSS stations."),
    ("Forests & Biomass", "forest", "split_forests.webp", "803 ha",
     "Forest in 2021, open land now, and not on the Global Forest Change maps: Dehing Patkai, Assam",
     "How much wood a forest holds, and where it is being cleared."),
]


def page_home():
    from sarcompare.gui import PAGES

    with st.container(key="home_hero"):
        st.markdown(opening("The monsoon hides the flood. Radar doesn’t.",
                            "OpenSAR Explorer turns free satellite radar into maps of floods, landslides, earthquakes, "
                            "sinking ground and forests. It works through cloud, day and night, for any place you pick.",
                            __author__), unsafe_allow_html=True)
        with st.container(key="home_buttons", horizontal=True, gap="small"):
            if "Disasters" in PAGES:
                st.page_link(PAGES["Disasters"], label="Map a real flood")
            if "Demos" in PAGES:
                st.page_link(PAGES["Demos"], label="See the demos")
        st.markdown(fact("243 km²", "of land under water around Morigaon, Assam, on 26 July 2026: flood, and rice "
                                    "fields filled for planting.",
                         "This is NISAR’s radar image, with the water the app found in blue. The cloud is a camera "
                         "photograph from two days earlier. Radar waves pass through cloud."),
                    unsafe_allow_html=True)

    for col, (page, module, picture, number, where, text) in zip(st.columns(3, gap="large"), CARDS):
        with col, st.container(key=f"home_card_{module}"):
            st.markdown(card(f"app/static/img/{picture}", number, page, where, text), unsafe_allow_html=True)
            if page in PAGES:
                st.page_link(PAGES[page], label=f"Open {page}", icon=":material/arrow_forward:", icon_position="right")
    st.caption("In these pictures, the left side is a photograph from space, and the right side is what NISAR measured in "
               "the same place. Every number comes from a real run of the app.")

    st.markdown(section("How it works")
                + how([("Choose a place", "Pick an example, search for a town, or draw a box on the map."),
                       ("The satellites are read for you", "Only the part of each multi-gigabyte file over your "
                                                           "area is downloaded, straight from NASA's archive."),
                       ("Read the result", "A plain-language summary first, then maps, checks against independent "
                                           "data, and a report to download.")]),
                unsafe_allow_html=True)

    st.markdown(section("Built on open data", "credited in every report")
                + chips([("NISAR", "NASA/ISRO, L-band"), ("Sentinel-1", "ESA Copernicus, C-band"),
                         ("ASF", "Alaska Satellite Facility"), ("GNSS", "Nevada Geodetic Laboratory"),
                         ("EGMS", "European Ground Motion Service"), ("WorldCover", "ESA, 2021"),
                         ("Global Forest Change", "Hansen/UMD/Google/USGS/NASA"), ("CCI Biomass", "ESA"),
                         ("Surface Water", "JRC, Copernicus"), ("HRSL", "Meta and CIESIN, population"),
                         ("Photographs", "Copernicus Sentinel-2")]),
                unsafe_allow_html=True)
    st.caption("A research and learning tool: results are estimates to be checked by experts before any decision. "
               "Real data need a free NASA Earthdata account. The photographs contain modified Copernicus Sentinel data "
               "2025-2026.")
