# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Interactive web map of a flood result: flooded land, water on the worst day, flood zones."""

from __future__ import annotations

import html

import folium
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from ..biomass.webmap import _overlay
from ..maps import _base, _keep_fitted, _zoom_for
from ..plots import THEMES
from .figures import FLOODED_VEG, NORMAL_WATER, _blues

# Flood-prone places in India (NISAR GCOV coverage of the 2026 monsoon confirmed for Morigaon and the Kosi, Nov 2026).
FLOOD_PLACES = {
    "Morigaon, Assam: Brahmaputra floodplain": (92.10, 26.10, 92.50, 26.40),
    "Kosi floodplain, Bihar (Saharsa–Supaul)": (86.50, 25.80, 86.90, 26.15),
    "Majuli, Assam: river island in the Brahmaputra": (93.95, 26.85, 94.40, 27.10),
    "Darbhanga, Bihar: Bagmati and Kamla floodplain": (85.80, 26.00, 86.20, 26.30),
    "Kuttanad, Kerala: below-sea-level backwaters": (76.30, 9.30, 76.55, 9.60),
}


def flood_map(r) -> folium.Map:
    from .pipeline import zones_geojson

    w, s, e, n = r.config.get_aoi().bounds
    m = folium.Map(location=[(s + n) / 2, (w + e) / 2], zoom_start=_zoom_for(w, s, e, n, 1000), tiles=None,
                   control_scale=True, zoom_animation=False, fade_animation=False, marker_zoom_animation=False)
    _base(m)
    t = THEMES["light"]
    one = lambda c: LinearSegmentedColormap.from_list("c", [c, c])  # noqa: E731
    normal = (r.permanent | r.water[r.ref_index]).astype("float32")
    url, bounds = _overlay(r.grid, np.where(normal > 0, 1.0, np.nan), one(NORMAL_WATER), 0, 1, alpha=0.75)
    folium.raster_layers.ImageOverlay(url, bounds=bounds, name="Normal water (rivers, lakes)", show=True,
                                      interactive=False, zindex=1).add_to(m)
    if r.flooded_veg is not None and r.flooded_veg.any():
        veg = np.where(r.flooded_veg.any(axis=0) & ~r.flood.any(axis=0), 1.0, np.nan)
        url, bounds = _overlay(r.grid, veg, one(FLOODED_VEG), 0, 1, alpha=0.75)
        folium.raster_layers.ImageOverlay(url, bounds=bounds, name="Possible flooded vegetation", show=True,
                                          interactive=False, zindex=2).add_to(m)
    days = np.where(r.flood.any(axis=0), r.days, np.nan)
    if np.isfinite(days).any():
        vmax = max(12.0, float(np.nanmax(days)))
        url, bounds = _overlay(r.grid, days, _blues(t), 0, vmax, alpha=0.85)
        folium.raster_layers.ImageOverlay(url, bounds=bounds, name="Flooded land (darker = longer)", show=True,
                                          interactive=False, zindex=3).add_to(m)
    if r.peak_index is not None:
        k = r.peak_index
        url, bounds = _overlay(r.grid, np.where(r.water[k], 1.0, np.nan), one("#3d8bfd"), 0, 1, alpha=0.7)
        folium.raster_layers.ImageOverlay(url, bounds=bounds, name=f"All water on {r.dates[k]} (largest flood)",
                                          show=False, interactive=False, zindex=4).add_to(m)
    folium.Rectangle([[s, w], [n, e]], color="#1f2933", weight=2, fill=False, tooltip="Analysis area").add_to(m)
    gj = zones_geojson(r)
    if gj["features"]:
        layer = folium.FeatureGroup(name="Flood zones (click for details)", show=True).add_to(m)
        for f in gj["features"][:300]:
            p = f["properties"]
            popup = (f"<b>Flood zone {p['zone']}</b><br>{p['area_ha']:,.0f} ha · about {p['people']:,} people"
                     f"<br>Under water {html.escape(p['first_seen'])} → {html.escape(p['last_seen'])} "
                     f"(~{p['days_flooded']} days)<br>Cropland {p['cropland_ha']:,.0f} ha")
            folium.GeoJson(f, style_function=lambda _: {"color": "#c2410c", "weight": 1.5, "fill": False},
                           tooltip=f"Zone {p['zone']}: {p['people']:,} people",
                           popup=folium.Popup(popup, max_width=280)).add_to(layer)
    folium.LayerControl(position="topright", collapsed=False).add_to(m)
    _keep_fitted(m, w, s, e, n)
    return m
