# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Interactive web map of a flood result: flooded land, water on the worst day, flood zones."""

from __future__ import annotations

import html

import folium
import matplotlib
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from ..biomass.webmap import _overlay
from ..maps import _base, _keep_fitted, _zoom_for
from ..plots import THEMES
from .figures import FLOODED_VEG, NORMAL_WATER, RICE, _blues

# Flood-prone places in India (NISAR GCOV coverage of the 2026 monsoon confirmed for Morigaon and the Kosi).
FLOOD_PLACES = {
    "Morigaon, Assam: Brahmaputra floodplain": (92.10, 26.10, 92.50, 26.40),
    "Kosi, Bihar: the river between its embankments": (86.28, 25.70, 86.66, 26.06),
    "Majuli, Assam: river island in the Brahmaputra": (93.95, 26.85, 94.40, 27.10),
    "Darbhanga, Bihar: Bagmati and Kamla floodplain": (85.80, 26.00, 86.20, 26.30),
    "Kuttanad, Kerala: below-sea-level backwaters": (76.30, 9.30, 76.55, 9.60),
}


def _zone_words(p: dict) -> dict:
    """What the map says about a flood zone: a short label, and more on a click."""
    return {"label": f"Zone {p['zone']}: {p['people']:,} people",
            "text": f"<b>Flood zone {p['zone']}</b><br>{p['area_ha']:,.0f} ha · about {p['people']:,} people in or beside it"
                    f"<br>Under water {html.escape(p['first_seen'])} → {html.escape(p['last_seen'])} "
                    f"(~{p['days_flooded']} days)<br>Cropland {p['cropland_ha']:,.0f} ha"}


def flood_map(r) -> folium.Map:
    from .pipeline import zones_geojson

    w, s, e, n = r.config.get_aoi().bounds
    m = folium.Map(location=[(s + n) / 2, (w + e) / 2], zoom_start=_zoom_for(w, s, e, n, 1000), tiles=None,
                   control_scale=True, zoom_animation=False, fade_animation=False, marker_zoom_animation=False)
    _base(m)
    t = THEMES["light"]
    one = lambda c: LinearSegmentedColormap.from_list("c", [c, c])  # noqa: E731
    normal = (r.permanent | r.water[r.ref_index]).astype("float32")
    url, bounds = _overlay(r.map_grid, np.where(normal > 0, 1.0, np.nan), one(NORMAL_WATER), 0, 1, alpha=0.75)
    folium.raster_layers.ImageOverlay(url, bounds=bounds, name="Normal water", show=True,
                                      interactive=False, zindex=1).add_to(m)
    if r.flooded_veg is not None and r.flooded_veg.any():
        veg = np.where(r.flooded_veg.any(axis=0) & ~r.flood.any(axis=0), 1.0, np.nan)
        url, bounds = _overlay(r.map_grid, veg, one(FLOODED_VEG), 0, 1, alpha=0.75)
        folium.raster_layers.ImageOverlay(url, bounds=bounds, name="Possible water under plants", show=True,
                                          interactive=False, zindex=2).add_to(m)
    if r.rice is not None and r.rice.any():
        fields = np.where(r.rice.any(axis=0) & ~r.flood.any(axis=0) & (normal == 0), 1.0, np.nan)
        url, bounds = _overlay(r.map_grid, fields, one(RICE), 0, 1, alpha=0.75)
        folium.raster_layers.ImageOverlay(url, bounds=bounds, name="Rice planting, not a flood", show=True,
                                          interactive=False, zindex=2).add_to(m)
    days = np.where(r.flood.any(axis=0), r.days, np.nan)
    if np.isfinite(days).any():
        vmax = max(12.0, float(np.nanmax(days)))
        url, bounds = _overlay(r.map_grid, days, _blues(t), 0, vmax, alpha=0.85)
        folium.raster_layers.ImageOverlay(url, bounds=bounds, name="Flooded land (darker = longer)", show=True,
                                          interactive=False, zindex=3).add_to(m)
    if r.peak_index is not None:
        k = r.peak_index
        depth = np.where(r.water[k] if r.rice is None else r.water[k] & ~r.rice[k], 1.0, np.nan)
        if r.open_water is not None:
            depth[r.flood[k] & ~r.open_water[k]] = 0.0
        blues = LinearSegmentedColormap.from_list("depth", ["#8cc4ff", "#2f7be6"])
        url, bounds = _overlay(r.map_grid, depth, blues, 0, 1, alpha=0.7)
        folium.raster_layers.ImageOverlay(url, bounds=bounds,
                                          name=f"Water on {r.dates[k].day} {r.dates[k]:%B} (pale = shallow)",
                                          show=False, interactive=False, zindex=4).add_to(m)
    folium.Rectangle([[s, w], [n, e]], color="#1f2933", weight=2, fill=False, tooltip="Analysis area").add_to(m)
    gj = zones_geojson(r, calm_m=80, most=300)
    if gj["features"]:
        features = [{**f, "properties": _zone_words(f["properties"])} for f in gj["features"]]
        folium.GeoJson({"type": "FeatureCollection", "features": features}, show=r.clear,
                       name="Flood zones (click one)" if r.clear else "Patches that looked flooded",
                       style_function=lambda _: {"color": "#c2410c", "weight": 1.2, "fillOpacity": 0},
                       highlight_function=lambda _: {"weight": 3},
                       tooltip=folium.GeoJsonTooltip(["label"], labels=False),
                       popup=folium.GeoJsonPopup(["text"], labels=False, max_width=280)).add_to(m)
    folium.LayerControl(position="topright", collapsed=False).add_to(m)
    _keep_fitted(m, w, s, e, n)
    return m


# ---------------------------------------------------------------------- landslides and earthquakes
# Landslide-prone hills in India (monsoon hot spots; NISAR coverage varies by track).
LANDSLIDE_PLACES = {
    "Wayanad, Kerala: Mundakkai–Chooralmala hills": (76.08, 11.43, 76.22, 11.53),
    "Kullu–Mandi, Himachal Pradesh: Beas valley": (77.05, 31.70, 77.30, 31.95),
    "Chamoli–Joshimath, Uttarakhand": (79.45, 30.45, 79.70, 30.62),
    "Darjeeling–Mirik, West Bengal": (88.12, 26.82, 88.35, 27.02),
    "Aizawl, Mizoram": (92.65, 23.65, 92.80, 23.82),
}


def _scar_layer(m, ls, name="Possible landslide scars (click for details)"):
    from .landslide import zones_geojson

    gj = zones_geojson(ls)
    if not gj["features"]:
        return
    layer = folium.FeatureGroup(name=name, show=True).add_to(m)
    for f in gj["features"][:400]:
        p = f["properties"]
        popup = (f"<b>Scar {p['scar']}</b> ({html.escape(p['label'])})<br>{p['area_ha']:,.1f} ha · slope "
                 f"{p['slope_deg']:.0f}° · {p['elevation_m']:,} m<br>Vegetation signal fell {p['hv_drop_db']:.1f} dB"
                 f"<br>About {p['people_within_250m']:,} people within 250 m")
        folium.GeoJson(f, style_function=lambda _: {"color": "#d62828", "weight": 2, "fillColor": "#d62828",
                                                    "fillOpacity": 0.45},
                       tooltip=f"Scar {p['scar']}: {p['area_ha']:,.1f} ha",
                       popup=folium.Popup(popup, max_width=280)).add_to(layer)


def _new_map(cfg):
    w, s, e, n = cfg.get_aoi().bounds
    m = folium.Map(location=[(s + n) / 2, (w + e) / 2], zoom_start=_zoom_for(w, s, e, n, 1000), tiles=None,
                   control_scale=True, zoom_animation=False, fade_animation=False, marker_zoom_animation=False)
    _base(m)
    return m, (w, s, e, n)


def landslide_map(r) -> folium.Map:
    m, (w, s, e, n) = _new_map(r.config)
    one = lambda c: LinearSegmentedColormap.from_list("c", [c, c])  # noqa: E731
    url, bounds = _overlay(r.grid, np.where(r.eligible, 1.0, np.nan), one("#7fb069"), 0, 1, alpha=0.35)
    folium.raster_layers.ImageOverlay(url, bounds=bounds, name="Forested slopes checked", show=False,
                                      interactive=False, zindex=1).add_to(m)
    drop = np.where(r.eligible & (r.drop >= 1.5), r.drop, np.nan)
    if np.isfinite(drop).any():
        url, bounds = _overlay(r.grid, drop, LinearSegmentedColormap.from_list("d", ["#fde68a", "#f97316", "#7f1d1d"]),
                               1.5, 8, alpha=0.7)
        folium.raster_layers.ImageOverlay(url, bounds=bounds, name="Vegetation signal drop (yellow 1.5 → dark 8 dB)",
                                          show=False, interactive=False, zindex=2).add_to(m)
    folium.Rectangle([[s, w], [n, e]], color="#1f2933", weight=2, fill=False, tooltip="Analysis area").add_to(m)
    _scar_layer(m, r)
    folium.LayerControl(position="topright", collapsed=False).add_to(m)
    _keep_fitted(m, w, s, e, n)
    return m


def quake_map(r) -> folium.Map:
    m, (w, s, e, n) = _new_map(r.config)
    ev = r.event
    if r.los is not None:
        cm = r.los * 100
        lim = max(2.0, float(np.nanpercentile(np.abs(cm), 99)))
        url, bounds = _overlay(r.grid, cm, matplotlib.colormaps["RdBu_r"], -lim, lim, alpha=0.7)
        folium.raster_layers.ImageOverlay(url, bounds=bounds, name=f"Ground shift (red toward / blue away, ±{lim:.0f} cm)",
                                          show=True, interactive=False, zindex=1).add_to(m)
    if r.damage is not None and r.damage.any():
        url, bounds = _overlay(r.grid, np.where(r.damage, 1.0, np.nan),
                               LinearSegmentedColormap.from_list("x", ["#7c3aed", "#7c3aed"]), 0, 1, alpha=0.9)
        folium.raster_layers.ImageOverlay(url, bounds=bounds, name="Possible damage in built-up land", show=True,
                                          interactive=False, zindex=3).add_to(m)
    if r.ls is not None:
        _scar_layer(m, r.ls)
    folium.Rectangle([[s, w], [n, e]], color="#1f2933", weight=2, fill=False, tooltip="Analysis area").add_to(m)
    folium.Marker([ev.lat, ev.lon], tooltip=html.escape(ev.label()),
                  icon=folium.Icon(color="orange", icon="star")).add_to(m)
    folium.LayerControl(position="topright", collapsed=False).add_to(m)
    _keep_fitted(m, w, s, e, n)
    return m
