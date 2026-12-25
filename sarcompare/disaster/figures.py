# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Figures for the flood module (light and dark themes, same look as the other modules)."""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from ..biomass.figures import _extent, _grey, _legend, _limits, _map_axes  # noqa: E402
from ..plots import THEMES, _style, to_png  # noqa: E402

NORMAL_WATER = "#0f1c2e"
FLOODED_VEG = "#2a9d8f"
RICE = "#e2b93b"  # rice fields being planted: under water, but not a flood


class Skip(Exception):
    """The figure does not apply to this result."""


def _blues(t) -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list("days", ["#bcdcff", "#6aa8ff", "#2f7be6", "#1557c0"] if t is THEMES["light"]
                                             else ["#dbeaff", "#9cc5ff", "#5b9dff", "#2f7be6"])


def maps(r, theme="light"):
    """The driest image, the water on the worst day, and every flooded place with how long it stayed wet."""
    t = THEMES[theme]
    if r.water is None or r.ref_index is None:
        raise Skip
    ext = _extent(r.grid)
    driest = r.co_pol[r.ref_index].astype("float32")
    lo, hi = _limits(driest)
    many = len(r.tracks) > 1
    peak = r.peak_index if r.peak_index is not None else r.ref_index
    step = max(1, math.ceil(max(r.map_grid.shape) / 1300))  # a panel is some 600 pixels wide: more cells only cost memory

    def layer(mask):
        return np.where(mask[::step, ::step], np.float32(1), np.float32(np.nan))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7), constrained_layout=True)
    _style(fig, axes, t)
    for ax, k, title in ((axes[0], r.ref_index, f"Driest image, {r.dates[r.ref_index]}"),
                         (axes[1], peak, f"{'Largest flood' if r.clear else 'Most water'}, {r.dates[peak]}")):
        img = r.co_pol[k].astype("float32")
        low, high = _limits(img)  # another track sees everything a little brighter or darker
        ax.imshow(img, extent=ext, cmap=_grey(t), vmin=low, vmax=high, interpolation="nearest")
        water, flood = r.water[k], r.flood[k]
        shallow = flood & ~r.open_water[k] if r.open_water is not None else np.zeros_like(water)
        rice = r.rice[k] if r.rice is not None else np.zeros_like(shallow)
        for mask, colour, alpha in ((water & ~shallow & ~rice, "#3d8bfd", 0.55), (shallow, "#8cc4ff", 0.6),
                                    (rice, RICE, 0.6)):
            ax.imshow(layer(mask), extent=ext, vmin=0, vmax=1, alpha=alpha, interpolation="nearest",
                      cmap=LinearSegmentedColormap.from_list("w", [colour, colour]))
        parts = ["blue = water"] + (["pale = shallow"] if shallow.sum() > 0.02 * flood.sum() else []) + (
            ["yellow = rice planting"] if rice.any() else [])
        _map_axes(ax, t, f"{title}{f' (track {r.scenes[k].track})' if many else ''}\n({', '.join(parts)})")
    ax = axes[2]
    ax.imshow(driest, extent=ext, cmap=_grey(t), vmin=lo, vmax=hi, interpolation="nearest", alpha=0.5)
    normal, ever = r.normal, r.flood.any(axis=0)
    ax.imshow(layer(normal), extent=ext,
              cmap=LinearSegmentedColormap.from_list("n", [NORMAL_WATER, NORMAL_WATER]), vmin=0, vmax=1,
              interpolation="nearest")
    if r.flooded_veg is not None and r.flooded_veg.any():
        ax.imshow(layer(r.flooded_veg.any(axis=0) & ~ever), extent=ext,
                  cmap=LinearSegmentedColormap.from_list("v", [FLOODED_VEG, FLOODED_VEG]), vmin=0, vmax=1,
                  interpolation="nearest")
    rice = r.rice.any(axis=0) & ~ever & ~normal if r.rice is not None else np.zeros_like(normal)
    ax.imshow(layer(rice), extent=ext, cmap=LinearSegmentedColormap.from_list("r", [RICE, RICE]), vmin=0,
              vmax=1, interpolation="nearest")
    days = np.where(ever, r.days, np.nan)[::step, ::step]
    vmax = max(12.0, float(np.nanmax(days)) if np.isfinite(days).any() else 12.0)
    im = ax.imshow(days, extent=ext, cmap=_blues(t), vmin=0, vmax=vmax, interpolation="nearest")
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("days flooded", color=t["ink2"], fontsize=8)
    cb.ax.tick_params(colors=t["muted"], labelsize=7)
    handles = [plt.Rectangle((0, 0), 1, 1, color=NORMAL_WATER, label="Normal water (river, lakes)"),
               plt.Rectangle((0, 0), 1, 1, color="#2f7be6", label="Flooded land (darker = longer)")]
    if r.flooded_veg is not None and r.flooded_veg.any():
        handles.append(plt.Rectangle((0, 0), 1, 1, color=FLOODED_VEG, label="Possible water under plants"))
    if rice.any():
        handles.append(plt.Rectangle((0, 0), 1, 1, color=RICE, label="Rice planting (not a flood)"))
    leg = ax.legend(handles=handles, loc="lower left", fontsize=7, framealpha=0.85)
    leg.get_frame().set_facecolor(t["surface"])
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])
    _map_axes(ax, t, "Flooded at least once in the period")
    return to_png(fig)


def side_by_side(dates, width: float) -> np.ndarray:
    """Where to draw the bar of each image (matplotlib days): two passes on one day stand next to each other."""
    x = mdates.date2num(dates).astype("float64")
    for day in np.unique(x):
        same = np.flatnonzero(x == day)
        x[same] += (np.arange(len(same)) - (len(same) - 1) / 2) * width
    return x


def timeline(r, theme="light"):
    """Flooded area and the people living in it, image by image."""
    t = THEMES[theme]
    if len(r.by_date) < 2:
        raise Skip
    dates = r.dates
    km2 = [d["flood_km2"] for d in r.by_date]
    people = [d["people"] for d in r.by_date]
    has_people = all(p is not None for p in people)
    fig, axes = plt.subplots(2 if has_people else 1, 1, figsize=(7.4, 4.6 if has_people else 2.8), sharex=True,
                             constrained_layout=True)
    axes = np.atleast_1d(axes)
    _style(fig, axes, t)
    gaps = [g for g in np.diff([d.toordinal() for d in dates]) if g > 0]
    width = float(np.clip(0.75 * min(gaps), 1.4, 8.0)) if gaps else 4.0
    at = side_by_side(dates, width)
    for ax in axes:
        ax.set_facecolor(t["surface"])
        ax.grid(axis="y", color=t["grid"], lw=0.5)
        ax.set_axisbelow(True)
    deep = [d["open_km2"] for d in r.by_date]
    rice = [d["rice_km2"] or 0.0 for d in r.by_date]
    if all(v is not None for v in deep) and sum(deep) < 0.9 * sum(km2):  # much of it is shallow: show both parts
        axes[0].bar(at, deep, width=width, color="#2f7be6", label="flood, open water")
        axes[0].bar(at, [a - b for a, b in zip(km2, deep)], bottom=deep, width=width, color="#a9d2ff",
                    label="flood, shallow or patchy water")
    else:
        axes[0].bar(at, km2, width=width, color="#3d8bfd", label="flood")
    if max(rice) > 0:
        axes[0].bar(at, rice, bottom=km2, width=width, color=RICE, label="rice fields being planted, not a flood")
    peak, span = r.peak_index, r.stats.get("peak_range_km2")
    if span and r.clear:
        axes[0].errorbar([at[peak]], [km2[peak]], yerr=[[max(km2[peak] - span[0], 0)], [max(span[1] - km2[peak], 0)]],
                         color=t["ink2"], lw=1, capsize=3, label="size if the water level were 0.5 dB off")
    if max(rice) > 0 or len(axes[0].containers) > 1:
        _legend(axes[0], t)
    axes[0].set_ylim(0, 1.15 * max(max(a + b for a, b in zip(km2, rice)), span[1] if span and r.clear else 0, 0.1))
    axes[0].set_ylabel("km² under water", fontsize=8)
    axes[0].set_title("Flooded land on each pass of the satellite", fontsize=10, loc="left", color=t["ink"])
    if peak is not None and r.clear:
        axes[0].annotate("largest flood", (at[peak], max(km2[peak] + rice[peak], span[1] if span else 0)), xytext=(0, 4),
                         textcoords="offset points", ha="center", fontsize=7, color=t["ink2"])
    if has_people:
        axes[1].bar(at, people, width=width, color="#c2410c")
        axes[1].set_ylabel("people in or beside it", fontsize=8)
    axes[-1].xaxis_date()
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%Y"))
    return to_png(fig)


def check(r, theme="light"):
    """How dark known water and dry land are, and the level that separates them."""
    t = THEMES[theme]
    occ = r.ref.get("occurrence")
    if occ is None or not r.checks:
        raise Skip
    from .water import reference_classes

    water, land, _ = reference_classes(occ, r.ref.get("worldcover"))
    k = r.peak_index if r.peak_index is not None else 0
    img = r.co_pol[k].astype("float32")
    w, d = img[water & np.isfinite(img)], img[land & np.isfinite(img)]
    if w.size < 20 or d.size < 20:
        raise Skip
    fig, ax = plt.subplots(figsize=(6.4, 3.6), constrained_layout=True)
    _style(fig, ax, t)
    ax.set_facecolor(t["surface"])
    bins = np.linspace(min(np.percentile(w, 1), np.percentile(d, 1)) - 1, max(np.percentile(w, 99), np.percentile(d, 99)) + 1, 60)
    ax.hist(d, bins=bins, density=True, color="#a3a3a3", alpha=0.7, label=f"never-wet land (n = {d.size:,})")
    ax.hist(w, bins=bins, density=True, color="#3d8bfd", alpha=0.7, label=f"known water, JRC (n = {w.size:,})")
    ax.axvline(r.levels[k], color=t["ink"], ls="--", lw=1.2, label=f"water level {r.levels[k]:.1f} dB")
    ax.set_xlabel(f"NISAR co-polarised backscatter (dB), {r.dates[k]}", fontsize=8)
    ax.set_yticks([])
    c = r.checks[k]
    title = "Water vs land" + (f": {c.balanced_accuracy:.0%} balanced accuracy on held-out blocks" if c else "")
    ax.set_title(title, fontsize=10, loc="left", color=t["ink"])
    _legend(ax, t)
    return to_png(fig)


ALL = {"maps": maps, "timeline": timeline, "check": check}


# ---------------------------------------------------------------------- landslides
SCAR = "#d62828"


def ls_maps(r, theme="light"):
    """HV before and after the event over shaded relief, and the possible scars on the slopes."""
    from .landslide import _side
    from .terrain import hillshade

    t = THEMES[theme]
    if r.scars is None:
        raise Skip
    ext = _extent(r.grid)
    before, after = _side(r.hv_db, r.before)[0], _side(r.hv_db, r.after)[0]
    lo, hi = _limits(np.concatenate([before[np.isfinite(before)], after[np.isfinite(after)]]))
    shade = hillshade(r.ref["dem"], r.grid.res)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7), constrained_layout=True)
    _style(fig, axes, t)
    ev = r.config.event_date
    for ax, img, title in ((axes[0], before, f"Before {ev:%d %b %Y} (HV, {len(r.before)} image(s))"),
                           (axes[1], after, f"After (HV, {len(r.after)} image(s))")):
        im = ax.imshow(img, extent=ext, cmap=_grey(t), vmin=lo, vmax=hi, interpolation="nearest")
        _map_axes(ax, t, title)
    cb = fig.colorbar(im, ax=axes[1], shrink=0.8)
    cb.set_label("HV backscatter (dB): bright = forest", color=t["ink2"], fontsize=8)
    cb.ax.tick_params(colors=t["muted"], labelsize=7)
    ax = axes[2]
    ax.imshow(shade, extent=ext, cmap="Greys_r", vmin=0, vmax=1, interpolation="bilinear")
    steep = np.where(r.eligible, 1.0, np.nan)
    ax.imshow(steep, extent=ext, cmap=LinearSegmentedColormap.from_list("s", ["#7fb069", "#7fb069"]), vmin=0, vmax=1,
              alpha=0.25, interpolation="nearest")
    ax.imshow(np.where(r.scars, 1.0, np.nan), extent=ext, cmap=LinearSegmentedColormap.from_list("x", [SCAR, SCAR]),
              vmin=0, vmax=1, interpolation="nearest")
    handles = [plt.Rectangle((0, 0), 1, 1, color="#7fb069", alpha=0.5, label="Forested slopes checked"),
               plt.Rectangle((0, 0), 1, 1, color=SCAR, label="Possible landslide scar")]
    leg = ax.legend(handles=handles, loc="lower left", fontsize=7, framealpha=0.85)
    leg.get_frame().set_facecolor(t["surface"])
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])
    _map_axes(ax, t, f"Possible scars: {r.stats.get('n_scars', 0)} ({r.stats.get('scar_ha', 0):,.1f} ha)")
    return to_png(fig)


def ls_check(r, theme="light"):
    """Share of slopes flagged across the event, with no event (same side of it), and on flat ground."""
    t = THEMES[theme]
    st = r.stats
    if st.get("no_event_share") is None and st.get("flat_share") is None:
        raise Skip
    labels, vals, colors = ["Across the event\n(steep slopes)"], [st["scar_share"] * 100], [SCAR]
    if st.get("no_event_share") is not None:
        labels.append("No event in between\n(same slopes)")
        vals.append(st["no_event_share"] * 100)
        colors.append("#a3a3a3")
    if st.get("flat_share") is not None:
        labels.append("Flat ground\n(other changes)")
        vals.append(st["flat_share"] * 100)
        colors.append("#c9b37e")
    fig, ax = plt.subplots(figsize=(6.4, 3.4), constrained_layout=True)
    _style(fig, ax, t)
    ax.set_facecolor(t["surface"])
    ax.bar(labels, vals, color=colors, width=0.55)
    for i, v in enumerate(vals):
        ax.annotate(f"{v:.2f} %", (i, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8,
                    color=t["ink2"])
    ax.set_ylabel("share flagged as a scar (%)", fontsize=8)
    ax.grid(axis="y", color=t["grid"], lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=8)
    ratio = st.get("signal_ratio")
    title = "Signal vs noise" + (f": {ratio:.1f}× the no-event rate" if ratio not in (None, math.inf) else "")
    ax.set_title(title, fontsize=10, loc="left", color=t["ink"])
    return to_png(fig)


LANDSLIDE = {"maps": ls_maps, "check": ls_check}


# ---------------------------------------------------------------------- earthquakes
def _epicentre(ax, r, t):
    ex, ey = r.epicentre_xy()
    ax.plot(ex / 1000, ey / 1000, marker="*", ms=16, mec=t["ink"], mfc="#facc15", mew=1.0, ls="none", zorder=5)


def eq_motion(r, theme="light"):
    """Ground shift along the radar's line of sight across the earthquake, and the coherence of that pair."""
    t = THEMES[theme]
    if r.los is None:
        raise Skip
    ext = _extent(r.grid)
    cm = r.los * 100
    lim = max(2.0, float(np.nanpercentile(np.abs(cm), 99)))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), constrained_layout=True)
    _style(fig, axes, t)
    im = axes[0].imshow(cm, extent=ext, cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
    cb = fig.colorbar(im, ax=axes[0], shrink=0.8)
    cb.set_label("cm (red = toward the satellite, blue = away)", color=t["ink2"], fontsize=8)
    cb.ax.tick_params(colors=t["muted"], labelsize=7)
    _epicentre(axes[0], r, t)
    p = r.co_pair or {}
    _map_axes(axes[0], t, f"Ground shift {p.get('date1', '')} → {p.get('date2', '')}")
    im = axes[1].imshow(r.coh_co, extent=ext, cmap=_grey(t), vmin=0, vmax=1, interpolation="nearest")
    cb = fig.colorbar(im, ax=axes[1], shrink=0.8)
    cb.set_label("coherence (dark = the surface changed)", color=t["ink2"], fontsize=8)
    cb.ax.tick_params(colors=t["muted"], labelsize=7)
    _epicentre(axes[1], r, t)
    _map_axes(axes[1], t, "Coherence across the earthquake")
    return to_png(fig)


def eq_damage(r, theme="light"):
    """HH change in built-up areas across the earthquake, and the cells flagged as possible damage."""
    t = THEMES[theme]
    if r.damage is None or r.built is None or not (r.built >= 0.3).any():
        raise Skip
    ext = _extent(r.grid)
    fig, ax = plt.subplots(figsize=(7.2, 5.2), constrained_layout=True)
    _style(fig, ax, t)
    if r.ls is not None:
        from .terrain import hillshade

        ax.imshow(hillshade(r.ls.ref["dem"], r.grid.res), extent=ext, cmap="Greys_r", vmin=0, vmax=1,
                  interpolation="bilinear", alpha=0.6)
    town = r.built >= 0.3
    if r.hh_change is not None:
        im = ax.imshow(np.where(town, r.hh_change, np.nan), extent=ext, cmap="PuOr", vmin=-6, vmax=6,
                       interpolation="nearest")
        cb = fig.colorbar(im, ax=ax, shrink=0.8)
        cb.set_label("HH change in built-up land (dB)", color=t["ink2"], fontsize=8)
        cb.ax.tick_params(colors=t["muted"], labelsize=7)
    else:
        ax.imshow(np.where(town, 1.0, np.nan), extent=ext, cmap=LinearSegmentedColormap.from_list("b", ["#9ca3af"] * 2),
                  vmin=0, vmax=1, interpolation="nearest")
    ax.contour(r.damage.astype(float), levels=[0.5], colors=[SCAR], linewidths=1.4, extent=ext, origin="upper")
    _epicentre(ax, r, t)
    _map_axes(ax, t, f"Possible damage (red outline): {r.stats.get('damage_ha', 0):,.1f} ha")
    return to_png(fig)


QUAKE = {"motion": eq_motion, "damage": eq_damage}
