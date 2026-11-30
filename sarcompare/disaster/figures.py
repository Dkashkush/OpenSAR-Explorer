# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Figures for the flood module (light and dark themes, same look as the other modules)."""

from __future__ import annotations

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
    cube = r.co_pol
    ext = _extent(r.grid)
    lo, hi = _limits(cube[r.ref_index])
    peak = r.peak_index if r.peak_index is not None else r.ref_index
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7), constrained_layout=True)
    _style(fig, axes, t)
    for ax, k, title in ((axes[0], r.ref_index, f"Driest image, {r.dates[r.ref_index]}"),
                         (axes[1], peak, f"Largest flood, {r.dates[peak]}")):
        ax.imshow(cube[k], extent=ext, cmap=_grey(t), vmin=lo, vmax=hi, interpolation="nearest")
        w = np.where(r.water[k], 1.0, np.nan)
        ax.imshow(w, extent=ext, cmap=LinearSegmentedColormap.from_list("w", ["#3d8bfd", "#3d8bfd"]), vmin=0, vmax=1,
                  alpha=0.55, interpolation="nearest")
        _map_axes(ax, t, title + " (blue = water)")
    ax = axes[2]
    ax.imshow(cube[r.ref_index], extent=ext, cmap=_grey(t), vmin=lo, vmax=hi, interpolation="nearest", alpha=0.5)
    normal = r.permanent | r.water[r.ref_index]
    ax.imshow(np.where(normal, 1.0, np.nan), extent=ext,
              cmap=LinearSegmentedColormap.from_list("n", [NORMAL_WATER, NORMAL_WATER]), vmin=0, vmax=1,
              interpolation="nearest")
    if r.flooded_veg is not None and r.flooded_veg.any():
        ax.imshow(np.where(r.flooded_veg.any(axis=0) & ~r.flood.any(axis=0), 1.0, np.nan), extent=ext,
                  cmap=LinearSegmentedColormap.from_list("v", [FLOODED_VEG, FLOODED_VEG]), vmin=0, vmax=1,
                  interpolation="nearest")
    days = np.where(r.flood.any(axis=0), r.days, np.nan)
    vmax = max(12.0, float(np.nanmax(days)) if np.isfinite(days).any() else 12.0)
    im = ax.imshow(days, extent=ext, cmap=_blues(t), vmin=0, vmax=vmax, interpolation="nearest")
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("days flooded", color=t["ink2"], fontsize=8)
    cb.ax.tick_params(colors=t["muted"], labelsize=7)
    handles = [plt.Rectangle((0, 0), 1, 1, color=NORMAL_WATER, label="Normal water (river, lakes)"),
               plt.Rectangle((0, 0), 1, 1, color="#2f7be6", label="Flooded land (darker = longer)")]
    if r.flooded_veg is not None and r.flooded_veg.any():
        handles.append(plt.Rectangle((0, 0), 1, 1, color=FLOODED_VEG, label="Possible flooded vegetation"))
    leg = ax.legend(handles=handles, loc="lower left", fontsize=7, framealpha=0.85)
    leg.get_frame().set_facecolor(t["surface"])
    for txt in leg.get_texts():
        txt.set_color(t["ink2"])
    _map_axes(ax, t, "Flooded at least once in the period")
    return to_png(fig)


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
    width = max(2.0, min(8.0, float(np.median(np.diff([d.toordinal() for d in dates]))) * 0.6)) if len(dates) > 1 else 4
    for ax in axes:
        ax.set_facecolor(t["surface"])
        ax.grid(axis="y", color=t["grid"], lw=0.5)
        ax.set_axisbelow(True)
    axes[0].bar(dates, km2, width=width, color="#3d8bfd")
    axes[0].set_ylabel("flooded km²", fontsize=8)
    axes[0].set_title("Flooded land, image by image", fontsize=10, loc="left", color=t["ink"])
    peak = r.peak_index
    if peak is not None:
        axes[0].annotate("largest", (dates[peak], km2[peak]), xytext=(0, 4), textcoords="offset points",
                         ha="center", fontsize=7, color=t["ink2"])
    if has_people:
        axes[1].bar(dates, people, width=width, color="#c2410c")
        axes[1].set_ylabel("people living there", fontsize=8)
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
    img = r.co_pol[k]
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
