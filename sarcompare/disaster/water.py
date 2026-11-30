# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Water and floods from NISAR backscatter.

Open water. Calm water reflects the radar wave away like a mirror, so it is the darkest surface in a co-polarised
(HH) image, typically 8-15 dB darker than land. The HH level separating water from land is learned for each image
over the area itself: water = cells the JRC Global Surface Water record shows as (nearly) always water, land =
cells it never saw wet. The level is chosen on 70 % of the area (2 km blocks) and checked on the other 30 %, so
every run reports how well it finds known water and how often it calls dry land wet. Wind and rain roughen water
and brighten it; per-image levels follow that, within limits.

Flooded vegetation. Under trees or tall crops standing in water, the L-band wave bounces off the water and then
the stems back to the satellite ("double bounce"), so HH gets brighter, not darker. NISAR can see this; C-band
Sentinel-1 mostly cannot. Cells whose HH rises by at least ``rise_db`` above their dry level, on vegetated land,
are reported as possible flooded vegetation (a weaker signal than open water, labelled as such).

Floods. Water that is not normally there: not water on the driest image of the period (the reference), and not
permanent water in the JRC record. On a floodplain this includes the seasonal spreading of the river, which is
what a monsoon flood is.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass

import numpy as np

from ..biomass.analysis import separate, spatial_blocks

__all__ = ["WaterCheck", "check_image", "clean", "drier_images", "duration_days", "flooded_vegetation", "floods",
           "median_db",
           "reference_classes", "reference_index", "spatial_blocks", "stable_thresholds", "water_maps"]


@dataclass
class WaterCheck:
    """How well an image's HH level separates known water from dry land, on held-out blocks."""

    threshold_db: float
    water_db: float  # median HH of the known-water cells
    land_db: float  # median HH of the never-wet cells
    detection: float  # share of known water found
    false_alarm: float  # share of dry land called water
    balanced_accuracy: float
    n_water: int
    n_land: int

    def to_dict(self) -> dict:
        return asdict(self)


def reference_classes(occ: np.ndarray, wc: dict | None, min_cells: int = 100) -> tuple[np.ndarray, np.ndarray, int]:
    """(known water, dry land, occurrence level used): water = JRC occurrence at or above a level that starts at 90 %
    and is lowered (to 50 % at most) until enough cells qualify, for braided rivers whose channels move; dry land =
    never seen wet, and not water, wetland or mangrove in WorldCover."""
    occ = np.asarray(occ, dtype="float64")
    level = 90
    water = np.zeros(occ.shape, bool)
    for level in (90, 80, 70, 60, 50):
        water = np.nan_to_num(occ) >= level
        if water.sum() >= min_cells:
            break
    land = np.isfinite(occ) & (occ <= 0)
    if wc is not None:
        wet = np.nan_to_num(wc.get("water", 0)) + np.nan_to_num(wc.get("mangrove", 0))
        land &= wet < 0.05
    return water, land, level


def check_image(hh_db: np.ndarray, water: np.ndarray, land: np.ndarray, test: np.ndarray) -> WaterCheck | None:
    sep = separate(hh_db, land, water, test, "JRC")  # 'forest' = the bright class (land), 'cleared' = water
    if sep is None:
        return None
    return WaterCheck(sep.threshold_db, sep.cleared_db, sep.forest_db, sep.detection, sep.false_alarm,
                      sep.balanced_accuracy, sep.n_cleared, sep.n_forest)


def stable_thresholds(checks: list[WaterCheck | None], max_shift_db: float = 2.0) -> tuple[np.ndarray, float]:
    """One HH level per image: each image's own, kept within ``max_shift_db`` of the median over the images (an image
    with too little known water or land uses the median). Returns (levels, median)."""
    own = np.array([c.threshold_db if c is not None else np.nan for c in checks], dtype="float64")
    if not np.isfinite(own).any():
        raise ValueError("no image has enough known water and dry land to learn the water level")
    med = float(np.nanmedian(own))
    levels = np.where(np.isfinite(own), np.clip(own, med - max_shift_db, med + max_shift_db), med)
    return levels, med


def water_maps(cube_hh_db: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Open water per image (HH below that image's level, speckle cleaned); False where there is no data. Water
    narrower than two cells is not mapped reliably at this cell size."""
    return clean(np.isfinite(cube_hh_db) & (cube_hh_db < levels[:, None, None]))


def reference_index(water: np.ndarray, valid: np.ndarray) -> int:
    """The driest image: the smallest share of water among the cells valid in every image."""
    common = valid.all(axis=0)
    if not common.any():
        common = valid.any(axis=0)
    shares = [float(w[common].mean()) for w in water]
    return int(np.argmin(shares))


def flooded_vegetation(cube_hh_db: np.ndarray, dry: np.ndarray, vegetated: np.ndarray, open_water: np.ndarray,
                       rise_db: float = 3.0) -> np.ndarray:
    """Possible flooded vegetation per image: vegetated cells whose HH is at least ``rise_db`` above their dry level
    (the median of the drier images ``dry``, which keeps radar speckle from one image out of the baseline), and not
    open water."""
    baseline = median_db(cube_hh_db[dry])
    rise = cube_hh_db - baseline[None]
    return clean(vegetated[None] & np.isfinite(rise) & (rise >= rise_db) & ~open_water)


def clean(maps: np.ndarray, size: int = 3) -> np.ndarray:
    """Remove isolated cells and one-cell slivers (radar speckle at water edges) from each image's map, keeping
    real patches whole (morphological opening)."""
    from scipy import ndimage

    st = np.ones((size, size), bool)
    return np.stack([ndimage.binary_opening(m, structure=st) for m in maps])


def drier_images(water: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """The images with no more water than the median image: the baseline for brightening under vegetation."""
    common = valid.all(axis=0)
    if not common.any():
        common = valid.any(axis=0)
    shares = np.array([float(w[common].mean()) for w in water])
    return shares <= np.median(shares)


def floods(water: np.ndarray, ref: int, permanent: np.ndarray) -> np.ndarray:
    """Flood water per image: water now, not water on the reference image, not permanent water (speckle cleaned)."""
    normal = water[ref] | permanent
    return clean(water & ~normal[None])


def duration_days(flags: np.ndarray, dates: list) -> np.ndarray:
    """Days each cell was seen flooded: for each flagged image, half the gap to each neighbouring image (an image
    stands for the time around it). Cells never flagged get 0."""
    t = np.array([np.datetime64(d, "D").astype("int64") for d in dates], dtype="float64")
    if t.size == 1:
        w = np.array([0.0])
    else:
        gaps = np.diff(t)
        w = np.zeros(t.size)
        w[:-1] += gaps / 2
        w[1:] += gaps / 2
    return np.tensordot(w, flags.astype("float32"), axes=1)


def median_db(cube_db: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(cube_db, axis=0)
