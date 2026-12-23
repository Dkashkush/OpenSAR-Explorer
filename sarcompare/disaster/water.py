# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Water and floods from NISAR backscatter.

Open water. Calm water reflects the radar wave away like a mirror, so it is the darkest surface in a co-polarised
(HH) image, typically 8-15 dB darker than land. The HH level separating water from land is learned for each image
over the area itself: water = cells the JRC Global Surface Water record shows as (nearly) always water, land =
cells it never saw wet. The level is chosen on 70 % of the area (2 km blocks) and checked on the other 30 %, so
every run reports how well it finds known water and how often it calls dry land wet. The level is also kept low
enough that at most 3 % of never-wet land falls under it (smooth bare fields and wet soil can be nearly as dark as
water; when crops make the rest of the land bright, the best-separating level drifts up into them).

One level for the whole period is learned from the drier half of the images: on a flood day, land the JRC record
never saw wet may really be under water, and learning from that day would push the level down and hide the flood.
Each image then moves that level by at most 1 dB, following how its known water compares (wind and rain roughen
water and brighten it).

Flooded vegetation. Under trees or tall crops standing in water, the L-band wave bounces off the water and then
the stems back to the satellite ("double bounce"), so HH gets brighter, not darker. NISAR can see this; C-band
Sentinel-1 mostly cannot. Growing crops also brighten HH, but they brighten HV (volume scattering from leaves) as
much or more, while double bounce raises HH far more than HV. So a cell is reported as possible flooded vegetation
only when, on vegetated land near open water that day, HH rises by at least ``rise_db`` above its dry level AND
HH rises at least ``ratio_rise_db`` more than HV does (a weaker signal than open water, labelled as such).

Floods. Water that is not normally there: not water on the driest image of the period (the reference), and not
permanent water in the JRC record. On a floodplain this includes the seasonal spreading of the river, which is
what a monsoon flood is.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass

import numpy as np

from ..biomass.analysis import separate, spatial_blocks

__all__ = ["WaterCheck", "check_image", "clean", "common_levels", "drier_images", "duration_days", "flooded_vegetation",
           "floods", "median_db", "open_water", "score",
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


def check_image(hh_db: np.ndarray, water: np.ndarray, land: np.ndarray, test: np.ndarray,
                max_false_alarm: float = 0.03) -> WaterCheck | None:
    """Learn the water level on the training blocks and score it on the held-out ones. The best-separating level is
    lowered, when needed, until at most ``max_false_alarm`` of the training dry land is under it (never below the
    median of known water, so at least about half of it is still found)."""
    sep = separate(hh_db, land, water, test, "JRC")  # 'forest' = the bright class (land), 'cleared' = water
    if sep is None:
        return None
    ok_l, ok_w = land & np.isfinite(hh_db), water & np.isfinite(hh_db)
    train_l = hh_db[ok_l & ~test]
    if train_l.size < 10:
        train_l = hh_db[ok_l]
    thr = min(sep.threshold_db, max(float(np.percentile(train_l, 100 * max_false_alarm)), sep.cleared_db))
    te_l, te_w = hh_db[ok_l & test], hh_db[ok_w & test]
    if te_l.size < 10 or te_w.size < 10:
        te_l, te_w = hh_db[ok_l], hh_db[ok_w]
    det, fa = float(np.mean(te_w < thr)), float(np.mean(te_l < thr))
    return WaterCheck(thr, sep.cleared_db, sep.forest_db, det, fa, (det + 1 - fa) / 2, sep.n_cleared, sep.n_forest)


def stable_thresholds(checks: list[WaterCheck | None], max_shift_db: float = 1.0) -> tuple[np.ndarray, float]:
    """One HH level per image: each image's own, kept within ``max_shift_db`` of the median over the images (an image
    with too little known water or land uses the median). Returns (levels, median)."""
    own = np.array([c.threshold_db if c is not None else np.nan for c in checks], dtype="float64")
    if not np.isfinite(own).any():
        raise ValueError("no image has enough known water and dry land to learn the water level")
    med = float(np.nanmedian(own))
    levels = np.where(np.isfinite(own), np.clip(own, med - max_shift_db, med + max_shift_db), med)
    return levels, med


def common_levels(cube_hh_db: np.ndarray, checks: list[WaterCheck | None], known_water: np.ndarray,
                  max_shift_db: float = 1.0) -> tuple[np.ndarray, float, np.ndarray]:
    """One HH water level per image: the median of the images' own levels over the drier half of the images (chosen
    with a provisional common level), moved on each image by how much brighter or darker its known water is than
    usual, at most ``max_shift_db``. Returns (levels, base level, drier-image flags)."""
    own = np.array([c.threshold_db if c is not None else np.nan for c in checks], dtype="float64")
    if not np.isfinite(own).any():
        raise ValueError("no image has enough known water and dry land to learn the water level")
    provisional = float(np.nanmedian(own))
    valid = np.isfinite(cube_hh_db)
    drier = drier_images(water_maps(cube_hh_db, np.full(len(cube_hh_db), provisional)), valid)
    base = float(np.nanmedian(own[drier])) if np.isfinite(own[drier]).any() else provisional
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        wmed = np.array([np.nanmedian(img[known_water]) if known_water.any() else np.nan for img in cube_hh_db])
    usual = float(np.nanmedian(wmed[drier])) if np.isfinite(wmed[drier]).any() else np.nan
    shift = np.clip(np.nan_to_num(wmed - usual), -max_shift_db, max_shift_db)
    return base + shift, base, drier


def score(img_db: np.ndarray, level: float, water: np.ndarray, land: np.ndarray, test: np.ndarray,
          like: WaterCheck | None) -> WaterCheck | None:
    """The check of one image at the level actually used, on the held-out blocks."""
    if like is None:
        return None
    w, d = img_db[water & test & np.isfinite(img_db)], img_db[land & test & np.isfinite(img_db)]
    if w.size < 10 or d.size < 10:
        w, d = img_db[water & np.isfinite(img_db)], img_db[land & np.isfinite(img_db)]
    det, fa = float(np.mean(w < level)), float(np.mean(d < level))
    return WaterCheck(float(level), like.water_db, like.land_db, det, fa, (det + 1 - fa) / 2, like.n_water, like.n_land)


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
                       rise_db: float = 3.0, cube_hv_db: np.ndarray | None = None, ratio_rise_db: float = 2.0,
                       near_water: np.ndarray | None = None, near_cells: int = 25) -> np.ndarray:
    """Possible flooded vegetation per image: vegetated cells, not open water, whose HH is at least ``rise_db`` above
    their dry level (the median of the drier images ``dry``, which keeps radar speckle from one image out of the
    baseline). With HV (``cube_hv_db``), HH must also rise at least ``ratio_rise_db`` more than HV (double bounce,
    not crop growth). With ``near_water`` (per image, e.g. open water plus permanent water), the cell must be within
    ``near_cells`` cells of it."""
    from scipy import ndimage

    rise = cube_hh_db - median_db(cube_hh_db[dry])[None]
    flag = vegetated[None] & np.isfinite(rise) & (rise >= rise_db) & ~open_water
    if cube_hv_db is not None and np.isfinite(cube_hv_db).any():
        rise_hv = cube_hv_db - median_db(cube_hv_db[dry])[None]
        flag &= np.isfinite(rise_hv) & (rise - rise_hv >= ratio_rise_db)
    if near_water is not None:
        st = np.ones((3, 3), bool)
        flag &= np.stack([ndimage.binary_dilation(w, structure=st, iterations=near_cells) if w.any()
                          else np.zeros_like(w) for w in near_water])
    return clean(flag)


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


OPEN_WATER_DB = 3.0  # on NISAR's 2026 monsoon images of Morigaon, 91-98 % of river and lake cells lie this near their median


def open_water(cube_db: np.ndarray, water: np.ndarray, flood: np.ndarray, permanent: np.ndarray,
               tol_db: float = OPEN_WATER_DB) -> np.ndarray | None:
    """Flood cells about as dark as the rivers and lakes on the same image, shape (date, y, x).

    The other flood cells are shallow or patchy water. Around Morigaon in July 2026 this was mostly rice land at planting
    time: its echo then rose pass by pass until October, and photographs show it green by September and harvested in
    November. None when an image shows too little known water to compare with.
    """
    out = np.zeros_like(flood)
    for k, img in enumerate(cube_db):
        known = img[permanent & water[k] & np.isfinite(img)]
        if known.size < 100:
            return None
        out[k] = flood[k] & (img <= np.median(known) + tol_db)
    return out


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
