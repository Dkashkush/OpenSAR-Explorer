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

Two cell sizes. The level is learned on cells of 40 m, where speckle hardly matters. The water itself is mapped on cells
of 20 m, because a channel 60 m wide is mixed with its bright banks in a 40 m cell. Dry sand and smooth crops can be just
under the level too, but real water also has a core at least 2.5 dB darker. So a dark cell counts only near such a core
(40 m), and a patch only from 0.4 ha on.

Flooded vegetation. Under trees or tall crops standing in water, the L-band wave bounces off the water and then
the stems back to the satellite ("double bounce"), so HH gets brighter, not darker. NISAR can see this; C-band
Sentinel-1 mostly cannot. Growing crops also brighten HH, but they brighten HV (volume scattering from leaves) as
much or more, while double bounce raises HH far more than HV. So a cell is reported as possible flooded vegetation
only when, on vegetated land near open water that day, HH rises by at least ``rise_db`` above its dry level AND
HH rises at least ``ratio_rise_db`` more than HV does (a weaker signal than open water, labelled as such).
Low plants standing in water (grass, reeds, floating plants, drowned crops) do the opposite: the wave passes between
them and both HH and HV drop, though less than over open water. See ``water_under_plants``.

Floods. Water that is not normally there: not water on the driest image of the period (the reference), and not
permanent water in the JRC record. On a floodplain this includes the seasonal spreading of the river, which is
what a monsoon flood is.

Rice planting. Farmers fill rice fields with water for planting, and the fields go as dark as in a flood. The images
that follow tell the two apart: the young crop's upright stems stand in water and send HH straight back, so HH rises
within weeks to far above HV. After a flood it only returns to where it was. Such fields are counted apart.

Several tracks. NISAR comes back over the same track every 12 days; neighbouring tracks see the same ground on other days,
from another side and at another angle, which changes the brightness of everything. So each track is judged by itself: its
own water level, its own driest image, its own look at the crops. Only what follows from it is put together.
"""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass

import numpy as np

from ..biomass.analysis import separate, spatial_blocks

__all__ = ["WaterCheck", "as_dark_as_open_water", "check_image", "clean", "common_levels", "crop_after", "despeckle",
           "drier_images", "duration_days", "flooded_vegetation", "from_steps", "in_steps", "map_water", "median_db", "new_water", "ordinary_error",
           "patches", "planted", "reference_classes", "reference_index", "rice_planting", "score", "spatial_blocks",
           "stable_thresholds", "unusable", "water_maps", "water_under_plants"]

SQUARE = np.ones((3, 3), bool)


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


CONTRAST = 0.5  # an image needs this share of the usual contrast between dry land and water


def unusable(checks: list[WaterCheck | None]) -> np.ndarray:
    """The images on which water hardly differs from land: strong wind or heavy rain had roughened it. On 22 August 2026 the
    Brahmaputra was 7 dB brighter than usual, only 3 dB darker than the land (usually 11); taken for a dry day, such an
    image would spoil the comparison with all the others."""
    gap = np.array([c.land_db - c.water_db if c is not None else np.nan for c in checks], dtype="float64")
    if np.isfinite(gap).sum() < 3:
        return np.zeros(len(checks), bool)
    return np.nan_to_num(gap, nan=np.inf) < CONTRAST * np.nanmedian(gap)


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
    """Wide open water per image (HH below that image's level, only patches three cells wide): a quick, cautious map to
    choose the driest image and the drier ones. ``map_water`` makes the maps that count."""
    return clean(np.isfinite(cube_hh_db) & (cube_hh_db < levels[:, None, None]))


# ---------------------------------------------------------------------- mapping water on small cells
CORE_DB = 2.5  # real water has a core at least this much darker than the level; dry sand and smooth crops do not
CORE_REACH_M = 40.0  # a cell between the level and the core counts within this distance of the core
PATCH_HA, CORE_HA = 0.4, 0.2  # the smallest patch of water, and how much of it must be core
LEVEL_SURE_DB = 0.5  # how well the level is known: the flood's size is also given for a level this much lower and higher
LOOKS_20M = 10.0  # speckle of a 20 m cell of NISAR GCOV, as equivalent looks; larger cells average more


def strips(rows: int, around: int, at_once: int = 400):
    """The rows of a map in strips, to need little memory: the rows to work on, with ``around`` more on either side where
    there are any (as far as the result of a cell depends on others), and which rows of that result to keep."""
    for a in range(0, rows, at_once):
        b, begin = min(a + at_once, rows), max(a - around, 0)
        yield slice(begin, min(b + around, rows)), slice(a - begin, b - begin)


def despeckle(db: np.ndarray, cell_m: float) -> np.ndarray:
    """A 3 x 3 Lee filter (dB in, dB out): even ground is smoothed, while edges and narrow channels stay sharp."""
    return np.concatenate([_lee(db[rows], cell_m)[keep] for rows, keep in strips(len(db), 2)])


def _lee(db: np.ndarray, cell_m: float) -> np.ndarray:
    from scipy.ndimage import uniform_filter

    ok = np.isfinite(db)
    p = np.where(ok, 10 ** (np.where(ok, db, 0).astype("float32") / 10), 0)
    n = np.maximum(uniform_filter(ok.astype("float32"), 3), 1e-6)
    mean = uniform_filter(p, 3) / n
    spread = np.maximum(uniform_filter(p * p, 3) / n - mean**2, 0) / np.maximum(mean**2, 1e-12)
    noise = 1 / (LOOKS_20M * (cell_m / 20) ** 2)
    keep = np.clip((spread - noise) / np.maximum(spread * (1 + noise), 1e-12), 0, 1)
    return np.where(ok, 10 * np.log10(np.maximum(mean + keep * (p - mean), 1e-6)), np.nan).astype("float32")


STEPS = np.array([-CORE_DB - LEVEL_SURE_DB, -CORE_DB, -CORE_DB + LEVEL_SURE_DB, -LEVEL_SURE_DB, 0, LEVEL_SURE_DB])


def in_steps(img_db: np.ndarray, level: float) -> np.ndarray:
    """All that the water maps for this level, and for one a little lower or higher, need to know about an image: between
    which of the limits (``STEPS`` around the level) each cell lies. One byte per cell."""
    out = np.zeros(img_db.shape, "uint8")
    for step in STEPS:
        out += ~(img_db < level + step)  # a gap counts as bright, like in the maps
    return out


def from_steps(steps: np.ndarray, level: float) -> np.ndarray:
    """An image that gives the same water maps as the one ``in_steps`` was made from."""
    middle = np.concatenate([[STEPS[0] - 1], (STEPS[1:] + STEPS[:-1]) / 2, [STEPS[-1] + 1]])
    return (level + middle).astype("float32")[steps]


def patches(mask: np.ndarray, core: np.ndarray, cell_m: float) -> np.ndarray:
    """The patches of ``mask`` of at least ``PATCH_HA`` with at least ``CORE_HA`` of ``core`` in them."""
    from scipy import ndimage

    lab, n = ndimage.label(mask, structure=SQUARE)
    if n == 0:
        return np.zeros(mask.shape, bool)
    ha = cell_m**2 / 1e4 * (1 + 1e-9)
    size, inner = np.bincount(lab.ravel()), np.bincount(lab[core & mask], minlength=n + 1)
    keep = (size * ha >= PATCH_HA) & (inner * ha >= CORE_HA)
    keep[0] = False
    return keep[lab]


def map_water(hh_db: np.ndarray, level: float, cell_m: float) -> np.ndarray:
    """Water on one despeckled image: dark cells (below ``level``) near a clearly dark core, in patches from 0.4 ha on."""
    from scipy.ndimage import binary_dilation

    dark, core = hh_db < level, hh_db < level - CORE_DB  # comparisons with NaN are False
    near = binary_dilation(core, structure=SQUARE, iterations=max(1, round(CORE_REACH_M / cell_m)), mask=dark)
    return patches(near, core, cell_m)


def new_water(now: np.ndarray, normal: np.ndarray, core: np.ndarray, cell_m: float) -> np.ndarray:
    """Water that is not normally there. Rims one cell wide along the normal water are left out: a river's edge moves by
    a cell from image to image without a flood."""
    from scipy.ndimage import binary_dilation, binary_opening

    new = now & ~normal
    rim = new & ~binary_opening(new, structure=np.ones((2, 2), bool)) & binary_dilation(normal, structure=SQUARE)
    return patches(new & ~rim, core, cell_m)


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


def as_dark_as_open_water(img_db: np.ndarray, water: np.ndarray, permanent: np.ndarray,
                          tol_db: float = OPEN_WATER_DB) -> np.ndarray | None:
    """The cells of one image about as dark as its rivers and lakes; other water is shallow or patchy. None when the image
    shows too little known water to compare with."""
    img = img_db.astype("float32")  # maps may come in half precision
    known = img[permanent & water & np.isfinite(img)]
    return img <= np.median(known) + tol_db if known.size >= 100 else None


RICE_GAP_DB = 12.0  # HH this far above HV: upright stems standing in water
RICE_RISE_DB = 8.0  # ... and HH this far above its level while the field was under water
RICE_WAIT, RICE_WITHIN = 36, 120  # days after planting between which the crop shows


def _calm(a: np.ndarray) -> np.ndarray:
    """A 3 x 3 mean that skips gaps: less speckle."""
    from scipy.ndimage import uniform_filter

    ok = np.isfinite(a)
    n = uniform_filter(ok.astype("float32"), 3)
    return np.where(n > 0.3, uniform_filter(np.where(ok, a, 0).astype("float32"), 3) / np.maximum(n, 1e-3), np.nan)


def stems_in_water(hh_db: np.ndarray, hv_db: np.ndarray) -> np.ndarray:
    """Per image, where HH is so far above HV that upright stems must stand in water: a grown rice crop."""
    return np.stack([np.nan_to_num(_calm(a) - _calm(b), nan=-99) >= RICE_GAP_DB for a, b in zip(hh_db, hv_db)])


def crop_after(hh_db: np.ndarray, hv_db: np.ndarray, dates: list,
               cropland: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """For each image, the cells on which a young rice crop shows up afterwards, and whether that can be told at all.

    An image can be judged only when another follows 36 to 120 days later. A cell that showed such a crop before was a
    standing crop, and does not count: if it goes dark it really went under. All images must be of one track."""
    t = np.array([np.datetime64(d, "D").astype("int64") for d in dates])
    hh, stems = np.stack([_calm(a) for a in hh_db]), stems_in_water(hh_db, hv_db)
    grew, judged = np.zeros(hh.shape, bool), np.zeros(len(t), bool)
    for k in range(len(t)):
        after = np.flatnonzero((t > t[k]) & (t <= t[k] + RICE_WITHIN))
        judged[k] = len(after) > 0 and t[after[-1]] - t[k] >= RICE_WAIT
        if judged[k]:
            for j in after:
                grew[k] |= stems[j] & (np.nan_to_num(hh[j] - hh[k], nan=-99) >= RICE_RISE_DB)
            grew[k] &= ~stems[:k].any(axis=0)
            if cropland is not None:
                grew[k] &= cropland
    return grew, judged


def planted(grew: np.ndarray, under: np.ndarray, cells: int = 5) -> np.ndarray:
    """The cells under water that were fields being planted: the majority of the water around them, within ``cells`` x
    ``cells``, turned into a crop."""
    from scipy.ndimage import uniform_filter

    near = uniform_filter((grew & under).astype("float32"), cells)
    return under & (near > 1e-6) & (near >= 0.5 * uniform_filter(under.astype("float32"), cells))


def rice_planting(hh_db: np.ndarray, hv_db: np.ndarray, flood: np.ndarray, dates: list,
                  cropland: np.ndarray | None = None, cells: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Flood cells that were fields being planted with rice, and the images for which that can be told.

    Checked against Sentinel-2 photographs of the 2026 monsoon. On the Kosi plain (Bihar) this takes out 349 of the
    386 km² of "flood" of 26 July: bare fields on 25 July, green on 19 August, harvested by 12 November. Around Morigaon
    (Assam), where the camera saw a real flood in August, one track by itself takes out 49 of 300 km². Rice is sown thinly
    there, and the track that looks from the other side sees another 57 km² of it: green in September and harvested by late
    November like the rest. That is why the tracks share what they know about rice (``RICE_SHARED``).
    """
    grew, judged = crop_after(hh_db, hv_db, dates, cropland)
    return np.stack([planted(g, f, cells) if j else np.zeros_like(f) for g, f, j in zip(grew, flood, judged)]), judged


RICE_SHARED = 24  # days: a field that one track saw being planted was not flooded on another track's image this close to it


PLANTS_DROP_HH, PLANTS_DROP_HV = 3.0, 2.0  # how far both channels fall below the dry images when plants stand in water
PLANTS_BEFORE_DB = 2.0  # ... and HH below the brightest earlier image: bare fields before the growing season do not
PLANTS_OVER_DB = 3.0  # at most this far above the water level: drier or taller plants are brighter
PLANTS_REACH_M = 200.0  # from mapped water


def water_under_plants(hh_db: np.ndarray, hv_db: np.ndarray, levels: np.ndarray, water: np.ndarray, drier: np.ndarray,
                       cell_m: float) -> np.ndarray:
    """Possible water between low plants, shape (date, y, x): both channels fell, but not as far as over open water.
    ``water`` is the share (0-1) of each cell that is mapped as water; only cells without any are looked at.

    A weak sign. Against Sentinel-2 photographs of July to September 2026, 29-54 % of these cells were wet around Morigaon,
    where the limits were chosen, and 27-63 % on the Kosi: together about half, against a quarter of the other land within
    200 m of water (wet: water, or a moisture index at least as high as the greenness, the test for flooded rice of Xiao et
    al. 2005). The first image has nothing earlier to compare with. Rice fields must be taken out afterwards
    (``rice_planting``).
    """
    from scipy.ndimage import binary_opening, distance_transform_edt

    calm_hh, calm_hv = (np.stack([_calm(a) for a in cube]) for cube in (hh_db, hv_db))
    dry_hh, dry_hv, stems = median_db(calm_hh[drier]), median_db(calm_hv[drier]), stems_in_water(hh_db, hv_db)
    out, highest = np.zeros(water.shape, bool), calm_hh[0]
    for k in range(1, len(out)):
        wet = water[k] >= 0.5
        if wet.any():
            land = water[k] == 0
            hh, hv = (_calm(np.where(land, a[k], np.nan)) for a in (hh_db, hv_db))  # water beside it must not darken it
            with np.errstate(invalid="ignore"):
                fell = land & ((dry_hh - hh >= PLANTS_DROP_HH) & (dry_hv - hv >= PLANTS_DROP_HV)
                               & (highest - hh >= PLANTS_BEFORE_DB) & (hh < levels[k] + PLANTS_OVER_DB))
            fell &= (distance_transform_edt(~wet) * cell_m <= PLANTS_REACH_M) & ~stems[:k].any(axis=0)
            out[k] = fell & binary_opening(fell | ~land, structure=np.ones((2, 2), bool))  # no single cells
        highest = np.fmax(highest, calm_hh[k])
    return out


def ordinary_error(water_share: np.ndarray, drier: np.ndarray, never_wet: np.ndarray) -> float:
    """Share of never-wet land that looks like water by mistake on an ordinary image: the worst of the drier ones.
    ``water_share`` is the share of each cell under water, 0-1."""
    return max((float(w[never_wet].mean()) for w in water_share[drier]), default=0.0) if never_wet.any() else 0.0


def days_per_image(dates: list) -> np.ndarray:
    """How many days each image stands for: half the gap to each neighbouring image (an image stands for the time
    around it)."""
    t = np.array([np.datetime64(d, "D").astype("int64") for d in dates], dtype="float64")
    w = np.zeros(t.size)
    w[:-1] += np.diff(t) / 2
    w[1:] += np.diff(t) / 2
    return w


def duration_days(flags: np.ndarray, dates: list) -> np.ndarray:
    """Days each cell was seen flooded; cells never flagged get 0."""
    out = np.zeros(np.shape(flags[0]), "float32")
    for f, w in zip(flags, days_per_image(dates)):
        out[f] += w
    return out


def median_db(cube_db: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(cube_db, axis=0)
