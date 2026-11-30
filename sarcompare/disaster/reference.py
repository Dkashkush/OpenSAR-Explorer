# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Reference data for flood mapping, read over the area only and put on the analysis grid.

* JRC Global Surface Water v1.4 (Pekel et al. 2016, 1984-2021): how often each 30 m pixel was water. Water that is
  almost always there is the river or lake itself, not a flood; it also trains and checks the water detection.
  10-degree tiles named by their top-left corner (``occurrence_90E_30Nv1_4_2021.tif`` covers 90-100 E, 20-30 N);
  values 0-100 %, 255 = no data. Copernicus programme data, free of charge without restriction of use.
* High Resolution Settlement Layer (HRSL, Meta Data for Good and CIESIN, Columbia University): people per
  ~30 m cell, as regional cloud-optimised GeoTIFFs listed in one global index (a VRT). The index is read here and
  only the tiles under the area are opened (GDAL is told to open .tif files only, which keeps it from listing
  folders on the server). CC BY 4.0.
* ESA WorldCover 2021 (shared with the Forests module): cropland, built-up, trees, wetland.
"""

from __future__ import annotations

import numpy as np

from ..biomass.reference import Grid, _tens, to_grid, worldcover

__all__ = ["CITATIONS", "Grid", "hrsl_urls", "jrc_tiles", "jrc_urls", "occurrence", "population", "to_grid",
           "worldcover"]

JRC_URL = ("https://storage.googleapis.com/global-surface-water/downloads2021/occurrence/"
           "occurrence_{tile}v1_4_2021.tif")
HRSL_URL = "https://dataforgood-fb-data.s3.amazonaws.com/hrsl-cogs/hrsl_general/hrsl_general-latest.vrt"

CITATIONS = {
    "jrc": ("Pekel, J.-F., Cottam, A., Gorelick, N. & Belward, A. S. (2016). High-resolution mapping of global "
            "surface water and its long-term changes. Nature 540, 418-422. Data: JRC Global Surface Water v1.4 "
            "(1984-2021), Copernicus programme."),
    "hrsl": ("Facebook Connectivity Lab and Center for International Earth Science Information Network (CIESIN), "
             "Columbia University (2016). High Resolution Settlement Layer (HRSL), via Data for Good at Meta. "
             "CC BY 4.0."),
}


def jrc_tiles(bounds) -> list[str]:
    """'90E_30N' style names of the 10-degree JRC tiles covering ``bounds`` (top-left corner naming)."""
    def lon(v):
        return f"{abs(v)}{'E' if v >= 0 else 'W'}"

    def lat(v):
        return f"{abs(v)}{'N' if v >= 0 else 'S'}"

    return [f"{lon(left)}_{lat(top)}" for top, left in _tens(bounds)]


def jrc_urls(bounds) -> list[str]:
    return [JRC_URL.format(tile=t) for t in jrc_tiles(bounds)]


def occurrence(grid: Grid, files=None) -> np.ndarray:
    """Share of 1984-2021 observations with water (0-100 %) per cell; NaN where JRC has no data."""
    sources = files or jrc_urls(grid.lonlat_bounds(0.01))
    return to_grid(sources, grid, "average", transform=lambda a: np.where(a == 255, np.nan, a), nodata=255)


_HRSL_INDEX: list | None = None


def _hrsl_index(timeout: float = 60) -> list[tuple[str, tuple[float, float, float, float]]]:
    """(tile URL, (west, south, east, north)) for every HRSL tile, in index order (later tiles win)."""
    global _HRSL_INDEX
    if _HRSL_INDEX is None:
        import xml.etree.ElementTree as ET

        import requests

        resp = requests.get(HRSL_URL, timeout=timeout)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        gt = [float(v) for v in root.findtext("GeoTransform").split(",")]
        base = HRSL_URL.rsplit("/", 1)[0]
        tiles = []
        for src in root.iter("ComplexSource"):
            name, dst = src.findtext("SourceFilename"), src.find("DstRect")
            if not name or dst is None:
                continue
            x0, y0 = float(dst.get("xOff")), float(dst.get("yOff"))
            nx, ny = float(dst.get("xSize")), float(dst.get("ySize"))
            w, n = gt[0] + x0 * gt[1], gt[3] + y0 * gt[5]
            tiles.append((f"{base}/{name}", (w, n + ny * gt[5], w + nx * gt[1], n)))
        _HRSL_INDEX = tiles
    return _HRSL_INDEX


def hrsl_urls(bounds) -> list[str]:
    """HRSL tiles under (west, south, east, north), the one the index puts on top first."""
    w, s, e, n = bounds
    hits = [u for u, (tw, ts, te, tn) in _hrsl_index() if tw < e and te > w and ts < n and tn > s]
    return hits[::-1]


def population(grid: Grid, files=None) -> np.ndarray:
    """People per analysis cell (HRSL counts summed onto the grid; 0 where nobody lives)."""
    if files:
        sources = files
    else:
        try:
            sources = hrsl_urls(grid.lonlat_bounds(0.01))
        except Exception as e:  # network or index format
            raise OSError(f"the HRSL tile index could not be read: {e}") from e
        if not sources:
            raise OSError("HRSL has no tile over this area")
    pop = to_grid(sources, grid, "sum")
    return np.nan_to_num(pop, nan=0.0)

