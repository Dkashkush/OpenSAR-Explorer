# Copyright (c) 2026 Deepa Kumari. All rights reserved. See LICENSE.
"""Terrain for the landslide and earthquake tools: elevation from the Copernicus DEM GLO-30 and slope from it.

Copernicus DEM GLO-30 (30 m, 2011-2015 TanDEM-X mission) is published as one cloud-optimised GeoTIFF per 1-degree
tile on AWS, named by the tile's lower-left corner. Only the part over the area is read. Free of charge; licence:
"produced using Copernicus WorldDEM-30 (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH 2014-2018
provided under COPERNICUS by the European Union and ESA; all rights reserved" (re-use and redistribution allowed).
"""

from __future__ import annotations

import math

import numpy as np

from .reference import Grid, to_grid

__all__ = ["CITATION", "dem_tiles", "dem_urls", "elevation", "hillshade", "slope_deg"]

DEM_URL = ("https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_{tile}_00_DEM/"
           "Copernicus_DSM_COG_10_{tile}_00_DEM.tif")
CITATION = ("Copernicus DEM GLO-30 (European Space Agency, 2021), produced using Copernicus WorldDEM-30 "
            "(c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by "
            "the European Union and ESA. Accessed via the AWS Open Data Registry.")


def dem_tiles(bounds) -> list[str]:
    """'N11_00_E076' style names of the 1-degree tiles covering (west, south, east, north)."""
    w, s, e, n = bounds
    out = []
    for lat in range(math.floor(s), math.ceil(n)):
        for lon in range(math.floor(w), math.ceil(e)):
            ns, ew = ("N" if lat >= 0 else "S"), ("E" if lon >= 0 else "W")
            out.append(f"{ns}{abs(lat):02d}_00_{ew}{abs(lon):03d}")
    return out


def dem_urls(bounds) -> list[str]:
    return [DEM_URL.format(tile=t) for t in dem_tiles(bounds)]


def elevation(grid: Grid, files=None) -> np.ndarray:
    """Mean height of each cell (m above the EGM2008 geoid)."""
    return to_grid(files or dem_urls(grid.lonlat_bounds(0.01)), grid, "average")


def slope_deg(dem: np.ndarray, res: float) -> np.ndarray:
    """Steepest slope of each cell in degrees (central differences; NaN where the DEM has no data)."""
    gy, gx = np.gradient(dem.astype("float64"), res)
    return np.degrees(np.arctan(np.hypot(gx, gy))).astype("float32")


def hillshade(dem: np.ndarray, res: float, azimuth: float = 315.0, altitude: float = 45.0) -> np.ndarray:
    """Shaded relief (0-1) lit from the north-west, for map backgrounds."""
    gy, gx = np.gradient(np.nan_to_num(dem.astype("float64"), nan=float(np.nanmean(dem))), res)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az, alt = np.radians(360 - azimuth + 90), np.radians(altitude)
    shade = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    return np.clip(shade, 0, 1).astype("float32")
