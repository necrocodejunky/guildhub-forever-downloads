"""CRS helpers and raster <-> world transforms."""

from __future__ import annotations

import math

import numpy as np
from affine import Affine
from pyproj import CRS, Transformer
from shapely.geometry import Polygon
import shapely

WGS84 = CRS.from_epsg(4326)
WEB_MERCATOR = CRS.from_epsg(3857)


def utm_crs_for(lon: float, lat: float) -> CRS:
    """Pick the WGS84 UTM zone CRS for a point (metric, low distortion for lots)."""
    zone = int((lon + 180) // 6) + 1
    epsg = (32600 if lat >= 0 else 32700) + zone
    return CRS.from_epsg(epsg)


def reproject_geom(geom, src: CRS, dst: CRS):
    if CRS(src) == CRS(dst):
        return geom
    t = Transformer.from_crs(src, dst, always_xy=True)
    return shapely.transform(geom, lambda xy: np.column_stack(t.transform(xy[:, 0], xy[:, 1])))


def webmercator_gsd(zoom: int, lat: float, tile_size: int = 256) -> float:
    """Ground sample distance (m/pixel) of a Web-Mercator tile pyramid level at a latitude."""
    return 156543.03392804097 * math.cos(math.radians(lat)) / (2**zoom) * (256 / tile_size)


def zoom_for_gsd(target_gsd: float, lat: float, max_zoom: int) -> int:
    for z in range(0, max_zoom + 1):
        if webmercator_gsd(z, lat) <= target_gsd:
            return z
    return max_zoom


def apply_affine(T: Affine, x, y):
    """(col,row)->(x,y) for an affine transform; works on scalars and numpy arrays."""
    return T.a * x + T.b * y + T.c, T.d * x + T.e * y + T.f


def pixel_poly_to_world(pts_px: np.ndarray, transform: Affine) -> Polygon:
    """pts_px: (N,2) array of (col, row) float pixel coords -> Polygon in raster CRS."""
    xs, ys = apply_affine(transform, pts_px[:, 0], pts_px[:, 1])
    return Polygon(np.column_stack([xs, ys]))


def world_poly_to_pixel(poly: Polygon, transform: Affine) -> np.ndarray:
    inv = ~transform
    xs, ys = poly.exterior.coords.xy
    cols, rows = apply_affine(inv, np.asarray(xs), np.asarray(ys))
    return np.column_stack([cols, rows])


def raster_gsd(transform: Affine) -> float:
    """Mean ground pixel size of a north-up (or rotated) affine in CRS units."""
    return float(math.sqrt(abs(transform.a * transform.e - transform.b * transform.d)))
