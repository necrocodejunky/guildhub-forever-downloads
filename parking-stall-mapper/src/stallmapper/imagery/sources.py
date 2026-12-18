"""Orthophoto ingestion from XYZ / WMTS / WMS / ArcGIS REST export / local GeoTIFF, with a
disk tile cache. Every source returns an RGB chip reprojected to the lot's UTM zone."""

from __future__ import annotations

import hashlib
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path

import mercantile
import numpy as np
import rasterio
import requests
from affine import Affine
from pyproj import CRS
from rasterio.warp import Resampling, calculate_default_transform, reproject
from rasterio.windows import from_bounds
from shapely.geometry import box

from ..config import ImageryConfig, ImagerySource
from ..geoutils import WEB_MERCATOR, WGS84, apply_affine, raster_gsd, reproject_geom, webmercator_gsd, zoom_for_gsd
from .gsd import GSDReport, validate_gsd

log = logging.getLogger(__name__)
UA = {"User-Agent": "stallmapper/0.1 (open-source parking research)"}


@dataclass
class Chip:
    rgb: np.ndarray  # (H, W, 3) uint8
    transform: Affine
    crs: CRS
    source: str
    gsd: GSDReport
    attribution: str = ""


class TileCache:
    def __init__(self, root: Path):
        self.root = Path(root)

    def path(self, source: str, key: str, ext: str) -> Path:
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in source)
        return self.root / safe / f"{key}.{ext}"

    def get_or_fetch(self, source: str, key: str, ext: str, url: str, params=None, delay=0.0) -> bytes:
        p = self.path(source, key, ext)
        if p.exists() and p.stat().st_size > 0:
            return p.read_bytes()
        r = requests.get(url, params=params, headers=UA, timeout=60)
        r.raise_for_status()
        ctype = r.headers.get("Content-Type", "")
        if "xml" in ctype or "json" in ctype or "html" in ctype:
            raise RuntimeError(f"{source}: service returned {ctype}: {r.text[:300]}")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(r.content)
        if delay:
            time.sleep(delay)
        return r.content


def _decode(img_bytes: bytes) -> np.ndarray:
    import cv2

    arr = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise RuntimeError("could not decode image")
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


def _format_tile_url(template: str, z: int, x: int, y: int) -> str:
    return (template.replace("{z}", str(z)).replace("{x}", str(x)).replace("{y}", str(y))
            .replace("{TileMatrix}", str(z)).replace("{TileCol}", str(x)).replace("{TileRow}", str(y))
            .replace("{-y}", str((2**z - 1) - y)))


def _is_placeholder(tile_bytes: list[bytes], mosaic: np.ndarray) -> bool:
    """Tile servers often answer missing deep zooms with 200 + a "no data" picture. Such tiles are
    byte-identical across the area, or nearly flat."""
    if len(tile_bytes) >= 4:
        _, counts = np.unique([hashlib.sha1(b).hexdigest() for b in tile_bytes], return_counts=True)
        if counts.max() >= 0.6 * len(tile_bytes):
            return True
    return float(mosaic.std()) < 4.0


def _fetch_xyz_level(src: ImagerySource, bbox_ll, z: int, cfg: ImageryConfig, cache: TileCache):
    tiles = list(mercantile.tiles(*bbox_ll, zooms=z))
    if len(tiles) > 400:
        raise RuntimeError(f"{len(tiles)} tiles needed at z{z}; shrink the AOI or lot")
    xs = [t.x for t in tiles]
    ys = [t.y for t in tiles]
    x0, y0 = min(xs), min(ys)
    nx, ny = max(xs) - x0 + 1, max(ys) - y0 + 1
    ts = None
    mosaic = None
    raw = []
    for t in tiles:
        url = _format_tile_url(src.url, t.z, t.x, t.y)
        data = cache.get_or_fetch(src.name, f"{t.z}/{t.x}/{t.y}", "img", url, delay=cfg.request_delay_s)
        raw.append(data)
        img = _decode(data)
        if ts is None:
            ts = img.shape[0]
            mosaic = np.zeros((ny * ts, nx * ts, 3), np.uint8)
        mosaic[(t.y - y0) * ts:(t.y - y0 + 1) * ts, (t.x - x0) * ts:(t.x - x0 + 1) * ts] = img[:ts, :ts]
    ul = mercantile.xy_bounds(mercantile.Tile(x0, y0, z))
    lr = mercantile.xy_bounds(mercantile.Tile(x0 + nx - 1, y0 + ny - 1, z))
    res = (lr.right - ul.left) / (nx * ts)
    transform = Affine(res, 0, ul.left, 0, -res, ul.top)
    return mosaic, transform, ts, raw


def fetch_xyz(src: ImagerySource, bbox_ll, cfg: ImageryConfig, cache: TileCache):
    """Fetch at the zoom that meets the target GSD; if the server only has placeholder tiles
    there, step down one zoom at a time (up to 4 levels) to the sharpest real imagery."""
    lat = (bbox_ll[1] + bbox_ll[3]) / 2
    z0 = zoom_for_gsd(cfg.target_gsd_m, lat, src.max_zoom)
    for z in range(z0, max(z0 - 5, 0), -1):
        mosaic, transform, ts, raw = _fetch_xyz_level(src, bbox_ll, z, cfg, cache)
        if not _is_placeholder(raw, mosaic):
            if z < z0:
                log.warning("%s: no imagery at z%d here; using z%d (%.1f cm/px)", src.name, z0, z,
                            webmercator_gsd(z, lat) * 100)
            nominal = webmercator_gsd(z, lat, tile_size=256) * (256 / ts)
            if src.native_gsd_m is not None:
                nominal = max(src.native_gsd_m, nominal)
            return mosaic, transform, WEB_MERCATOR, nominal
    raise RuntimeError(f"{src.name}: only placeholder tiles between z{z0} and z{max(z0 - 4, 1)}")


def _bbox_3857(bbox_ll):
    return reproject_geom(box(*bbox_ll), WGS84, WEB_MERCATOR).bounds


def fetch_wms(src: ImagerySource, bbox_ll, cfg: ImageryConfig, cache: TileCache):
    minx, miny, maxx, maxy = _bbox_3857(bbox_ll)
    lat = (bbox_ll[1] + bbox_ll[3]) / 2
    # Web Mercator metres are stretched by 1/cos(lat); request enough pixels for target GSD.
    res = cfg.target_gsd_m / math.cos(math.radians(lat))
    w = min(4096, int(math.ceil((maxx - minx) / res)))
    h = min(4096, int(math.ceil((maxy - miny) / res)))
    crs_key = "CRS" if src.wms_version.startswith("1.3") else "SRS"
    params = {
        "SERVICE": "WMS", "VERSION": src.wms_version, "REQUEST": "GetMap", "LAYERS": src.layers or "",
        "STYLES": "", crs_key: "EPSG:3857", "BBOX": f"{minx},{miny},{maxx},{maxy}",
        "WIDTH": w, "HEIGHT": h, "FORMAT": src.image_format,
    }
    key = hashlib.sha1(repr(sorted(params.items())).encode()).hexdigest()
    img = _decode(cache.get_or_fetch(src.name, key, "img", src.url, params=params, delay=cfg.request_delay_s))
    transform = Affine((maxx - minx) / w, 0, minx, 0, -(maxy - miny) / h, maxy)
    nominal = max(raster_gsd(transform) * math.cos(math.radians(lat)), src.native_gsd_m or 0)
    return img, transform, WEB_MERCATOR, nominal


def fetch_arcgis_export(src: ImagerySource, bbox_ll, cfg: ImageryConfig, cache: TileCache):
    """ArcGIS MapServer/ImageServer `export`/`exportImage` endpoint."""
    minx, miny, maxx, maxy = _bbox_3857(bbox_ll)
    lat = (bbox_ll[1] + bbox_ll[3]) / 2
    res = cfg.target_gsd_m / math.cos(math.radians(lat))
    w = min(4096, int(math.ceil((maxx - minx) / res)))
    h = min(4096, int(math.ceil((maxy - miny) / res)))
    endpoint = src.url.rstrip("/")
    if not endpoint.endswith(("export", "exportImage")):
        endpoint += "/exportImage" if "ImageServer" in endpoint else "/export"
    params = {"bbox": f"{minx},{miny},{maxx},{maxy}", "bboxSR": 3857, "imageSR": 3857,
              "size": f"{w},{h}", "format": "jpg", "f": "image"}
    if src.layers:
        params["layers"] = src.layers
    key = hashlib.sha1((endpoint + repr(sorted(params.items()))).encode()).hexdigest()
    img = _decode(cache.get_or_fetch(src.name, key, "img", endpoint, params=params, delay=cfg.request_delay_s))
    transform = Affine((maxx - minx) / w, 0, minx, 0, -(maxy - miny) / h, maxy)
    nominal = max(raster_gsd(transform) * math.cos(math.radians(lat)), src.native_gsd_m or 0)
    return img, transform, WEB_MERCATOR, nominal


def fetch_geotiff(src: ImagerySource, bbox_ll, cfg: ImageryConfig, cache: TileCache):
    with rasterio.open(src.url) as ds:
        b = reproject_geom(box(*bbox_ll), WGS84, ds.crs).bounds
        win = from_bounds(*b, transform=ds.transform).round_offsets().round_lengths()
        bands = [1, 2, 3] if ds.count >= 3 else [1, 1, 1]
        arr = ds.read(bands, window=win, boundless=True, fill_value=0)
        transform = ds.window_transform(win)
        nominal = raster_gsd(transform) if ds.crs.is_projected else None
        crs = ds.crs
    if arr.dtype != np.uint8:
        lo, hi = np.percentile(arr, (1, 99))
        arr = np.clip((arr - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    if nominal is None:
        lat = (bbox_ll[1] + bbox_ll[3]) / 2
        nominal = raster_gsd(transform) * 111320 * math.cos(math.radians(lat))
    return np.transpose(arr, (1, 2, 0)), transform, CRS(crs), max(nominal, src.native_gsd_m or 0)


FETCHERS = {"xyz": fetch_xyz, "wmts": fetch_xyz, "wms": fetch_wms,
            "arcgis_export": fetch_arcgis_export, "geotiff": fetch_geotiff}


def warp_to(rgb, transform, src_crs, dst_crs, gsd_m) -> tuple[np.ndarray, Affine]:
    h, w = rgb.shape[:2]
    left, top = apply_affine(transform, 0, 0)
    right, bottom = apply_affine(transform, w, h)
    dst_t, dw, dh = calculate_default_transform(
        src_crs, dst_crs, w, h, left=min(left, right), bottom=min(top, bottom),
        right=max(left, right), top=max(top, bottom), resolution=gsd_m)
    out = np.zeros((3, dh, dw), np.uint8)
    reproject(np.transpose(rgb, (2, 0, 1)), out, src_transform=transform, src_crs=src_crs,
              dst_transform=dst_t, dst_crs=dst_crs, resampling=Resampling.bilinear)
    return np.transpose(out, (1, 2, 0)), dst_t


def fetch_chip(bbox_ll, dst_crs: CRS, cfg: ImageryConfig) -> Chip:
    """Try sources by priority; return the first that delivers acceptable GSD, else the best."""
    cache = TileCache(cfg.cache_dir)
    best: Chip | None = None
    for src in sorted([s for s in cfg.sources if s.enabled], key=lambda s: -s.priority):
        try:
            rgb, t, crs, nominal = FETCHERS[src.kind](src, bbox_ll, cfg, cache)
        except Exception as exc:
            log.warning("Imagery source %s failed: %s", src.name, exc)
            continue
        if not rgb.any():
            log.warning("Imagery source %s returned an empty image", src.name)
            continue
        out_gsd = max(cfg.target_gsd_m, nominal * 0.5)  # don't oversample far beyond native data
        warped, wt = warp_to(rgb, t, crs, dst_crs, out_gsd)
        rep = validate_gsd(warped, nominal, cfg.max_acceptable_gsd_m)
        chip = Chip(warped, wt, dst_crs, src.name, rep, src.attribution)
        if rep.ok:
            return chip
        if best is None or rep.effective_gsd_m < best.gsd.effective_gsd_m:
            best = chip
    if best is None:
        raise RuntimeError("No imagery source produced an image for this lot")
    return best


def save_chip(chip: Chip, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = chip.rgb.shape[:2]
    with rasterio.open(path, "w", driver="GTiff", width=w, height=h, count=3, dtype="uint8",
                       crs=chip.crs, transform=chip.transform, compress="deflate", photometric="RGB") as ds:
        ds.write(np.transpose(chip.rgb, (2, 0, 1)))
        ds.update_tags(source=chip.source, nominal_gsd_m=chip.gsd.nominal_gsd_m,
                       effective_gsd_m=chip.gsd.effective_gsd_m, attribution=chip.attribution)


def load_chip(path: Path, max_acceptable_gsd_m: float = 0.15) -> Chip:
    with rasterio.open(path) as ds:
        arr = np.transpose(ds.read([1, 2, 3]), (1, 2, 0))
        tags = ds.tags()
        nominal = float(tags.get("nominal_gsd_m", raster_gsd(ds.transform)))
        return Chip(arr, ds.transform, CRS(ds.crs), tags.get("source", path.name),
                    validate_gsd(arr, nominal, max_acceptable_gsd_m), tags.get("attribution", ""))

