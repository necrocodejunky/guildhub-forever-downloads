"""Free OpenStreetMap Nominatim geocoding, following the usage policy:
an identifying User-Agent, at most 1 request/second, and local caching of results."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import requests

from .config import GeocoderConfig

log = logging.getLogger(__name__)
_last_call = 0.0


@dataclass
class GeocodeResult:
    query: str
    lat: float
    lon: float
    display_name: str
    bbox: tuple[float, float, float, float]  # min_lon, min_lat, max_lon, max_lat
    osm_type: str | None = None
    osm_id: int | None = None


def _throttle(min_interval: float) -> None:
    global _last_call
    wait = _last_call + min_interval - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _last_call = time.monotonic()


def geocode(address: str, cfg: GeocoderConfig) -> GeocodeResult:
    key = hashlib.sha1(address.strip().lower().encode()).hexdigest()
    cache = Path(cfg.cache_dir) / f"{key}.json"
    if cache.exists():
        d = json.loads(cache.read_text(encoding="utf-8"))
        d["bbox"] = tuple(d["bbox"])
        return GeocodeResult(**d)
    if "example.com" in cfg.user_agent:
        log.warning("geocoder.user_agent still has the placeholder contact; Nominatim asks for a real one")
    params = {"q": address, "format": "jsonv2", "limit": 1, "addressdetails": 0}
    if cfg.country_codes:
        params["countrycodes"] = cfg.country_codes
    _throttle(cfg.min_interval_s)
    r = requests.get(cfg.url, params=params, headers={"User-Agent": cfg.user_agent}, timeout=30)
    r.raise_for_status()
    hits = r.json()
    if not hits:
        raise LookupError(f"Nominatim found nothing for: {address!r}")
    h = hits[0]
    s, n, w, e = (float(v) for v in h["boundingbox"])
    res = GeocodeResult(address, float(h["lat"]), float(h["lon"]), h.get("display_name", ""),
                        (w, s, e, n), h.get("osm_type"), int(h["osm_id"]) if h.get("osm_id") else None)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(asdict(res), indent=2), encoding="utf-8")
    log.info("Geocoded %r -> %.6f, %.6f (%s)", address, res.lat, res.lon, res.display_name)
    return res


def bbox_around(lon: float, lat: float, radius_m: float) -> tuple[float, float, float, float]:
    import math

    dlat = radius_m / 111_320.0
    dlon = radius_m / (111_320.0 * max(math.cos(math.radians(lat)), 1e-6))
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)
