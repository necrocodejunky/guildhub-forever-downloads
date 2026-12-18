"""OpenStreetMap priors via the Overpass API (amenity=parking, amenity=parking_space)."""

from __future__ import annotations

import logging

import geopandas as gpd
import requests
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union
from shapely.validation import make_valid

from ..config import OSMConfig

log = logging.getLogger(__name__)

LOT_COLUMNS = ["lot_id", "source", "capacity", "parking", "surface", "name", "geometry"]
SPACE_COLUMNS = ["space_id", "source", "geometry"]


def build_query(bbox: tuple[float, float, float, float], timeout: int) -> str:
    w, s, e, n = bbox
    b = f"{s},{w},{n},{e}"
    return f"""
[out:json][timeout:{timeout}];
(
  way["amenity"="parking"]({b});
  relation["amenity"="parking"]({b});
  way["amenity"="parking_space"]({b});
  node["amenity"="parking_space"]({b});
);
out tags geom;
"""


def _way_polygon(el: dict) -> Polygon | None:
    pts = [(p["lon"], p["lat"]) for p in el.get("geometry", [])]
    if len(pts) < 4 or pts[0] != pts[-1]:
        return None
    poly = make_valid(Polygon(pts))
    return poly if not poly.is_empty else None


def _relation_polygon(el: dict):
    outers, inners = [], []
    for m in el.get("members", []):
        pts = [(p["lon"], p["lat"]) for p in m.get("geometry", []) or []]
        if len(pts) < 2:
            continue
        (outers if m.get("role", "outer") == "outer" else inners).append(LineString(pts))
    if not outers:
        return None
    from shapely.ops import polygonize

    outer = unary_union(list(polygonize(unary_union(outers))))
    if inners:
        outer = outer.difference(unary_union(list(polygonize(unary_union(inners)))))
    return make_valid(outer) if not outer.is_empty else None


def parse_overpass(data: dict) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    lots, spaces = [], []
    for el in data.get("elements", []):
        tags = el.get("tags", {})
        oid = f"{el['type']}/{el['id']}"
        amenity = tags.get("amenity")
        if el["type"] == "way":
            geom = _way_polygon(el)
        elif el["type"] == "relation":
            geom = _relation_polygon(el)
        else:
            geom = None
        if amenity == "parking" and geom is not None:
            cap = tags.get("capacity")
            lots.append(
                {
                    "lot_id": f"osm:{oid}",
                    "source": "osm",
                    "capacity": int(cap) if cap and cap.isdigit() else None,
                    "parking": tags.get("parking"),
                    "surface": tags.get("surface"),
                    "name": tags.get("name"),
                    "geometry": geom,
                }
            )
        elif amenity == "parking_space" and geom is not None:
            spaces.append({"space_id": f"osm:{oid}", "source": "osm", "geometry": geom})
    lots_gdf = gpd.GeoDataFrame(lots, columns=LOT_COLUMNS, geometry="geometry", crs=4326)
    spaces_gdf = gpd.GeoDataFrame(spaces, columns=SPACE_COLUMNS, geometry="geometry", crs=4326)
    return lots_gdf, spaces_gdf


def fetch_osm_parking(
    bbox: tuple[float, float, float, float], cfg: OSMConfig
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Return (lots, parking_spaces) in EPSG:4326."""
    q = build_query(bbox, cfg.timeout_s)
    log.info("Querying Overpass for parking in %s", bbox)
    r = requests.post(
        cfg.overpass_url,
        data={"data": q},
        headers={"User-Agent": cfg.user_agent},
        timeout=cfg.timeout_s + 30,
    )
    r.raise_for_status()
    lots, spaces = parse_overpass(r.json())
    # Keep only surface lots (multi-storey/underground are not visible from above).
    if len(lots):
        hidden = lots["parking"].isin(["underground", "multi-storey"])
        if hidden.any():
            log.info("Skipping %d underground/multi-storey lots", int(hidden.sum()))
        lots = lots[~hidden].reset_index(drop=True)
    log.info("OSM: %d lots, %d parking_space features", len(lots), len(spaces))
    return lots, spaces
