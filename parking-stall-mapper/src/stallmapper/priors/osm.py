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


def osm_api_to_overpass(xml_text: str) -> dict:
    """Convert an OSM API 0.6 /map XML response into Overpass-style JSON elements (ways and
    multipolygon relations with inline geometry), keeping only parking features."""
    import xml.etree.ElementTree as ET

    root = ET.fromstring(xml_text)
    nodes = {n.get("id"): (float(n.get("lon")), float(n.get("lat"))) for n in root.iter("node")
             if n.get("lon") is not None}
    ways_geom, elements = {}, []

    def tags(el):
        return {t.get("k"): t.get("v") for t in el.findall("tag")}

    for w in root.iter("way"):
        geom = [{"lon": nodes[nd.get("ref")][0], "lat": nodes[nd.get("ref")][1]}
                for nd in w.findall("nd") if nd.get("ref") in nodes]
        ways_geom[w.get("id")] = geom
        tg = tags(w)
        if tg.get("amenity") in ("parking", "parking_space"):
            elements.append({"type": "way", "id": int(w.get("id")), "tags": tg, "geometry": geom})
    for n in root.iter("node"):
        tg = tags(n)
        if tg.get("amenity") == "parking_space" and n.get("lon") is not None:
            elements.append({"type": "node", "id": int(n.get("id")), "tags": tg,
                             "lon": float(n.get("lon")), "lat": float(n.get("lat"))})
    for rel in root.iter("relation"):
        tg = tags(rel)
        if tg.get("amenity") == "parking" and tg.get("type") == "multipolygon":
            members = [{"type": "way", "role": m.get("role") or "outer",
                        "geometry": ways_geom.get(m.get("ref"), [])}
                       for m in rel.findall("member") if m.get("type") == "way"]
            elements.append({"type": "relation", "id": int(rel.get("id")), "tags": tg, "members": members})
    return {"elements": elements}


def _fetch_overpass(bbox, cfg: OSMConfig) -> dict:
    q = build_query(bbox, cfg.timeout_s)
    last = None
    for url in [cfg.overpass_url, *cfg.overpass_mirrors]:
        try:
            log.info("Querying Overpass (%s) for parking in %s", url, bbox)
            r = requests.post(url, data={"data": q}, headers={"User-Agent": cfg.user_agent},
                              timeout=cfg.timeout_s + 30)
            r.raise_for_status()
            return r.json()
        except Exception as exc:  # overloaded / blocked mirror: try the next one
            log.warning("Overpass %s failed: %s", url, exc)
            last = exc
    raise RuntimeError(f"all Overpass endpoints failed ({last})")


def _fetch_osm_api(bbox, cfg: OSMConfig) -> dict:
    """Fallback: the main OSM API's /map call (bbox must stay under 0.25 deg^2 and 50k nodes)."""
    w, s, e, n = bbox
    log.info("Falling back to the OSM API (%s) for parking in %s", cfg.osm_api_url, bbox)
    r = requests.get(f"{cfg.osm_api_url.rstrip('/')}/map", params={"bbox": f"{w},{s},{e},{n}"},
                     headers={"User-Agent": cfg.user_agent}, timeout=cfg.timeout_s)
    r.raise_for_status()
    return osm_api_to_overpass(r.text)


def fetch_osm_parking(
    bbox: tuple[float, float, float, float], cfg: OSMConfig
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Return (lots, parking_spaces) in EPSG:4326: Overpass (with mirrors), then the OSM API."""
    try:
        data = _fetch_overpass(bbox, cfg)
    except Exception as exc:
        if not cfg.osm_api_fallback:
            raise
        log.warning("%s; trying the OSM API instead", exc)
        data = _fetch_osm_api(bbox, cfg)
    lots, spaces = parse_overpass(data)
    # Keep only surface lots (multi-storey/underground are not visible from above).
    if len(lots):
        hidden = lots["parking"].isin(["underground", "multi-storey"])
        if hidden.any():
            log.info("Skipping %d underground/multi-storey lots", int(hidden.sum()))
        lots = lots[~hidden].reset_index(drop=True)
    log.info("OSM: %d lots, %d parking_space features", len(lots), len(spaces))
    return lots, spaces
