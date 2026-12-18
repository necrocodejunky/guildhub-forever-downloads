"""Public municipal GIS priors: ArcGIS REST Feature/MapServer layers and OGC WFS."""

from __future__ import annotations

import logging

import geopandas as gpd
import requests

from ..config import GISLayer

log = logging.getLogger(__name__)
UA = {"User-Agent": "stallmapper/0.1 (open-source parking research)"}


def fetch_arcgis_layer(layer: GISLayer, bbox, page_size: int = 1000) -> gpd.GeoDataFrame:
    """Query an ArcGIS REST layer (…/FeatureServer/N or …/MapServer/N) as GeoJSON, paged."""
    w, s, e, n = bbox
    url = layer.url.rstrip("/") + "/query"
    frames, offset = [], 0
    while True:
        params = {
            "where": layer.where,
            "geometry": f"{w},{s},{e},{n}",
            "geometryType": "esriGeometryEnvelope",
            "inSR": 4326,
            "spatialRel": "esriSpatialRelIntersects",
            "outFields": "*",
            "outSR": 4326,
            "f": "geojson",
            "resultOffset": offset,
            "resultRecordCount": page_size,
        }
        r = requests.get(url, params=params, headers=UA, timeout=60)
        r.raise_for_status()
        data = r.json()
        if "error" in data:
            raise RuntimeError(f"ArcGIS error for {layer.name}: {data['error']}")
        feats = data.get("features", [])
        if feats:
            frames.append(gpd.GeoDataFrame.from_features(feats, crs=4326))
        exceeded = data.get("exceededTransferLimit") or data.get("properties", {}).get(
            "exceededTransferLimit"
        )
        if not feats or not exceeded:
            break
        offset += len(feats)
    gdf = (
        gpd.GeoDataFrame(gpd.pd.concat(frames, ignore_index=True), crs=4326)
        if frames
        else gpd.GeoDataFrame(geometry=[], crs=4326)
    )
    return _tag(gdf, layer)


def fetch_wfs_layer(layer: GISLayer, bbox) -> gpd.GeoDataFrame:
    """OGC WFS 2.0 GetFeature as GeoJSON (most GeoServer/MapServer endpoints support it)."""
    if not layer.type_name:
        raise ValueError(f"WFS layer {layer.name} needs type_name")
    w, s, e, n = bbox
    params = {
        "service": "WFS",
        "version": "2.0.0",
        "request": "GetFeature",
        "typeNames": layer.type_name,
        "outputFormat": "application/json",
        "srsName": "EPSG:4326",
        "bbox": f"{w},{s},{e},{n},EPSG:4326",
    }
    r = requests.get(layer.url, params=params, headers=UA, timeout=60)
    r.raise_for_status()
    data = r.json()
    gdf = gpd.GeoDataFrame.from_features(data.get("features", []), crs=4326)
    # WFS 2.0 with EPSG:4326 may return lat/lon axis order: swap if the data only makes
    # sense against the axis-swapped request box.
    if len(gdf):
        import shapely
        from shapely.geometry import box

        data_box = box(*gdf.total_bounds)
        if not data_box.intersects(box(w, s, e, n)) and data_box.intersects(box(s, w, n, e)):
            gdf["geometry"] = gdf.geometry.apply(lambda g: shapely.transform(g, lambda xy: xy[:, ::-1]))
    return _tag(gdf, layer)


def _tag(gdf: gpd.GeoDataFrame, layer: GISLayer) -> gpd.GeoDataFrame:
    gdf = gdf.copy()
    gdf["gis_layer"] = layer.name
    gdf["gis_role"] = layer.role
    log.info("GIS layer %s (%s): %d features", layer.name, layer.role, len(gdf))
    return gdf


def fetch_gis_layers(layers: list[GISLayer], bbox) -> dict[str, gpd.GeoDataFrame]:
    out: dict[str, gpd.GeoDataFrame] = {}
    for layer in layers:
        if not layer.enabled:
            continue
        try:
            gdf = fetch_arcgis_layer(layer, bbox) if layer.kind == "arcgis" else fetch_wfs_layer(layer, bbox)
            out[layer.name] = gdf
        except Exception as exc:  # network/service failures must not kill the run
            log.warning("GIS layer %s failed: %s", layer.name, exc)
    return out
