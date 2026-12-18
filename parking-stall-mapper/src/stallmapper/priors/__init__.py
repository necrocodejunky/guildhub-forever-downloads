"""Vector priors: OSM + municipal GIS, merged into a single lot table."""

from __future__ import annotations

import logging

import geopandas as gpd
from shapely.geometry import box

from ..config import AppConfig
from .arcgis import fetch_gis_layers
from .osm import LOT_COLUMNS, SPACE_COLUMNS, fetch_osm_parking

log = logging.getLogger(__name__)


def merge_lots(osm_lots: gpd.GeoDataFrame, gis: dict[str, gpd.GeoDataFrame]) -> gpd.GeoDataFrame:
    """Union OSM lots with GIS lot boundaries; GIS lots that overlap an OSM lot (IoU>0.5)
    are treated as confirmations instead of duplicates (`gis_confirmed`)."""
    lots = osm_lots.copy()
    lots["gis_confirmed"] = False
    gis_lots = [g for g in gis.values() if len(g) and (g["gis_role"] == "lot_boundary").any()]
    extra = []
    for g in gis_lots:
        for i, row in g[g["gis_role"] == "lot_boundary"].iterrows():
            geom = row.geometry
            if geom is None or geom.is_empty or geom.geom_type not in ("Polygon", "MultiPolygon"):
                continue
            matched = False
            for j, lot in lots.iterrows():
                inter = lot.geometry.intersection(geom).area
                union = lot.geometry.union(geom).area
                if union > 0 and inter / union > 0.5:
                    lots.at[j, "gis_confirmed"] = True
                    matched = True
            if not matched:
                extra.append(
                    {
                        "lot_id": f"gis:{row['gis_layer']}:{i}",
                        "source": "gis",
                        "capacity": None,
                        "parking": None,
                        "surface": None,
                        "name": None,
                        "geometry": geom,
                        "gis_confirmed": True,
                    }
                )
    if extra:
        lots = gpd.GeoDataFrame(
            gpd.pd.concat([lots, gpd.GeoDataFrame(extra, crs=4326)], ignore_index=True), crs=4326
        )
    return lots


def gather_priors(cfg: AppConfig) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, dict]:
    bbox = cfg.aoi.bbox
    if bbox is None:
        raise ValueError("aoi.bbox is required")
    if cfg.osm.enabled:
        try:
            lots, spaces = fetch_osm_parking(bbox, cfg.osm)
        except Exception as exc:
            log.warning("Overpass failed (%s); continuing without OSM priors", exc)
            lots = gpd.GeoDataFrame(columns=LOT_COLUMNS, geometry="geometry", crs=4326)
            spaces = gpd.GeoDataFrame(columns=SPACE_COLUMNS, geometry="geometry", crs=4326)
    else:
        lots = gpd.GeoDataFrame(columns=LOT_COLUMNS, geometry="geometry", crs=4326)
        spaces = gpd.GeoDataFrame(columns=SPACE_COLUMNS, geometry="geometry", crs=4326)

    gis = fetch_gis_layers(cfg.gis_layers, bbox)
    lots = merge_lots(lots, gis)
    for g in gis.values():
        if len(g) and (g["gis_role"] == "parking_space").any():
            ps = g[g["gis_role"] == "parking_space"][["geometry"]].copy()
            ps["space_id"] = [f"gis:{i}" for i in range(len(ps))]
            ps["source"] = "gis"
            spaces = gpd.GeoDataFrame(gpd.pd.concat([spaces, ps], ignore_index=True), crs=4326)

    if cfg.aoi.lot_ids:
        wanted = {f"osm:{x}" if not x.startswith(("osm:", "gis:")) else x for x in cfg.aoi.lot_ids}
        lots = lots[lots["lot_id"].isin(wanted)].reset_index(drop=True)

    if len(lots) == 0:
        log.warning("No lot priors found; treating the whole AOI as one candidate lot (low prior confidence)")
        lots = gpd.GeoDataFrame(
            [{"lot_id": "aoi:0", "source": "aoi", "capacity": None, "parking": None, "surface": None,
              "name": None, "gis_confirmed": False, "geometry": box(*bbox)}],
            crs=4326,
        )
    return lots, spaces, gis
