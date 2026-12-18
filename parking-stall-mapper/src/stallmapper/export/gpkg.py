"""GeoPackage / GeoJSON export with an append-only review and verification workflow.

workspace/
  01_priors/priors.gpkg              lots, osm_spaces, gis_* (per run, overwritten)
  02_detections/detections.gpkg      stalls, rows, vehicles, lots (per run, overwritten)
  03_review/needs_review.gpkg        stalls_review, lots_review  (APPEND-ONLY; lots already
                                     under review are never re-written, so QGIS edits survive)
  04_verified/verified.gpkg          stalls_verified (APPEND-ONLY; nothing is ever updated or
                                     deleted by this tool)
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import pyogrio

from .styles import LOTS_QML, REVIEW_STALLS_QML, STALLS_QML, VEHICLES_QML, embed_style

log = logging.getLogger(__name__)

REVIEW_FIELDS = {"review_status": "PENDING", "reviewer": "", "review_note": ""}


def _layers(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {row[0] for row in pyogrio.list_layers(path)}


def write_layer(gdf: gpd.GeoDataFrame, path: Path, layer: str, qml: str | None = None,
                append: bool = False, geojson: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if gdf is None or len(gdf) == 0:
        return
    gdf = gdf.copy()
    for c in gdf.columns:
        if c != gdf.geometry.name and gdf[c].map(lambda v: isinstance(v, (list, dict))).any():
            gdf[c] = gdf[c].map(lambda v: ",".join(map(str, v)) if isinstance(v, list) else str(v))
    exists = layer in _layers(path)
    gdf.to_file(path, layer=layer, driver="GPKG", engine="pyogrio",
                mode="a" if (append and exists) else "w")
    if qml:
        embed_style(path, layer, qml)
    if geojson:
        gdf.to_crs(4326).to_file(path.parent / f"{path.stem}.{layer}.geojson", driver="GeoJSON",
                                 engine="pyogrio")


def write_detections(ws: Path, stalls: gpd.GeoDataFrame, lots: gpd.GeoDataFrame,
                     vehicles: gpd.GeoDataFrame, rows: gpd.GeoDataFrame, geojson: bool) -> Path:
    p = ws / "02_detections" / "detections.gpkg"
    if p.exists():
        p.unlink()
    write_layer(stalls, p, "stalls", STALLS_QML, geojson=geojson)
    write_layer(rows, p, "rows")
    write_layer(lots, p, "lots", LOTS_QML, geojson=geojson)
    write_layer(vehicles, p, "vehicles", VEHICLES_QML)
    return p


def _existing_values(path: Path, layer: str, column: str) -> set:
    if layer not in _layers(path):
        return set()
    df = pyogrio.read_dataframe(path, layer=layer, columns=[column], read_geometry=False)
    return set(df[column].dropna().astype(str))


def write_review(ws: Path, stalls: gpd.GeoDataFrame, lots: gpd.GeoDataFrame, threshold: float,
                 run_id: str) -> tuple[Path, int]:
    """Append flagged stalls (confidence < threshold) of lots not already under review."""
    p = ws / "03_review" / "needs_review.gpkg"
    already = _existing_values(p, "stalls_review", "lot_id")
    flagged = stalls[(stalls["confidence"] < threshold) & ~stalls["lot_id"].astype(str).isin(already)].copy()
    skipped = sorted(set(stalls["lot_id"].astype(str)) & already)
    if skipped:
        log.info("Lots already in review (left untouched): %s", ", ".join(skipped))
    for k, v in REVIEW_FIELDS.items():
        flagged[k] = v
    flagged["run_id"] = run_id
    write_layer(flagged, p, "stalls_review", REVIEW_STALLS_QML, append=True)
    lots_r = lots[lots["needs_review"] & ~lots["lot_id"].astype(str).isin(already)].copy()
    if len(lots_r):
        lots_r["run_id"] = run_id
        write_layer(lots_r, p, "lots_review", LOTS_QML, append=True)
    return p, len(flagged)


def append_verified(ws: Path, stalls: gpd.GeoDataFrame, source: str) -> tuple[Path, int]:
    """Append-only: rows whose stall_uid already exists in verified are skipped, never replaced."""
    p = ws / "04_verified" / "verified.gpkg"
    have = _existing_values(p, "stalls_verified", "stall_uid")
    new = stalls[~stalls["stall_uid"].astype(str).isin(have)].copy()
    if len(new) < len(stalls):
        log.info("%d stalls already verified; not overwritten", len(stalls) - len(new))
    new["verified"] = True
    new["verified_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    new["verified_source"] = source
    write_layer(new, p, "stalls_verified", STALLS_QML, append=True)
    return p, len(new)


def promote_reviewed(ws: Path) -> tuple[int, int]:
    """Move stalls a reviewer marked APPROVED (or CORRECTED, with edited geometry) in QGIS into
    04_verified. REJECTED stalls are ignored. The review layer itself is not modified."""
    p = ws / "03_review" / "needs_review.gpkg"
    if "stalls_review" not in _layers(p):
        return 0, 0
    rev = gpd.read_file(p, layer="stalls_review", engine="pyogrio")
    ok = rev[rev["review_status"].astype(str).str.upper().isin(["APPROVED", "CORRECTED"])].copy()
    if not len(ok):
        return 0, 0
    _, n = append_verified(ws, ok, source="qgis_review")
    return len(ok), n
