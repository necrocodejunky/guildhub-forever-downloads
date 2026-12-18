"""End-to-end orchestration.

address -> Nominatim -> OSM/GIS priors -> lot selection -> orthophoto chip (UTM, GSD-checked)
-> surface mask -> markings + vehicles -> stall-grid fit -> occlusion tagging -> confidence
-> GeoPackages (detections / append-only review / append-only verified) -> lot_scene.json
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
from affine import Affine
from pyproj import CRS
from shapely.geometry import Point
from shapely.strtree import STRtree

from .config import AppConfig
from .export import append_verified, assign_stall_ids, build_scene, write_detections, write_layer, write_review
from .geocode import bbox_around, geocode
from .geoutils import WGS84, pixel_poly_to_world, reproject_geom, utm_crs_for, world_poly_to_pixel
from .grid import fit_lot, tag_occlusion
from .imagery import Chip, fetch_chip, save_chip
from .imagery.gsd import GSDReport, validate_gsd
from .scoring import score_lot, score_stall
from .vision import detect_vehicles, enhance_markings, lot_surface_mask, prior_mask, vehicle_mask

log = logging.getLogger(__name__)


@dataclass
class LotResult:
    lot_id: str
    stalls: gpd.GeoDataFrame
    rows: gpd.GeoDataFrame
    vehicles: gpd.GeoDataFrame
    lot: dict
    chip: Chip


@dataclass
class RunSummary:
    run_id: str
    workspace: Path
    scene_path: Path | None = None
    n_lots: int = 0
    n_stalls: int = 0
    n_review: int = 0
    n_verified_appended: int = 0
    gsd_warnings: list[str] = field(default_factory=list)
    metrics: dict | None = None


def _rings_px(geom, transform: Affine) -> list[np.ndarray]:
    polys = [geom] if geom.geom_type == "Polygon" else list(getattr(geom, "geoms", []))
    return [world_poly_to_pixel(p, transform) for p in polys if p.geom_type == "Polygon"]


def process_chip(chip: Chip, lot_id: str, lot_geom_utm, capacity: int | None, gis_confirmed: bool,
                 spaces_utm: gpd.GeoDataFrame | None, cfg: AppConfig) -> LotResult:
    rgb, T, crs = chip.rgb, chip.transform, chip.crs
    gsd = abs(T.a)
    shape = rgb.shape[:2]
    prior = prior_mask(shape, _rings_px(lot_geom_utm, T))
    if prior.sum() == 0:
        prior[:] = 1
    mask = lot_surface_mask(rgb, gsd, prior, cfg.vision)
    marks = enhance_markings(rgb, gsd, mask)
    vehicles = detect_vehicles(rgb, gsd, mask, cfg.vision)
    vmask = vehicle_mask(shape, vehicles)
    rows = fit_lot(marks.strength, mask, marks.binary, gsd, cfg.grid, vmask)
    tag_occlusion(rows, vmask, marks.luminance, mask)

    space_geoms = list(spaces_utm.geometry) if spaces_utm is not None and len(spaces_utm) else []
    tree = STRtree(space_geoms) if space_geoms else None
    recs, row_recs = [], []
    for row in rows:
        row_recs.append({"lot_id": lot_id, "row": row.row_index, "layout_angle": row.angle_deg,
                         "pitch_m": round(row.pitch_m, 3), "residual_m": round(row.residual_m, 3),
                         "n_visible": row.n_visible, "n_inferred": row.n_inferred,
                         "regularity": round(row.regularity, 3),
                         "geometry": pixel_poly_to_world(row.corners_px, T)})
        for st in row.stalls:
            wpoly = pixel_poly_to_world(st.corners_px, T)
            sc = score_stall(st, row, wpoly, chip.gsd.effective_gsd_m, lot_geom_utm, tree, space_geoms,
                             gis_confirmed, cfg.scoring)
            c = wpoly.centroid
            recs.append({
                "stall_uid": f"{lot_id}@{round(c.x * 2) / 2:.1f},{round(c.y * 2) / 2:.1f}",
                "lot_id": lot_id, "row": row.row_index, "index_in_row": st.index_in_row,
                "layout_angle": st.angle_deg, "width_m": round(st.width_m, 3), "depth_m": round(st.depth_m, 3),
                "status": st.status, "is_occupied": bool(st.vehicle_overlap >= 0.30),
                "vehicle_overlap": round(st.vehicle_overlap, 3), "shadow_ratio": round(st.shadow_ratio, 3),
                "left_divider_visible": st.left.visible, "right_divider_visible": st.right.visible,
                "confidence": sc.confidence, "osm_match_iou": sc.osm_match_iou,
                **{f"c_{k}": v for k, v in sc.components.items()},
                "flags": ",".join(sc.flags), "imagery_source": chip.source,
                "gsd_effective_m": round(chip.gsd.effective_gsd_m, 4),
                "geometry": wpoly,
            })
    stalls = gpd.GeoDataFrame(recs, geometry="geometry", crs=crs) if recs else gpd.GeoDataFrame(
        columns=["stall_uid", "lot_id", "confidence", "geometry"], geometry="geometry", crs=crs)
    rows_gdf = gpd.GeoDataFrame(row_recs, geometry="geometry", crs=crs) if row_recs else gpd.GeoDataFrame(
        geometry=[], crs=crs)
    veh_gdf = gpd.GeoDataFrame(
        [{"lot_id": lot_id, "label": v.label, "score": round(v.score, 3)} for v in vehicles],
        geometry=[pixel_poly_to_world(v.polygon_px, T) for v in vehicles], crs=crs)

    from .scoring import StallScore  # local import to keep the public surface small

    s_scores = [StallScore(c, {}) for c in stalls["confidence"]] if len(stalls) else []
    ls = score_lot(s_scores, capacity, chip.gsd.ok, cfg.scoring)
    lot = {"lot_id": lot_id, "confidence": ls.confidence, "n_stalls": ls.n_stalls, "n_flagged": ls.n_flagged,
           "capacity_prior": capacity, "capacity_agreement": ls.capacity_agreement,
           "needs_review": ls.needs_review, "flags": ",".join(ls.flags), "imagery_source": chip.source,
           "gsd_nominal_m": round(chip.gsd.nominal_gsd_m, 4), "gsd_effective_m": round(chip.gsd.effective_gsd_m, 4),
           "geometry": lot_geom_utm}
    log.info("Lot %s: %d stalls in %d rows, lot confidence %.3f, %d flagged%s", lot_id, ls.n_stalls, len(rows),
             ls.confidence, ls.n_flagged, " -> REVIEW" if ls.needs_review else "")
    return LotResult(lot_id, stalls, rows_gdf, veh_gdf, lot, chip)


def _select_lots(lots: gpd.GeoDataFrame, lon: float, lat: float, all_lots: bool) -> gpd.GeoDataFrame:
    if len(lots) <= 1 or all_lots:
        return lots
    pt = Point(lon, lat)
    inside = lots[lots.contains(pt)]
    if len(inside):
        return inside.iloc[[int(inside.area.values.argmax())]]
    utm = utm_crs_for(lon, lat)
    d = lots.to_crs(utm).distance(gpd.GeoSeries([pt], crs=4326).to_crs(utm).iloc[0])
    return lots.iloc[[int(d.values.argmin())]]


def _finalise(results: list[LotResult], cfg: AppConfig, ws: Path, run_id: str, *, address, geocode_info,
              parkers=None, scene_dir: Path | None = None) -> RunSummary:
    summ = RunSummary(run_id, ws, n_lots=len(results))
    if not results:
        log.error("No lots processed")
        return summ
    crs = results[0].stalls.crs
    stalls = gpd.GeoDataFrame(gpd.pd.concat([r.stalls for r in results], ignore_index=True), crs=crs)
    rows = gpd.GeoDataFrame(gpd.pd.concat([r.rows for r in results], ignore_index=True), crs=crs)
    veh = gpd.GeoDataFrame(gpd.pd.concat([r.vehicles for r in results], ignore_index=True), crs=crs)
    lots = gpd.GeoDataFrame([r.lot for r in results], geometry="geometry", crs=crs)
    if len(stalls):
        stalls = assign_stall_ids(stalls)
    stalls["run_id"] = run_id
    stalls["verified"] = False
    for r in results:
        if not r.chip.gsd.ok:
            summ.gsd_warnings.append(f"{r.lot_id}: {r.chip.gsd.message()}")

    write_detections(ws, stalls, lots, veh, rows, cfg.output.write_geojson)
    _, summ.n_review = write_review(ws, stalls, lots, cfg.scoring.review_threshold, run_id)
    if cfg.output.auto_verify:
        ok_lots = set(lots.loc[~lots["needs_review"], "lot_id"])
        good = stalls[stalls["lot_id"].isin(ok_lots) & (stalls["confidence"] >= cfg.scoring.review_threshold)]
        if len(good):
            _, summ.n_verified_appended = append_verified(ws, good, source="auto")
    summ.n_stalls = len(stalls)

    first = results[0]
    epsg = CRS(crs).to_epsg()
    scene_dir = scene_dir or ws / "05_scene"
    build_scene(stalls, lots, crs_epsg=epsg, address=address, geocode=geocode_info,
                imagery={"source": first.chip.source, "attribution": first.chip.attribution,
                         "gsd_nominal_m": round(first.chip.gsd.nominal_gsd_m, 4),
                         "gsd_effective_m": round(first.chip.gsd.effective_gsd_m, 4),
                         "gsd_ok": first.chip.gsd.ok},
                ground_image=(first.chip.rgb, first.chip.transform), out_dir=scene_dir,
                review_threshold=cfg.scoring.review_threshold, parkers=parkers)
    summ.scene_path = scene_dir / "lot_scene.json"
    return summ


def _new_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]


def run_address(address: str, cfg: AppConfig, ws: Path) -> RunSummary:
    run_id = _new_run_id()
    g = geocode(address, cfg.geocoder)
    cfg.aoi.bbox = bbox_around(g.lon, g.lat, cfg.aoi.search_radius_m)
    from .priors import gather_priors

    lots, spaces, gis = gather_priors(cfg)
    write_layer(lots, ws / "01_priors" / "priors.gpkg", "lots")
    write_layer(spaces, ws / "01_priors" / "priors.gpkg", "osm_spaces")
    for name, gdf in gis.items():
        write_layer(gdf, ws / "01_priors" / "priors.gpkg", f"gis_{name}")
    lots = _select_lots(lots, g.lon, g.lat, cfg.aoi.all_lots)
    utm = utm_crs_for(g.lon, g.lat)
    spaces_utm = spaces.to_crs(utm) if len(spaces) else None
    results = []
    for _, lot in lots.iterrows():
        lot_utm = reproject_geom(lot.geometry, WGS84, utm)
        padded_ll = reproject_geom(lot_utm.buffer(cfg.imagery.pad_m), utm, WGS84).bounds
        try:
            chip = fetch_chip(padded_ll, utm, cfg.imagery)
        except Exception as exc:
            log.error("Lot %s: imagery failed: %s", lot["lot_id"], exc)
            continue
        safe = "".join(ch if ch.isalnum() else "_" for ch in str(lot["lot_id"]))
        save_chip(chip, ws / "01_imagery" / f"{safe}.tif")
        cap = lot.get("capacity")
        cap = int(cap) if cap is not None and cap == cap else None
        results.append(process_chip(chip, str(lot["lot_id"]), lot_utm, cap,
                                    bool(lot.get("gis_confirmed", False)), spaces_utm, cfg))
    return _finalise(results, cfg, ws, run_id, address=address,
                     geocode_info={"lat": g.lat, "lon": g.lon, "display_name": g.display_name,
                                   "provider": "OpenStreetMap Nominatim"})


DEMO_PARKERS = [  # fictional sample data for the demo scene only
    {"name": "Demo Parker A", "plate": "DEMO 101", "unit_or_pass": "Unit 204", "category": "resident"},
    {"name": "Demo Parker B", "plate": "DEMO 202", "unit_or_pass": "Pass V-17", "category": "visitor"},
    {"name": "Demo Parker C", "plate": "DEMO 303", "unit_or_pass": "Staff 12", "category": "staff"},
    {"name": "Demo Parker D", "plate": "DEMO 404", "unit_or_pass": "Event E-3", "category": "event"},
]


def run_demo(cfg: AppConfig, ws: Path, seed: int = 7) -> RunSummary:
    from .synthetic import DEMO_LAT, DEMO_LON, evaluate, make_synthetic_lot

    run_id = _new_run_id()
    lot = make_synthetic_lot(seed=seed)
    gsd_rep: GSDReport = validate_gsd(lot.rgb, lot.gsd_m, cfg.imagery.max_acceptable_gsd_m)
    chip = Chip(lot.rgb, lot.transform, lot.crs, "synthetic-demo", gsd_rep, "synthetic image (no real data)")
    save_chip(chip, ws / "01_imagery" / "demo.tif")
    # A synthetic OSM prior: lot outline and a capacity tag equal to the painted stall count.
    res = process_chip(chip, "demo:lot-1", lot.lot_polygon_world, len(lot.gt_stalls_world), True, None, cfg)
    pred = list(res.stalls.geometry)
    metrics = evaluate(pred, lot.gt_stalls_world)
    log.info("Demo accuracy vs ground truth: %s", metrics)
    write_layer(gpd.GeoDataFrame({"kind": ["ground_truth"] * len(lot.gt_stalls_world)},
                                 geometry=lot.gt_stalls_world, crs=lot.crs),
                ws / "02_detections" / "demo_ground_truth.gpkg", "gt_stalls")

    # Fictional parkers for a few occupied stalls (in final stall-id order).
    ordered = assign_stall_ids(res.stalls) if len(res.stalls) else res.stalls
    occ_ids = list(ordered.loc[ordered["is_occupied"], "stall_id"]) if len(ordered) else []
    parkers = {}
    for i, sid in enumerate(occ_ids[: len(DEMO_PARKERS) * 2]):
        p = dict(DEMO_PARKERS[i % len(DEMO_PARKERS)])
        p.update({"since": "2026-12-18T08:30:00", "until": "2026-12-18T17:30:00" if i % 2 else None})
        parkers[sid] = p
    summ = _finalise([res], cfg, ws, run_id, address="DEMO (synthetic lot)",
                     geocode_info={"lat": DEMO_LAT, "lon": DEMO_LON, "display_name": "Synthetic demo lot",
                                   "provider": "synthetic"}, parkers=parkers)
    summ.metrics = metrics
    return summ

