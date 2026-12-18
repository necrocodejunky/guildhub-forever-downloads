"""Web-app-ready 3D scene export (`lot_scene.json`).

Coordinates are metres in the lot's UTM zone, shifted so the scene origin (0, 0) is the lot
centroid: +x = east, +y = north. WebGL float32 then keeps millimetre precision, whereas raw
UTM values (~10^6 m) would jitter visibly.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
from ..geoutils import apply_affine
from pyproj import Transformer

STALL_TYPES = {
    "standard": {"label": "Standard", "color": "#9aa5b1"},
    "visitor": {"label": "Visitor", "color": "#3b82f6"},
    "ev": {"label": "EV", "color": "#22c55e"},
    "event": {"label": "Event", "color": "#a855f7"},
    "reserved": {"label": "Reserved", "color": "#f59e0b"},
}
PARKER_FIELDS = ("name", "plate", "unit_or_pass", "category", "since", "until")


def _r(v: float, nd: int = 3) -> float:
    return float(round(float(v), nd))


def _stall_angle(coords: np.ndarray) -> float:
    """Heading (deg, CCW from east) of the stall's entry edge (first edge, along the row)."""
    dx, dy = coords[1] - coords[0]
    return (math.degrees(math.atan2(dy, dx)) + 360.0) % 360.0


def assign_stall_ids(stalls: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Deterministic S-001.. ids: by lot, then rows north->south, then west->east in the row."""
    s = stalls.copy()
    c = s.geometry.centroid
    s["_cx"], s["_cy"] = c.x, c.y
    row_y = s.groupby(["lot_id", "row"])["_cy"].transform("mean")
    s["_ry"] = row_y.round(1)
    s = s.sort_values(["lot_id", "_ry", "_cx"], ascending=[True, False, True]).reset_index(drop=True)
    s["stall_id"] = [f"S-{i + 1:03d}" for i in range(len(s))]
    return s.drop(columns=["_cx", "_cy", "_ry"])


def build_scene(stalls: gpd.GeoDataFrame, lots: gpd.GeoDataFrame, *, crs_epsg: int,
                address: str | None, geocode: dict | None, imagery: dict | None,
                ground_image: tuple[np.ndarray, object] | None, out_dir: Path,
                review_threshold: float, parkers: dict[str, dict] | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    geoms = list(lots.geometry) if len(lots) else list(stalls.geometry)
    union = gpd.GeoSeries(geoms, crs=stalls.crs).union_all() if geoms else None
    origin = union.centroid if union is not None else stalls.geometry.union_all().centroid
    ox, oy = round(origin.x, 2), round(origin.y, 2)
    to_ll = Transformer.from_crs(f"EPSG:{crs_epsg}", "EPSG:4326", always_xy=True)
    olon, olat = to_ll.transform(ox, oy)

    def local(coords):
        return [[_r(x - ox), _r(y - oy)] for x, y in coords]

    scene_stalls = []
    for _, r in stalls.iterrows():
        g = r.geometry
        coords = np.asarray(g.exterior.coords)[:-1]
        cen = g.centroid
        parker = (parkers or {}).get(r["stall_id"])
        scene_stalls.append({
            "stall_id": r["stall_id"],
            "center_x": _r(cen.x - ox), "center_y": _r(cen.y - oy),
            "width": _r(r["width_m"], 2), "depth": _r(r["depth_m"], 2),
            "angle_deg": _r(_stall_angle(coords), 2),
            "layout_angle_deg": int(r["layout_angle"]),
            "polygon_local": local(coords),
            "stall_type": "standard",
            "is_occupied": bool(r["is_occupied"]),
            "parker": {k: parker.get(k) for k in PARKER_FIELDS} if parker else None,
            "confidence": _r(r["confidence"], 3),
            "flags": [f for f in str(r["flags"]).split(",") if f],
            "verified": bool(r.get("verified", False)),
            "needs_review": bool(r["confidence"] < review_threshold),
            "lot_id": str(r["lot_id"]), "row": int(r["row"]), "status": r["status"],
            "uid": r["stall_uid"],
        })

    scene_lots = []
    for _, l in lots.iterrows():
        g = l.geometry
        polys = [g] if g.geom_type == "Polygon" else list(getattr(g, "geoms", []))
        scene_lots.append({
            "lot_id": str(l["lot_id"]), "confidence": _r(l["confidence"], 3),
            "needs_review": bool(l["needs_review"]), "n_stalls": int(l["n_stalls"]),
            "capacity_prior": None if l.get("capacity_prior") is None or l.get("capacity_prior") != l.get("capacity_prior") else int(l["capacity_prior"]),
            "polygons_local": [local(np.asarray(p.exterior.coords)[:-1]) for p in polys],
            "flags": [f for f in str(l.get("flags", "")).split(",") if f],
        })

    ground = None
    if ground_image is not None:
        rgb, transform = ground_image
        h, w = rgb.shape[:2]
        x0, y0 = apply_affine(transform, 0, 0)
        x1, y1 = apply_affine(transform, w, h)
        scale = min(1.0, 4096 / max(h, w))
        img = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else rgb
        cv2.imwrite(str(out_dir / "lot_ground.jpg"), img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        ground = {"image": "lot_ground.jpg",
                  "bounds_local": [_r(min(x0, x1) - ox), _r(min(y0, y1) - oy),
                                   _r(max(x0, x1) - ox), _r(max(y0, y1) - oy)]}

    n = len(scene_stalls)
    scene = {
        "schema": "stallmapper.lot_scene/1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "address": address,
        "geocode": geocode,
        "units": "meters",
        "axes": {"x": "east", "y": "north", "z": "up"},
        "crs": f"EPSG:{crs_epsg}",
        "origin": {"easting": ox, "northing": oy, "lon": _r(olon, 7), "lat": _r(olat, 7)},
        "imagery": imagery,
        "ground": ground,
        "stall_types": STALL_TYPES,
        "summary": {
            "stalls": n,
            "occupied": sum(s["is_occupied"] for s in scene_stalls),
            "needs_review": sum(s["needs_review"] for s in scene_stalls),
            "mean_confidence": _r(np.mean([s["confidence"] for s in scene_stalls]) if n else 0.0, 3),
        },
        "lots": scene_lots,
        "stalls": scene_stalls,
    }
    (out_dir / "lot_scene.json").write_text(json.dumps(scene, indent=1), encoding="utf-8")
    return scene
