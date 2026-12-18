import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stallmapper.config import AppConfig  # noqa: E402
from stallmapper.export import append_verified, promote_reviewed, write_review  # noqa: E402
from stallmapper.geocode import bbox_around  # noqa: E402
from stallmapper.geoutils import utm_crs_for, webmercator_gsd, zoom_for_gsd  # noqa: E402
from stallmapper.imagery.gsd import estimate_upsample_factor, resolution_score  # noqa: E402
from stallmapper.pipeline import run_demo  # noqa: E402
from stallmapper.priors.osm import parse_overpass  # noqa: E402


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    ws = tmp_path_factory.mktemp("ws")
    cfg = AppConfig()
    summ = run_demo(cfg, ws)
    return ws, summ, json.loads(summ.scene_path.read_text())


def test_config_file_loads():
    cfg = AppConfig.load(ROOT / "config.yaml")
    assert cfg.scoring.review_threshold == 0.85
    assert {l.angle_deg for l in cfg.grid.layouts} == {0, 45, 60, 90}
    assert cfg.output.workspace.is_absolute()


@pytest.mark.parametrize("seed,rot", [(7, 17), (2, 46), (4, 92)])
def test_grid_fit_accuracy_on_synthetic(tmp_path, seed, rot):
    from stallmapper.grid import fit_lot, tag_occlusion
    from stallmapper.config import GridConfig, VisionConfig
    from stallmapper.geoutils import pixel_poly_to_world, world_poly_to_pixel
    from stallmapper.synthetic import evaluate, make_synthetic_lot
    from stallmapper.vision import detect_vehicles, enhance_markings, prior_mask, vehicle_mask

    lot = make_synthetic_lot(seed=seed, rotation_deg=rot)
    mask = prior_mask(lot.rgb.shape[:2], [world_poly_to_pixel(lot.lot_polygon_world, lot.transform)])
    mm = enhance_markings(lot.rgb, lot.gsd_m, mask)
    vm = vehicle_mask(mask.shape, detect_vehicles(lot.rgb, lot.gsd_m, mask, VisionConfig()))
    rows = fit_lot(mm.strength, mask, mm.binary, lot.gsd_m, GridConfig(), vm)
    tag_occlusion(rows, vm, mm.luminance, mask)
    pred = [pixel_poly_to_world(s.corners_px, lot.transform) for r in rows for s in r.stalls]
    m = evaluate(pred, lot.gt_stalls_world)
    assert m["precision"] >= 0.97, m
    assert m["recall"] >= 0.97, m
    assert m["mean_iou"] >= 0.8, m
    pitches = [r.pitch_m for r in rows]
    assert all(2.4 <= p <= 2.75 for p in pitches)


def test_scene_json_contract(demo):
    _, summ, scene = demo
    stalls = scene["stalls"]
    assert len(stalls) >= 70
    ids = [s["stall_id"] for s in stalls]
    assert len(set(ids)) == len(ids) and ids[0] == "S-001"
    required = {"stall_id", "center_x", "center_y", "width", "depth", "angle_deg", "polygon_local",
                "stall_type", "is_occupied", "parker", "confidence", "flags", "verified"}
    for s in stalls:
        assert required <= s.keys()
        assert s["stall_type"] == "standard"
        assert 0.0 <= s["confidence"] <= 1.0
        assert len(s["polygon_local"]) == 4
        assert s["parker"] is None or set(s["parker"]) == {"name", "plate", "unit_or_pass", "category", "since", "until"}
    xs = np.array([p for s in stalls for p in s["polygon_local"]])
    assert np.abs(xs).max() < 200, "coordinates must be local metres around (0,0)"
    assert abs(xs[:, 0].mean()) < 20 and abs(xs[:, 1].mean()) < 20
    assert set(scene["stall_types"]) == {"standard", "visitor", "ev", "event", "reserved"}
    assert (summ.scene_path.parent / "lot_ground.jpg").exists()


def test_occluded_stalls_are_tagged_and_routed_to_review(demo):
    ws, _, scene = demo
    occl = [s for s in scene["stalls"] if s["status"] == "OCCLUDED_BY_VEHICLE"]
    assert occl, "synthetic lot has cars parked over dividers"
    assert all("OCCLUDED_BY_VEHICLE" in s["flags"] for s in occl)
    rev = gpd.read_file(ws / "03_review" / "needs_review.gpkg", layer="stalls_review")
    assert (rev["confidence"] < 0.85).all()
    assert set(rev["review_status"]) == {"PENDING"}
    flagged = {s["uid"] for s in scene["stalls"] if s["confidence"] < 0.85}
    assert flagged == set(rev["stall_uid"])


def test_review_and_verified_are_append_only(demo, tmp_path):
    ws, _, _ = demo
    p = ws / "03_review" / "needs_review.gpkg"
    rev = gpd.read_file(p, layer="stalls_review")
    n_before = len(rev)
    # Re-running for the same lot must not duplicate or overwrite review rows.
    det = gpd.read_file(ws / "02_detections" / "detections.gpkg", layer="stalls")
    lots = gpd.read_file(ws / "02_detections" / "detections.gpkg", layer="lots")
    lots["needs_review"] = lots["needs_review"].astype(bool)
    write_review(ws, det, lots, 0.85, "rerun")
    assert len(gpd.read_file(p, layer="stalls_review")) == n_before

    # Simulate a QGIS reviewer approving two stalls, then promote twice.
    rev.loc[rev.index[:2], "review_status"] = "APPROVED"
    rev.to_file(p, layer="stalls_review", driver="GPKG", engine="pyogrio")
    assert promote_reviewed(ws) == (2, 2)
    assert promote_reviewed(ws) == (2, 0)  # already verified -> skipped, not overwritten
    ver = gpd.read_file(ws / "04_verified" / "verified.gpkg", layer="stalls_verified")
    assert len(ver) == 2 and ver["verified"].all()
    _, n = append_verified(ws, ver, source="test")
    assert n == 0


def test_gsd_helpers():
    assert 0.10 < webmercator_gsd(20, 44.65) < 0.11  # z20 ~10.6 cm at Halifax
    assert zoom_for_gsd(0.10, 44.65, 22) == 21
    assert zoom_for_gsd(0.10, 44.65, 20) == 20  # capped at the source's max zoom
    assert resolution_score(0.05) == 1.0 and resolution_score(0.5) == 0.0
    assert resolution_score(0.15) == pytest.approx(0.85)
    import cv2
    from stallmapper.synthetic import make_synthetic_lot

    sharp = make_synthetic_lot().rgb[200:600, 200:600]
    assert estimate_upsample_factor(sharp) <= 1.5
    for k, expect in ((2, 2.0), (4, 3.0)):
        small = cv2.resize(sharp, (400 // k, 400 // k), interpolation=cv2.INTER_AREA)
        blurry = cv2.resize(small, (400, 400), interpolation=cv2.INTER_CUBIC)
        assert estimate_upsample_factor(blurry) >= expect


def test_overpass_parsing_and_utm():
    data = {"elements": [
        {"type": "way", "id": 1, "tags": {"amenity": "parking", "capacity": "42"},
         "geometry": [{"lon": -63.58, "lat": 44.64}, {"lon": -63.579, "lat": 44.64},
                      {"lon": -63.579, "lat": 44.641}, {"lon": -63.58, "lat": 44.64}]},
        {"type": "node", "id": 2, "tags": {"amenity": "parking_space"}},
        {"type": "way", "id": 3, "tags": {"amenity": "parking", "parking": "underground"},
         "geometry": [{"lon": 0, "lat": 0}, {"lon": 1, "lat": 0}, {"lon": 1, "lat": 1}, {"lon": 0, "lat": 0}]},
    ]}
    lots, spaces = parse_overpass(data)
    assert list(lots["lot_id"]) == ["osm:way/1", "osm:way/3"]
    assert lots.loc[0, "capacity"] == 42
    assert utm_crs_for(-63.58, 44.64).to_epsg() == 32620
    w, s, e, n = bbox_around(-63.58, 44.64, 100)
    assert s < 44.64 < n and w < -63.58 < e


def test_address_pipeline_offline(tmp_path, monkeypatch):
    """Full address path with Nominatim + Overpass mocked and a local GeoTIFF orthophoto."""
    from stallmapper import pipeline, priors
    from stallmapper.config import ImagerySource
    from stallmapper.geocode import GeocodeResult
    from stallmapper.geoutils import WGS84, reproject_geom
    from stallmapper.imagery import Chip, save_chip, validate_gsd
    from stallmapper.synthetic import make_synthetic_lot

    lot = make_synthetic_lot(seed=3, rotation_deg=30)
    tif = tmp_path / "ortho.tif"
    save_chip(Chip(lot.rgb, lot.transform, lot.crs, "test", validate_gsd(lot.rgb, lot.gsd_m, 0.15)), tif)
    lot_ll = reproject_geom(lot.lot_polygon_world, lot.crs, WGS84)
    c = lot_ll.centroid

    monkeypatch.setattr(pipeline, "geocode", lambda addr, cfg: GeocodeResult(
        addr, c.y, c.x, "Test address", lot_ll.bounds))
    lots = gpd.GeoDataFrame([{"lot_id": "osm:way/1", "source": "osm", "capacity": 76, "parking": "surface",
                              "surface": "asphalt", "name": "Test lot", "geometry": lot_ll}], crs=4326)
    spaces = gpd.GeoDataFrame({"space_id": [], "source": []}, geometry=[], crs=4326)
    monkeypatch.setattr(priors, "fetch_osm_parking", lambda bbox, cfg: (lots, spaces))

    cfg = AppConfig()
    cfg.imagery.sources = [ImagerySource(name="local", kind="geotiff", url=str(tif))]
    cfg.imagery.cache_dir = tmp_path / "cache"
    summ = pipeline.run_address("1 Test St, Halifax, NS", cfg, tmp_path / "ws")
    scene = json.loads(summ.scene_path.read_text())
    assert scene["crs"] == "EPSG:32620"
    assert scene["address"] == "1 Test St, Halifax, NS"
    assert len(scene["stalls"]) >= 72
    assert scene["lots"][0]["capacity_prior"] == 76
    assert (tmp_path / "ws" / "01_priors" / "priors.gpkg").exists()


def test_placeholder_tiles_detected():
    from stallmapper.imagery.sources import _is_placeholder
    from stallmapper.synthetic import make_synthetic_lot

    blank = np.full((512, 512, 3), 204, np.uint8)
    assert _is_placeholder([b"same"] * 6, blank)
    real = make_synthetic_lot().rgb[:512, :512]
    assert not _is_placeholder([bytes([i]) for i in range(6)], real)


def test_osm_api_xml_fallback_parsing():
    from stallmapper.priors.osm import osm_api_to_overpass

    xml = """<osm><node id="1" lat="44.640" lon="-63.580"/><node id="2" lat="44.640" lon="-63.579"/>
    <node id="3" lat="44.641" lon="-63.579"/>
    <way id="9"><nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="1"/>
      <tag k="amenity" v="parking"/><tag k="capacity" v="12"/></way>
    <way id="10"><nd ref="1"/><nd ref="2"/><tag k="highway" v="service"/></way></osm>"""
    lots, spaces = parse_overpass(osm_api_to_overpass(xml))
    assert list(lots["lot_id"]) == ["osm:way/9"] and lots.loc[0, "capacity"] == 12


def test_pitch_estimate_stays_in_range():
    from stallmapper.grid.fit import _estimate_pitch

    flat = np.r_[np.zeros(50), np.ones(200), np.zeros(50)]  # no periodicity at all
    p = _estimate_pitch(flat, 20.0, 30.0)
    assert p is None or 20.0 <= p <= 30.0
