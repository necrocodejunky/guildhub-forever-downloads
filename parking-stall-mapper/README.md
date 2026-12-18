# stallmapper: parking stall detection → QGIS review → interactive 3D lot

`stallmapper` takes a street address and finds the nearby surface parking lot. It detects every
painted stall, scores each one and sends uncertain stalls to a QGIS review layer. It then exports
`lot_scene.json` for a web app, plus a Three.js viewer where you can click a stall to see who is
parked there and change the stall type.

It uses only free and open-source software and free public data: OSM Nominatim, the Overpass API,
municipal ArcGIS REST and WFS services, and WMS, WMTS, XYZ or GeoTIFF orthophotos.

```bash
pip install -r requirements.txt
python build_lot.py --demo --serve                      # synthetic lot, no network, opens the viewer
python build_lot.py "123 Main St, Halifax, NS" --serve  # real address
```

## Project tree

```
parking-stall-mapper/
├── build_lot.py                 # CLI entry point
├── config.yaml                  # data sources, stall priors, thresholds (placeholders marked)
├── requirements.txt / pyproject.toml
├── scripts/setup_windows.ps1    # venv + deps (+ optional YOLO) on Windows
├── tests/test_pipeline.py       # accuracy, scene contract, append-only QA, GSD, offline address run
└── src/stallmapper/
    ├── config.py                # pydantic models for config.yaml
    ├── geocode.py               # Nominatim (identifying User-Agent, ≤1 req/s, disk cache)
    ├── geoutils.py              # UTM zone choice, reprojection, pixel↔world affine helpers
    ├── priors/osm.py            # Overpass: amenity=parking / parking_space
    ├── priors/arcgis.py         # ArcGIS REST FeatureServer (paged) + OGC WFS 2.0
    ├── priors/__init__.py       # merge OSM + GIS lots (IoU match → gis_confirmed)
    ├── imagery/sources.py       # XYZ/WMTS/WMS/ArcGIS export/GeoTIFF, tile cache, warp to UTM
    ├── imagery/gsd.py           # nominal + *effective* GSD (detects upsampled imagery), >15 cm warning
    ├── vision/markings.py       # metre-scaled white/yellow top-hat line enhancement, dominant angles
    ├── vision/vehicles.py       # Ultralytics YOLO (aerial OBB model) or heuristic fallback
    ├── vision/surface.py        # lot prior ∩ pavement mask (colour heuristic or SegFormer)
    ├── grid/fit.py              # geometric stall-grid fitting + occlusion inference
    ├── scoring.py               # per-stall / per-lot confidence 0.00–1.00
    ├── export/gpkg.py           # detections, append-only review & verified GeoPackages, promote
    ├── export/styles.py         # QGIS styles embedded in the GeoPackages (layer_styles)
    ├── export/scene.py          # lot_scene.json (local metres around 0,0)
    ├── synthetic.py             # rendered demo lot with ground truth + evaluation
    ├── pipeline.py              # orchestration (address mode and demo mode)
    ├── cli.py                   # argparse CLI + local HTTP server for the viewer
    └── web/                     # Three.js viewer (index.html, app.js, style.css)
```

## Pipeline

1. **Geocode** the address with Nominatim, then search within `aoi.search_radius_m` (150 m by default).
2. **Vector priors.** Overpass returns `amenity=parking` lots, minus underground and
   multi-storey ones, plus any `amenity=parking_space` features. Configured ArcGIS or WFS layers
   are merged in. A GIS lot that overlaps an OSM lot (IoU above 0.5) confirms it rather than
   duplicating it. The pipeline uses the lot that contains the address, or the nearest one
   (`--all-lots` processes them all).
3. **Imagery.** Sources are tried in priority order. Tiles and exports are cached on disk. Each
   chip is warped to the lot's **UTM zone** (metres) at about 10 cm/px, but never resampled much
   finer than the source's native resolution. The GSD check reports both the nominal resolution
   and an **effective** one. The effective figure comes from a spectral test, so imagery
   upsampled from coarser data is still caught. A warning is logged if it is coarser than
   **15 cm/px**, and the confidence of every stall in that lot drops.
4. **Surface and markings.** The pavement mask is the lot polygon intersected with a pavement
   detector. Painted lines are found with a white top-hat plus a yellow-channel top-hat, with the
   kernel sized in metres. This keeps 10–20 cm stripes and drops cars, concrete and snowbanks.
   Raw Canny edges are never used.
5. **Vehicles.** The default is a dependency-free heuristic detector. With
   `vision.vehicle_detector: yolo`, Ultralytics runs `yolo11n-obb.pt`, a DOTA-trained aerial
   model with *small/large vehicle* classes and oriented boxes. COCO models trained on
   street-level photos do poorly on top-down orthophotos.
6. **Grid fitting** (`grid/fit.py`):
   * Pair each dominant line direction (a divider candidate) with an *observed* row-axis
     direction: lines running along the row, or the lot outline. Keep only pairs whose included
     angle is a legal stall angle (90°, 60°, 45° or parallel).
   * Warp into a canonical frame (rotation, plus a shear for angled stalls) where the dividers
     are vertical. Rows are horizontal bands whose height matches the stall depth.
     Double-loaded bays are split in two.
   * For each row, estimate the pitch by autocorrelation within the allowed widths (2.4–2.7 m,
     or 6–7 m for parallel), find the phase by comb matching, then refine both by least squares
     on the dividers that are actually visible.
   * **Missing dividers** between visible ones are inferred from the row pitch. A stall with an
     inferred divider and a vehicle covering ≥25% of it is tagged `OCCLUDED_BY_VEHICLE`;
     otherwise it is tagged `INFERRED_FADED`. At the row ends, up to 2 stalls are added where a
     parked vehicle hides the end line.
   * Rows are rejected when they look like noise:
     - Fewer than 55% of their dividers are visible.
     - The pitch residual exceeds 0.15 m.
     - The "dividers" run past both row edges, or are longer than a back-to-back pair of stalls.
       These are lane or edge lines.
     - A continuous line runs lengthwise through the stall interiors.
   * Accepted rows are masked out and the search repeats, so lots with mixed layouts work.
7. **Confidence.** Five components are combined with a weighted *geometric* mean, so one bad
   signal can't be averaged away:
   * resolution
   * line contrast (divider SNR)
   * grid-pitch residual
   * vehicle and shadow occlusion
   * OSM/GIS cross-validation: inside the lot polygon, IoU with mapped `parking_space` features,
     and GIS confirmation

   The lot score also takes the OSM `capacity` tag into account when one exists.
8. **Exports** (into `out/<address-slug>/`):

| Path | What | Write policy |
|---|---|---|
| `01_priors/priors.gpkg` | lots, OSM spaces, GIS layers | rewritten per run |
| `01_imagery/*.tif` | UTM orthophoto chips (GSD in tags) | rewritten per run |
| `02_detections/detections.gpkg` (+ `.geojson`) | `stalls`, `rows`, `vehicles`, `lots` | rewritten per run |
| `03_review/needs_review.gpkg` | `stalls_review` (confidence < 0.85), `lots_review` | **append-only**: a lot already under review is never re-written, so QGIS edits survive re-runs |
| `04_verified/verified.gpkg` | `stalls_verified` | **append-only**: existing `stall_uid`s are never updated or replaced |
| `05_scene/lot_scene.json` + viewer | web scene, `lot_ground.jpg` orthophoto texture | rewritten per run |

### QGIS review loop (how "~99% verified" is reached)

1. Open `03_review/needs_review.gpkg` in QGIS. The layers load pre-styled: orange is occluded
   by a vehicle, yellow is faded or shadowed, red is visible but low-scoring. Each stall is
   labelled with its confidence.
2. For each stall, set `review_status` to `APPROVED`, `CORRECTED` (after editing the geometry)
   or `REJECTED`, and optionally fill in `reviewer` and `review_note`.
3. Run `python build_lot.py --promote --out out/<address-slug>`. Approved and corrected stalls
   are appended to `04_verified/verified.gpkg`. Nothing already verified is overwritten.

`--auto-verify` (or `output.auto_verify: true`) also appends stalls of lots that pass *every*
check straight to `04_verified`.

## `lot_scene.json`

All coordinates are **metres in the lot's UTM zone, shifted so the lot centroid is (0, 0)**
(+x east, +y north). The `origin` block maps them back to UTM and to lon/lat.

```jsonc
{
  "schema": "stallmapper.lot_scene/1.0",
  "address": "123 Main St, Halifax, NS",
  "crs": "EPSG:32620",
  "origin": { "easting": 454562.0, "northing": 4944567.0, "lon": -63.573, "lat": 44.653 },
  "imagery": { "source": "...", "gsd_effective_m": 0.08, "gsd_ok": true },
  "ground": { "image": "lot_ground.jpg", "bounds_local": [-42, -33, 42, 33] },
  "stall_types": { "standard": {"label": "Standard", "color": "#9aa5b1"}, "visitor": {}, "ev": {}, "event": {}, "reserved": {} },
  "lots": [ { "lot_id": "osm:way/123", "confidence": 0.91, "needs_review": true, "polygons_local": [[[x, y]]] } ],
  "stalls": [ {
    "stall_id": "S-001",                 // deterministic: rows north→south, west→east within a row
    "center_x": -8.63, "center_y": 22.12, "width": 2.6, "depth": 5.5,
    "angle_deg": 343.9,                  // heading of the stall's entry edge, CCW from east
    "layout_angle_deg": 90,              // 90 / 60 / 45 / 0 (parallel)
    "polygon_local": [[x, y], [x, y], [x, y], [x, y]],
    "stall_type": "standard",            // standard | visitor | ev | event | reserved
    "is_occupied": true,                 // from vehicle detection; the app may override
    "parker": null,                      // or {name, plate, unit_or_pass, category, since, until}
    "confidence": 0.93, "flags": [], "verified": false,
    "needs_review": false, "status": "VISIBLE", "lot_id": "...", "row": 0, "uid": "..."
  } ]
}
```

## 3D viewer

`build_lot.py` copies `index.html`, `app.js` and `style.css` next to `lot_scene.json`.
`--serve` (or `--serve-only --out <workspace>`) starts a local server at
`http://127.0.0.1:8765` and opens your browser. You can also open `index.html` and use
**Open JSON** to load a scene file.

* OrbitControls: drag to orbit, right-drag to pan, scroll to zoom. Hover and click stalls or
  cars; picking uses `THREE.Raycaster`.
* Colour by stall type, occupancy or confidence. Click a legend entry to hide or show that stall
  type. Stalls that need review get a red marker.
* The inspector shows the parker details, or **Available**. Buttons change the stall type
  (Standard / Visitor / EV / Event / Reserved), and you can assign or clear a parker or toggle
  occupancy. Edits apply immediately, are kept in `localStorage` for that scene, and can be
  downloaded with **Export JSON**.
* Host apps and live occupancy feeds can drive it through `window.lotViewer.update(id, patch)`,
  `.setOccupied(id, bool)` and `.select(id)`.

Three.js r160 loads from jsDelivr through an import map. For offline use, put `three.module.js`
and `examples/jsm/controls/OrbitControls.js` next to `index.html` and edit the import map.

## Accuracy: what is and isn't claimed

* On the synthetic demo lots (76 stalls; 90° double-loaded bays plus a 60° row, random rotation,
  faded lines, cars over dividers, shadows, noise), the fitter scores **precision 0.99–1.00,
  recall 0.99–1.00 and mean IoU of about 0.85–0.93** across seeds. `pytest` enforces ≥ 0.97.
* Real-world accuracy depends mostly on imagery. Free global layers are often 30–60 cm/px
  outside cities. At that resolution painted lines are below one pixel, so the GSD check warns
  and the stalls score low. Provincial or municipal orthophotos at 5–15 cm are the intended input.
* The **~99% figure is about *verified* output**. Every stall below 0.85, and every lot with more
  than 15% of its stalls flagged, goes through QGIS review before it reaches `04_verified`.
  Measure the auto-accept error rate on a few reviewed lots in your area before relying on
  `--auto-verify`.

## Data-source etiquette

* **Nominatim:** set `geocoder.user_agent` to your own contact. Requests are throttled to one per
  second and cached.
* **Overpass:** one query per run.
* **Esri World Imagery:** free to view with attribution. Read its terms before bulk or commercial
  use.
* **GeoNOVA and other provincial or municipal services:** paste the real service URL from the
  portal into `config.yaml`. The entries shipped there are placeholders and are disabled.
