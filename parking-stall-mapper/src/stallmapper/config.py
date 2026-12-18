"""Typed configuration (pydantic) loaded from YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class AOI(BaseModel):
    """Area of interest in WGS84 (lon/lat)."""

    bbox: tuple[float, float, float, float] | None = Field(
        default=None, description="min_lon, min_lat, max_lon, max_lat"
    )
    lot_ids: list[str] = Field(default_factory=list, description="Optional OSM ids like 'way/123'")
    search_radius_m: float = Field(default=150.0, description="Radius around a geocoded address")
    all_lots: bool = Field(default=False, description="Process every lot in the radius, not just the nearest")

    @field_validator("bbox")
    @classmethod
    def _check_bbox(cls, v):
        if v is None:
            return v
        w, s, e, n = v
        if not (w < e and s < n and -180 <= w <= 180 and -90 <= s <= 90):
            raise ValueError("bbox must be (min_lon, min_lat, max_lon, max_lat)")
        return v


class GeocoderConfig(BaseModel):
    """OSM Nominatim. Usage policy: identify yourself, max 1 request/s, cache results."""

    url: str = "https://nominatim.openstreetmap.org/search"
    user_agent: str = "stallmapper/0.1 (contact: you@example.com)"
    min_interval_s: float = 1.1
    country_codes: str | None = None  # e.g. "ca"
    cache_dir: Path = Path("cache/geocode")


class OSMConfig(BaseModel):
    enabled: bool = True
    overpass_url: str = "https://overpass-api.de/api/interpreter"
    overpass_mirrors: list[str] = Field(default_factory=list, description="Tried in order if the main URL fails")
    osm_api_fallback: bool = True  # use api.openstreetmap.org /map when every Overpass endpoint fails
    osm_api_url: str = "https://api.openstreetmap.org/api/0.6"
    timeout_s: int = 90
    user_agent: str = "stallmapper/0.1 (open-source parking research)"


class GISLayer(BaseModel):
    """A public ArcGIS REST FeatureServer/MapServer layer or OGC WFS layer."""

    name: str
    kind: Literal["arcgis", "wfs"]
    url: str = Field(description="ArcGIS: .../FeatureServer/0 ; WFS: service endpoint")
    role: Literal["lot_boundary", "parcel", "zoning", "parking_space"] = "lot_boundary"
    type_name: str | None = Field(default=None, description="WFS typeName")
    where: str = "1=1"
    enabled: bool = True


class ImagerySource(BaseModel):
    name: str
    kind: Literal["xyz", "wmts", "wms", "arcgis_export", "geotiff"]
    url: str = Field(description="Template/endpoint, or a local path for kind=geotiff")
    max_zoom: int = 21
    layers: str | None = None  # WMS layers
    wms_version: str = "1.3.0"
    image_format: str = "image/jpeg"
    native_gsd_m: float | None = Field(default=None, description="Known native resolution, if published")
    attribution: str = ""
    priority: int = 0
    enabled: bool = True


class ImageryConfig(BaseModel):
    sources: list[ImagerySource] = Field(default_factory=list)
    target_gsd_m: float = 0.10
    max_acceptable_gsd_m: float = 0.15
    cache_dir: Path = Path("cache/tiles")
    request_delay_s: float = 0.05
    pad_m: float = 15.0


class StallSpec(BaseModel):
    """Dimensional priors for one stall layout family."""

    angle_deg: Literal[90, 60, 45, 0]  # 0 == parallel
    width_m: tuple[float, float] = (2.4, 2.7)
    depth_m: tuple[float, float] = (5.0, 6.0)

    @model_validator(mode="after")
    def _parallel_defaults(self):
        if self.angle_deg == 0 and self.width_m == (2.4, 2.7) and self.depth_m == (5.0, 6.0):
            # Parallel stalls: along-curb length is 6.0-7.0 m, depth 2.4-2.7 m.
            self.width_m = (6.0, 7.0)
            self.depth_m = (2.3, 2.8)
        return self


class GridConfig(BaseModel):
    layouts: list[StallSpec] = Field(
        default_factory=lambda: [
            StallSpec(angle_deg=90),
            StallSpec(angle_deg=60),
            StallSpec(angle_deg=45),
            StallSpec(angle_deg=0),
        ]
    )
    min_aisle_m: float = 6.0
    min_stalls_per_row: int = 3
    divider_search_frac: float = 0.22  # +/- fraction of pitch to search for an actual divider
    min_divider_snr: float = 2.0  # local peak / background for a divider to count as "visible"
    min_visible_fraction: float = 0.55  # rows with fewer visible dividers are rejected as noise
    max_row_residual_m: float = 0.15  # RMS divider deviation from a perfect pitch grid
    max_interior_paint: float = 0.25  # reject rows with a continuous line through the stall interiors


class VisionConfig(BaseModel):
    vehicle_detector: Literal["yolo", "heuristic", "none"] = "heuristic"
    yolo_model: str = "yolo11n-obb.pt"  # DOTA-trained OBB model has 'small/large vehicle'
    yolo_conf: float = 0.25
    yolo_vehicle_keywords: list[str] = Field(
        default_factory=lambda: ["vehicle", "car", "truck", "bus", "van"]
    )
    segmenter: Literal["segformer", "color", "none"] = "color"
    segformer_model: str = "nvidia/segformer-b0-finetuned-ade-512-512"
    segformer_classes: list[str] = Field(default_factory=lambda: ["road", "earth, ground", "floor"])
    device: str = "cpu"


class ScoringConfig(BaseModel):
    review_threshold: float = 0.85
    lot_flag_fraction: float = 0.15  # lot goes to review if > this fraction of stalls are flagged
    weights: dict[str, float] = Field(
        default_factory=lambda: {
            "resolution": 0.15,
            "contrast": 0.25,
            "grid_residual": 0.25,
            "occlusion": 0.20,
            "cross_validation": 0.15,
        }
    )


class OutputConfig(BaseModel):
    workspace: Path = Path("workspace")
    write_geojson: bool = True
    auto_verify: bool = Field(
        default=False,
        description="If true, lots that pass every threshold are appended to 04_verified "
        "(append-only; existing lots are never overwritten). Default: everything goes through review.",
    )


class AppConfig(BaseModel):
    aoi: AOI = Field(default_factory=AOI)
    geocoder: GeocoderConfig = Field(default_factory=GeocoderConfig)
    osm: OSMConfig = Field(default_factory=OSMConfig)
    gis_layers: list[GISLayer] = Field(default_factory=list)
    imagery: ImageryConfig = Field(default_factory=ImageryConfig)
    grid: GridConfig = Field(default_factory=GridConfig)
    vision: VisionConfig = Field(default_factory=VisionConfig)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    @classmethod
    def load(cls, path: str | Path) -> "AppConfig":
        path = Path(path)
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        cfg = cls.model_validate(data)
        # Resolve relative paths against the config file's folder (Windows-friendly).
        base = path.parent.resolve()
        if not cfg.output.workspace.is_absolute():
            cfg.output.workspace = base / cfg.output.workspace
        if not cfg.imagery.cache_dir.is_absolute():
            cfg.imagery.cache_dir = base / cfg.imagery.cache_dir
        if not cfg.geocoder.cache_dir.is_absolute():
            cfg.geocoder.cache_dir = base / cfg.geocoder.cache_dir
        for src in cfg.imagery.sources:
            if src.kind == "geotiff" and not Path(src.url).is_absolute():
                src.url = str(base / src.url)
        return cfg
