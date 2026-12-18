"""Vehicle / occlusion detection.

* `yolo`: Ultralytics YOLO. Use an *aerial* model: the default `yolo11n-obb.pt` is trained on
  DOTA and has 'small vehicle' / 'large vehicle' classes with oriented boxes. COCO models
  trained on street-level photos perform poorly on nadir orthophotos.
* `heuristic`: dependency-free fallback - compact blobs whose colour departs from the local
  pavement and whose size/elongation matches a vehicle footprint.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from ..config import VisionConfig

log = logging.getLogger(__name__)


@dataclass
class Vehicle:
    polygon_px: np.ndarray  # (4,2) col,row
    score: float
    label: str


def detect_vehicles_heuristic(rgb: np.ndarray, gsd_m: float, mask: np.ndarray) -> list[Vehicle]:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    m = mask.astype(bool)
    if not m.any():
        return []
    # Local pavement estimate: large median of each channel.
    k = min(int(round(8.0 / gsd_m)) | 1, 255)
    bg = np.stack([cv2.medianBlur(lab[..., c].astype(np.uint8), k) for c in range(3)], -1).astype(np.float32)
    diff = np.sqrt(((lab - bg) ** 2 * np.array([1.0, 1.6, 1.6])).sum(-1))
    thr = max(18.0, float(np.percentile(diff[m], 80)))
    fg = ((diff > thr) & m).astype(np.uint8)
    # remove painted stripes (thin) and fill car bodies
    open_k = max(3, int(round(0.7 / gsd_m)))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k)))
    close_k = max(3, int(round(0.5 / gsd_m)))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k)))
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
    px_area = gsd_m * gsd_m
    out = []
    for i in range(1, n):
        area_m2 = stats[i, cv2.CC_STAT_AREA] * px_area
        if not (4.0 <= area_m2 <= 30.0):
            continue
        ys, xs = np.nonzero(lbl == i)
        rect = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
        w, h = sorted(rect[1])
        if w == 0:
            continue
        elong = h / w
        fill = stats[i, cv2.CC_STAT_AREA] / max(w * h, 1)
        if 1.2 <= elong <= 3.6 and fill > 0.55 and w * gsd_m >= 1.3:
            out.append(Vehicle(cv2.boxPoints(rect).astype(np.float64), float(min(1.0, fill)), "vehicle"))
    return out


def detect_vehicles_yolo(rgb: np.ndarray, cfg: VisionConfig) -> list[Vehicle]:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("vehicle_detector=yolo needs `pip install stallmapper[vision]`") from exc
    model = YOLO(cfg.yolo_model)
    res = model.predict(rgb[..., ::-1], conf=cfg.yolo_conf, device=cfg.device, verbose=False)[0]
    names = res.names
    kws = [k.lower() for k in cfg.yolo_vehicle_keywords]
    out: list[Vehicle] = []
    if getattr(res, "obb", None) is not None and res.obb is not None and len(res.obb):
        for poly, cls, conf in zip(res.obb.xyxyxyxy.cpu().numpy(), res.obb.cls.cpu().numpy(),
                                   res.obb.conf.cpu().numpy()):
            label = names[int(cls)]
            if any(k in label.lower() for k in kws):
                out.append(Vehicle(poly.reshape(4, 2).astype(np.float64), float(conf), label))
    elif res.boxes is not None:
        for (x1, y1, x2, y2), cls, conf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy(),
                                               res.boxes.conf.cpu().numpy()):
            label = names[int(cls)]
            if any(k in label.lower() for k in kws):
                out.append(Vehicle(np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], float), float(conf), label))
    return out


def detect_vehicles(rgb: np.ndarray, gsd_m: float, mask: np.ndarray, cfg: VisionConfig) -> list[Vehicle]:
    if cfg.vehicle_detector == "none":
        return []
    if cfg.vehicle_detector == "yolo":
        try:
            return detect_vehicles_yolo(rgb, cfg)
        except Exception as exc:
            log.warning("YOLO failed (%s); falling back to heuristic vehicle detector", exc)
    return detect_vehicles_heuristic(rgb, gsd_m, mask)


def vehicle_mask(shape: tuple[int, int], vehicles: list[Vehicle]) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    for v in vehicles:
        cv2.fillPoly(m, [np.round(v.polygon_px).astype(np.int32)], 1)
    return m
