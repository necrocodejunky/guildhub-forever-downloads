"""Paved-lot surface mask: vector prior (lot polygon) intersected with an image-based
pavement mask from colour heuristics or an optional SegFormer model."""

from __future__ import annotations

import logging

import cv2
import numpy as np

from ..config import VisionConfig

log = logging.getLogger(__name__)


def prior_mask(shape: tuple[int, int], polygon_px: list[np.ndarray]) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    for ring in polygon_px:
        cv2.fillPoly(m, [np.round(ring).astype(np.int32)], 1)
    return m


def color_pavement_mask(rgb: np.ndarray, gsd_m: float) -> np.ndarray:
    """Pavement is low-saturation grey/dark; vegetation is green, roofs vary. Painted lines
    and parked cars inside the lot are filled back in by closing."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    s, v = hsv[..., 1], hsv[..., 2]
    r, g, b = [rgb[..., i].astype(np.int16) for i in range(3)]
    veg = (g > r + 8) & (g > b + 8)
    pave = (s < 70) & (v > 25) & ~veg
    k = max(3, int(round(3.0 / gsd_m)))
    m = cv2.morphologyEx(pave.astype(np.uint8), cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return m


def segformer_mask(rgb: np.ndarray, cfg: VisionConfig) -> np.ndarray:
    try:
        import torch
        from PIL import Image
        from transformers import AutoImageProcessor, SegformerForSemanticSegmentation
    except ImportError as exc:
        raise RuntimeError("segmenter=segformer needs `pip install stallmapper[segmentation]`") from exc
    proc = AutoImageProcessor.from_pretrained(cfg.segformer_model)
    model = SegformerForSemanticSegmentation.from_pretrained(cfg.segformer_model).to(cfg.device).eval()
    with torch.no_grad():
        inputs = proc(images=Image.fromarray(rgb), return_tensors="pt").to(cfg.device)
        logits = model(**inputs).logits
        up = torch.nn.functional.interpolate(logits, size=rgb.shape[:2], mode="bilinear", align_corners=False)
        lbl = up.argmax(1)[0].cpu().numpy()
    id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    wanted = {i for i, n in id2label.items() if n in {c.lower() for c in cfg.segformer_classes}}
    return np.isin(lbl, list(wanted)).astype(np.uint8)


def lot_surface_mask(rgb: np.ndarray, gsd_m: float, prior: np.ndarray, cfg: VisionConfig) -> np.ndarray:
    if cfg.segmenter == "none":
        return prior.astype(np.uint8)
    try:
        img = segformer_mask(rgb, cfg) if cfg.segmenter == "segformer" else color_pavement_mask(rgb, gsd_m)
    except Exception as exc:
        log.warning("Segmenter failed (%s); using colour heuristic", exc)
        img = color_pavement_mask(rgb, gsd_m)
    m = (img.astype(bool) & prior.astype(bool)).astype(np.uint8)
    # If the segmenter wipes out most of the prior (snow, odd colours), trust the prior.
    if m.sum() < 0.4 * max(prior.sum(), 1):
        log.info("Pavement mask covers <40%% of lot prior; using the prior polygon directly")
        return prior.astype(np.uint8)
    return m
