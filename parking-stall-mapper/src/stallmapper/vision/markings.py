"""Painted-line enhancement and dominant-orientation estimation.

We never use raw Canny edges: a painted line is a thin *bright ridge* on darker pavement, so
we use a morphological white top-hat (and a yellow-channel top-hat) whose kernel is sized
in metres. That suppresses broad bright surfaces (concrete, cars, snow banks) and keeps
10-20 cm stripes."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class MarkingMaps:
    strength: np.ndarray  # float32 0..1 ridge response
    binary: np.ndarray  # uint8 0/255
    luminance: np.ndarray  # float32 0..1


def _odd(n: float) -> int:
    n = max(3, int(round(n)))
    return n if n % 2 else n + 1


def enhance_markings(rgb: np.ndarray, gsd_m: float, mask: np.ndarray | None = None) -> MarkingMaps:
    rgb = rgb.astype(np.uint8)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    L = lab[..., 0].astype(np.float32)
    b = lab[..., 2].astype(np.float32)  # +b = yellow
    k = _odd(0.6 / gsd_m)  # wider than a stripe, narrower than a car
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    white = cv2.morphologyEx(L, cv2.MORPH_TOPHAT, se)
    yellow = cv2.morphologyEx(b, cv2.MORPH_TOPHAT, se) * 2.0
    resp = np.maximum(white, yellow)
    resp = cv2.GaussianBlur(resp, (0, 0), max(0.5, 0.03 / gsd_m))
    m = mask.astype(bool) if mask is not None else np.ones(resp.shape, bool)
    vals = resp[m]
    if vals.size == 0:
        vals = resp.ravel()
    lo, hi = np.percentile(vals, 50), np.percentile(vals, 99.7)
    strength = np.clip((resp - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)
    strength[~m] = 0
    thr = max(0.25, float(np.percentile(strength[m], 92))) if m.any() else 0.25
    binary = ((strength >= thr) * 255).astype(np.uint8)
    return MarkingMaps(strength, binary, (L / 255.0).astype(np.float32))


def dominant_angles(binary: np.ndarray, gsd_m: float, top_k: int = 3, min_sep_deg: float = 12.0) -> list[float]:
    """Length-weighted orientation histogram of Hough segments -> top peaks (degrees, 0..180,
    image coordinates with y down)."""
    min_len = max(8, int(1.5 / gsd_m))
    segs = cv2.HoughLinesP(binary, 1, np.pi / 360, threshold=max(10, min_len // 2),
                           minLineLength=min_len, maxLineGap=max(3, int(0.4 / gsd_m)))
    hist = np.zeros(180, np.float64)
    if segs is not None:
        for x1, y1, x2, y2 in np.asarray(segs).reshape(-1, 4):
            ang = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
            hist[int(round(ang)) % 180] += np.hypot(x2 - x1, y2 - y1)
    if not hist.any():
        return [0.0, 90.0]
    # circular smoothing
    kernel = np.exp(-0.5 * (np.arange(-6, 7) / 2.0) ** 2)
    sm = np.convolve(np.concatenate([hist[-6:], hist, hist[:6]]), kernel, mode="same")[6:-6]
    peaks: list[float] = []
    order = np.argsort(sm)[::-1]
    for a in order:
        if sm[a] < 0.15 * sm[order[0]]:
            break
        if all(min(abs(a - p), 180 - abs(a - p)) >= min_sep_deg for p in peaks):
            # sub-degree refinement
            l, r = sm[(a - 1) % 180], sm[(a + 1) % 180]
            den = l - 2 * sm[a] + r
            off = 0.5 * (l - r) / den if den != 0 else 0.0
            peaks.append(float((a + off) % 180))
        if len(peaks) >= top_k:
            break
    return peaks
