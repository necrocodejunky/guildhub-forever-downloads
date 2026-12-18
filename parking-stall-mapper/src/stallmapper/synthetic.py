"""Synthetic orthophoto generator for `--demo` mode and tests.

Renders a georeferenced, rotated parking lot (UTM metres) with 90 deg double-loaded bays and an
angled 60 deg row, painted lines (some faded), cars (some parked across a divider), shadows,
pavement texture and sensor noise. Returns ground-truth stall polygons for accuracy checks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from affine import Affine
from .geoutils import apply_affine
from pyproj import CRS
from shapely.geometry import Polygon

# A plausible location (Halifax, NS) so the demo exercises real UTM maths (zone 20N).
DEMO_LON, DEMO_LAT = -63.5752, 44.6488
DEMO_CRS = CRS.from_epsg(32620)
DEMO_ORIGIN_E, DEMO_ORIGIN_N = 454520.0, 4944600.0


@dataclass
class SyntheticLot:
    rgb: np.ndarray
    transform: Affine
    crs: CRS
    gsd_m: float
    lot_polygon_world: Polygon
    gt_stalls_world: list[Polygon]
    gt_occupied: list[bool]
    gt_divider_occluded: list[bool]


def make_synthetic_lot(gsd_m: float = 0.08, rotation_deg: float = 17.0, seed: int = 7,
                       occupancy: float = 0.45, fade_prob: float = 0.08) -> SyntheticLot:
    rng = np.random.default_rng(seed)
    W_m, H_m = 84.0, 66.0
    w_px, h_px = int(W_m / gsd_m), int(H_m / gsd_m)
    th = math.radians(rotation_deg)
    cx, cy = W_m / 2, H_m / 2
    lot_w, lot_h = 66.0, 47.0  # lot extents in its own frame

    def L2P(pts):  # lot-local metres (x right, y down) -> image pixels
        pts = np.asarray(pts, float)
        x, y = pts[:, 0] - lot_w / 2, pts[:, 1] - lot_h / 2
        xr = x * math.cos(th) - y * math.sin(th) + cx
        yr = x * math.sin(th) + y * math.cos(th) + cy
        return np.column_stack([xr, yr]) / gsd_m

    # --- background -------------------------------------------------------------------
    img = np.zeros((h_px, w_px, 3), np.float32)
    img[:] = (78, 112, 60)  # grass
    img += rng.normal(0, 10, (h_px, w_px, 1)).astype(np.float32) * np.array([0.8, 1.0, 0.7])
    lot_px = L2P([[0, 0], [lot_w, 0], [lot_w, lot_h], [0, lot_h]])
    lot_mask = np.zeros((h_px, w_px), np.uint8)
    cv2.fillPoly(lot_mask, [np.round(lot_px).astype(np.int32)], 1)
    tex = cv2.GaussianBlur(rng.normal(0, 1, (h_px, w_px)).astype(np.float32), (0, 0), 6) * 25
    asphalt = 88 + tex + rng.normal(0, 4, (h_px, w_px))
    for c in range(3):
        img[..., c] = np.where(lot_mask > 0, asphalt + (c - 1) * 2, img[..., c])

    stalls, dividers = [], []  # stalls: polygon in lot-local metres; dividers: segments

    def add_row(x0, y0, n, width, depth, beta_deg, downward=True):
        b = math.radians(beta_deg)
        p = width / math.sin(b)
        dc, ds = depth * math.cos(b), depth * math.sin(b)
        sgn = 1 if downward else -1
        for k in range(n + 1):
            x = x0 + k * p
            dividers.append(((x, y0), (x + dc, y0 + sgn * ds)))
        for k in range(n):
            x = x0 + k * p
            stalls.append([(x, y0), (x + p, y0), (x + p + dc, y0 + sgn * ds), (x + dc, y0 + sgn * ds)])
        # end/back line along the row
        dividers.append(((x0 + dc, y0 + sgn * ds), (x0 + n * p + dc, y0 + sgn * ds)))

    # Bay 1: double loaded 90 deg (shared centre line)
    add_row(4.0, 2.0, 20, 2.6, 5.5, 90)
    add_row(4.0, 20.0, 20, 2.6, 5.5, 90, downward=False)
    add_row(4.0, 20.0, 20, 2.6, 5.5, 90)
    # Bay 2: 60 deg angled single row
    add_row(6.0, 38.5, 16, 2.6, 5.5, 60)

    # --- paint lines ------------------------------------------------------------------
    paint = np.zeros((h_px, w_px), np.float32)
    thick = max(1, int(round(0.12 / gsd_m)))
    for a, b in dividers:
        seg = np.round(L2P([a, b])).astype(np.int32)
        alpha = 0.25 if rng.random() < fade_prob else rng.uniform(0.75, 1.0)
        layer = np.zeros_like(paint)
        cv2.line(layer, tuple(seg[0]), tuple(seg[1]), 1.0, thick, cv2.LINE_AA)
        paint = np.maximum(paint, layer * alpha)
    for c in range(3):
        img[..., c] = img[..., c] * (1 - paint) + 225 * paint

    # --- cars + shadows -----------------------------------------------------------------
    occupied, div_occ = [], []
    colors = [(30, 30, 35), (200, 200, 205), (150, 20, 25), (20, 40, 120), (120, 120, 125), (235, 235, 238)]
    sun = np.array([0.6, 0.45])  # shadow offset (m)
    for poly in stalls:
        P = np.array(poly)
        if rng.random() >= occupancy:
            occupied.append(False); div_occ.append(False); continue
        occupied.append(True)
        c = P.mean(0)
        along = (P[3] - P[0]) / np.linalg.norm(P[3] - P[0])  # divider direction
        across = np.array([-along[1], along[0]])
        shift = 0.0
        sloppy = rng.random() < 0.25
        if sloppy:  # parked over a painted line
            shift = rng.choice([-1, 1]) * rng.uniform(0.9, 1.2)
        div_occ.append(bool(sloppy))
        c = c + across * shift
        hl, hw = 2.3, 0.9
        car = np.array([c + along * hl + across * hw, c + along * hl - across * hw,
                        c - along * hl - across * hw, c - along * hl + across * hw])
        sh = np.round(L2P(car + sun)).astype(np.int32)
        shadow = np.zeros((h_px, w_px), np.uint8)
        cv2.fillPoly(shadow, [sh], 1)
        img[shadow > 0] *= 0.55
        col = np.array(colors[rng.integers(len(colors))], np.float32)
        carpx = np.round(L2P(car)).astype(np.int32)
        cv2.fillPoly(img, [carpx], tuple(float(v) for v in col))
        # windshield
        ws = np.array([c + along * 1.0 + across * 0.75, c + along * 1.0 - across * 0.75,
                       c + along * 0.3 - across * 0.8, c + along * 0.3 + across * 0.8])
        cv2.fillPoly(img, [np.round(L2P(ws)).astype(np.int32)], (40, 45, 55))

    img = cv2.GaussianBlur(img, (0, 0), 0.6) + rng.normal(0, 3, img.shape)
    rgb = np.clip(img, 0, 255).astype(np.uint8)

    transform = Affine(gsd_m, 0, DEMO_ORIGIN_E, 0, -gsd_m, DEMO_ORIGIN_N)

    def P2W(px):
        xs, ys = apply_affine(transform, px[:, 0], px[:, 1])
        return Polygon(np.column_stack([xs, ys]))

    return SyntheticLot(
        rgb=rgb, transform=transform, crs=DEMO_CRS, gsd_m=gsd_m,
        lot_polygon_world=P2W(lot_px),
        gt_stalls_world=[P2W(L2P(s)) for s in stalls],
        gt_occupied=occupied, gt_divider_occluded=div_occ,
    )


def evaluate(pred: list[Polygon], gt: list[Polygon], iou_thr: float = 0.5) -> dict:
    """Greedy one-to-one IoU matching -> precision / recall / F1 / mean IoU."""
    used, ious = set(), []
    for p in pred:
        best, bj = 0.0, -1
        for j, g in enumerate(gt):
            if j in used or not p.intersects(g):
                continue
            iou = p.intersection(g).area / p.union(g).area
            if iou > best:
                best, bj = iou, j
        if best >= iou_thr:
            used.add(bj)
            ious.append(best)
    tp = len(ious)
    prec = tp / max(len(pred), 1)
    rec = tp / max(len(gt), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return {"pred": len(pred), "gt": len(gt), "tp": tp, "precision": round(prec, 4),
            "recall": round(rec, 4), "f1": round(f1, 4), "mean_iou": round(float(np.mean(ious)) if ious else 0.0, 4)}
