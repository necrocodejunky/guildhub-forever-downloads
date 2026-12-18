"""Confidence scoring (0.00-1.00) for every stall and lot.

Components (each 0..1, combined by a weighted *geometric* mean so that one very bad signal
- e.g. 40 cm imagery - cannot be averaged away by good ones):

* resolution       effective GSD of the imagery
* contrast         divider ridge SNR (inferred dividers inherit a discounted row regularity)
* grid_residual    row-level RMS deviation from a perfect pitch grid + this stall's width error
* occlusion        vehicle / shadow coverage, harsher when a divider had to be inferred
* cross_validation inside the OSM/GIS lot polygon, IoU with mapped parking_space features,
                   GIS confirmation of the lot
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import Polygon
from shapely.strtree import STRtree

from .config import ScoringConfig
from .grid.fit import STATUS_OCCLUDED, STATUS_VISIBLE, RowFit, StallPx
from .imagery.gsd import resolution_score


@dataclass
class StallScore:
    confidence: float
    components: dict[str, float]
    flags: list[str] = field(default_factory=list)
    osm_match_iou: float = 0.0


def _divider_support(snr: float, visible: bool, row_reg: float) -> float:
    if visible:
        return float(min(1.0, 0.55 + 0.45 * (1 - math.exp(-(snr - 1.5) / 3.0))))
    return 0.55 * row_reg  # inferred from pitch: never as good as seeing it


def weighted_geomean(comp: dict[str, float], weights: dict[str, float]) -> float:
    num = sum(weights.get(k, 0) * math.log(max(v, 1e-3)) for k, v in comp.items())
    den = sum(weights.get(k, 0) for k in comp)
    return float(math.exp(num / den)) if den else 0.0


def score_stall(st: StallPx, row: RowFit, world_poly: Polygon, gsd_eff: float, lot_poly: Polygon | None,
                spaces: STRtree | None, space_geoms: list, gis_confirmed: bool, cfg: ScoringConfig) -> StallScore:
    flags: list[str] = []
    reg = row.regularity
    contrast = 0.5 * (_divider_support(st.left.snr, st.left.visible, reg)
                      + _divider_support(st.right.snr, st.right.visible, reg))
    width_err = abs(st.width_m - row.pitch_m)
    grid = math.exp(-(row.residual_m / 0.10) ** 2) * math.exp(-(width_err / 0.20) ** 2)
    inferred = not (st.left.visible and st.right.visible)
    occ = 1.0 - (0.6 if inferred else 0.15) * st.vehicle_overlap - 0.5 * st.shadow_ratio
    occ = float(np.clip(occ, 0.05, 1.0))

    xval = 0.80  # neutral when no independent evidence exists
    best_iou = 0.0
    if lot_poly is not None and not lot_poly.is_empty:
        inside = world_poly.intersection(lot_poly).area / max(world_poly.area, 1e-9)
        if inside < 0.6:
            flags.append("OUTSIDE_LOT_PRIOR")
        xval = 0.6 + 0.3 * inside
    if spaces is not None and space_geoms:
        for i in spaces.query(world_poly):
            g = space_geoms[int(i)]
            if g.geom_type in ("Polygon", "MultiPolygon"):
                best_iou = max(best_iou, world_poly.intersection(g).area / max(world_poly.union(g).area, 1e-9))
            elif world_poly.contains(g):  # node-mapped parking_space
                best_iou = max(best_iou, 0.6)
        if best_iou >= 0.5:
            xval = min(1.0, xval + 0.15)
        elif best_iou == 0.0 and lot_poly is not None:
            flags.append("NO_OSM_SPACE_MATCH")
    if gis_confirmed:
        xval = min(1.0, xval + 0.05)

    comp = {"resolution": resolution_score(gsd_eff), "contrast": contrast, "grid_residual": grid,
            "occlusion": occ, "cross_validation": xval}
    conf = weighted_geomean(comp, cfg.weights)
    if st.status != STATUS_VISIBLE:
        flags.append(st.status)
    if st.status == STATUS_OCCLUDED:
        flags.append("DIVIDER_INFERRED_FROM_PITCH")
    if gsd_eff > 0.15:
        flags.append("LOW_RESOLUTION")
    if st.shadow_ratio > 0.3:
        flags.append("SHADOW")
    if row.residual_m > 0.10:
        flags.append("IRREGULAR_ROW")
    if conf < cfg.review_threshold:
        flags.append("BELOW_THRESHOLD")
    return StallScore(round(conf, 3), {k: round(v, 3) for k, v in comp.items()}, flags, round(best_iou, 3))


@dataclass
class LotScore:
    confidence: float
    n_stalls: int
    n_flagged: int
    capacity_prior: int | None
    capacity_agreement: float | None
    needs_review: bool
    flags: list[str]


def score_lot(stall_scores: list[StallScore], capacity: int | None, gsd_ok: bool, cfg: ScoringConfig) -> LotScore:
    n = len(stall_scores)
    flags: list[str] = []
    if n == 0:
        return LotScore(0.0, 0, 0, capacity, None, True, ["NO_STALLS_DETECTED"])
    confs = np.array([s.confidence for s in stall_scores])
    n_flag = int((confs < cfg.review_threshold).sum())
    conf = float(np.mean(confs))
    agree = None
    if capacity:
        agree = min(n, capacity) / max(n, capacity)
        conf *= 0.7 + 0.3 * agree
        if agree < 0.9:
            flags.append("CAPACITY_MISMATCH")
    if not gsd_ok:
        flags.append("LOW_RESOLUTION")
    needs = conf < cfg.review_threshold or n_flag / n > cfg.lot_flag_fraction or not gsd_ok
    if needs:
        flags.append("NEEDS_REVIEW")
    return LotScore(round(conf, 3), n, n_flag, capacity, None if agree is None else round(agree, 3), needs, flags)
