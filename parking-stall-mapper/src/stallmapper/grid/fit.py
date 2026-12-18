"""Deterministic stall-grid fitting.

For each candidate (divider orientation x layout family) we warp the marking-strength map
into a *canonical frame* in which the parking-row axis is horizontal and the stall dividers
are vertical (a rotation followed by a shear for 60/45 deg stalls). In that frame:

1. Rows ("bays") are horizontal bands with strong vertical-ridge energy whose height matches
   the stall depth (double-loaded bays are split in two).
2. Within each row the along-row divider profile is periodic. The pitch is estimated by
   autocorrelation inside the allowed width range, the phase by comb matching, and both are
   refined by least squares on dividers that are actually visible.
3. Every predicted divider position is checked for local evidence. Missing dividers between
   visible ones are *inferred* from the row pitch and tagged (OCCLUDED_BY_VEHICLE when a
   vehicle covers the stall, INFERRED_FADED otherwise) instead of being dropped.

The best candidate is accepted, its rows are removed from the lot mask, and the search is
repeated so that lots with mixed layouts (e.g. a 90 deg block plus an angled block) work.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.ndimage import maximum_filter1d
from shapely.geometry import Polygon as ShpPolygon

from ..config import GridConfig, StallSpec
from ..vision.markings import dominant_angles

log = logging.getLogger(__name__)

STATUS_VISIBLE = "VISIBLE"
STATUS_OCCLUDED = "OCCLUDED_BY_VEHICLE"
STATUS_FADED = "INFERRED_FADED"


@dataclass
class Divider:
    u: float  # canonical along-row coordinate (px)
    snr: float
    visible: bool


@dataclass
class StallPx:
    corners_px: np.ndarray  # (4,2) image col,row
    row_index: int
    index_in_row: int
    left: Divider
    right: Divider
    width_m: float
    depth_m: float
    angle_deg: int
    status: str = STATUS_VISIBLE
    vehicle_overlap: float = 0.0
    shadow_ratio: float = 0.0


@dataclass
class RowFit:
    row_index: int
    angle_deg: int
    divider_angle_img: float
    pitch_m: float
    residual_m: float
    n_visible: int
    n_inferred: int
    mean_snr: float
    corners_px: np.ndarray
    stalls: list[StallPx] = field(default_factory=list)

    @property
    def regularity(self) -> float:
        frac = self.n_visible / max(self.n_visible + self.n_inferred, 1)
        return float(frac * math.exp(-(self.residual_m / 0.10) ** 2))


@dataclass
class _Frame:
    A: np.ndarray  # 2x3 image -> canonical
    Ainv: np.ndarray  # 2x3 canonical -> image
    size: tuple[int, int]  # (w, h)
    beta_signed: float = 90.0


def _unit(deg: float) -> np.ndarray:
    r = math.radians(deg)
    return np.array([math.cos(r), math.sin(r)])


def _make_frame(div_deg: float, beta_signed: float, shape: tuple[int, int]) -> _Frame | None:
    d = _unit(div_deg)
    r = _unit(div_deg - beta_signed)  # row axis
    n = np.array([-r[1], r[0]])
    nd = float(n @ d)
    if abs(nd) < 0.3:
        return None
    c = float(r @ d) / nd
    M = np.array([r - c * n, n])  # 2x2
    h, w = shape
    corners = np.array([[0, 0], [w, 0], [0, h], [w, h]], float)
    cc = corners @ M.T
    off = -cc.min(0)
    size = np.ceil(cc.max(0) + off).astype(int) + 1
    A = np.hstack([M, off[:, None]])
    Minv = np.linalg.inv(M)
    Ainv = np.hstack([Minv, (-Minv @ off)[:, None]])
    return _Frame(A, Ainv, (int(size[0]), int(size[1])), beta_signed)


def _to_img(fr: _Frame, pts: np.ndarray) -> np.ndarray:
    return pts @ fr.Ainv[:, :2].T + fr.Ainv[:, 2]


def _runs(mask1d: np.ndarray) -> list[tuple[int, int]]:
    out, start = [], None
    for i, v in enumerate(mask1d):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask1d)))
    return out


def _estimate_pitch(profile: np.ndarray, pmin: float, pmax: float) -> float | None:
    x = profile - profile.mean()
    if not np.any(x):
        return None
    n = len(x)
    lo, hi = int(math.floor(pmin)), int(math.ceil(pmax))
    if hi >= n // 2:
        hi = n // 2 - 1
    if hi <= lo:
        return None
    ac = np.correlate(x, x, mode="full")[n - 1:]
    ac = ac / (ac[0] + 1e-9)
    lags = np.arange(lo, hi + 1)
    k = int(lags[np.argmax(ac[lo:hi + 1])])
    off = 0.0
    if 0 < k < len(ac) - 1:
        l, c, r = ac[k - 1], ac[k], ac[k + 1]
        den = l - 2 * c + r
        if den < 0:  # only a true local maximum gets parabolic refinement
            off = float(np.clip(0.5 * (l - r) / den, -0.5, 0.5))
    return float(np.clip(k + off, pmin, pmax))


def _fit_row(profile: np.ndarray, valid: np.ndarray, pmin: float, pmax: float,
             cfg: GridConfig, veh_profile: np.ndarray | None = None) -> tuple[list[Divider], float, float] | None:
    """Returns (dividers, pitch_px, residual_px) for one row band profile."""
    idx = np.nonzero(valid)[0]
    if len(idx) < pmin * cfg.min_stalls_per_row:
        return None
    a, b = idx.min(), idx.max() + 1
    prof = profile[a:b].copy()
    pitch = _estimate_pitch(prof, pmin, pmax)
    if pitch is None or not np.isfinite(pitch) or pitch < 2:
        return None
    # local background for SNR
    win = int(max(5, pitch))
    bg = np.convolve(prof, np.ones(win) / win, mode="same")
    mad_noise = 1.4826 * float(np.median(np.abs(prof - np.median(prof)))) + 1e-6
    # comb phase search
    phases = np.arange(0, pitch, 0.5)
    best_phase, best_score = 0.0, -1.0
    xs = np.arange(len(prof))
    for ph in phases:
        pos = np.arange(ph, len(prof), pitch)
        sc = np.interp(pos, xs, prof).sum()
        if sc > best_score:
            best_phase, best_score = ph, sc
    search = max(1.0, cfg.divider_search_frac * pitch)
    lmax = maximum_filter1d(prof, size=max(3, int(2 * search) | 1))
    # Reference divider height = upper-median of peaks at the comb positions; noise floor is
    # tied to it so that a near-empty profile cannot produce huge SNRs.
    comb = np.arange(best_phase, len(prof), pitch)
    heights = np.array([prof[int(max(0, p - search)):int(min(len(prof), p + search + 1))].max(initial=0)
                        for p in comb])
    ref = float(np.percentile(heights, 75)) if heights.size else 0.0
    if ref <= 0:
        return None
    noise = max(mad_noise, 0.08 * ref)
    ph_fit, pitch_fit = best_phase, pitch
    # Iterate: locate peaks near predictions, refine pitch/phase by LSQ on visible ones.
    for _ in range(3):
        pos_pred = np.arange(best_phase, len(prof), pitch)
        obs, snr, vis = [], [], []
        for p in pos_pred:
            lo, hi = int(max(0, p - search)), int(min(len(prof), p + search + 1))
            if hi - lo < 2:
                obs.append(p); snr.append(0.0); vis.append(False); continue
            j = lo + int(np.argmax(prof[lo:hi]))
            is_peak = prof[j] >= lmax[j] - 1e-9 and prof[j] >= 0.3 * ref
            s = min((prof[j] - bg[j]) / noise, 50.0) if is_peak else 0.0
            obs.append(float(j)); snr.append(float(max(s, 0))); vis.append(s >= cfg.min_divider_snr)
        vis_arr = np.array(vis)
        if vis_arr.sum() < 3:
            return None
        ks = np.arange(len(pos_pred))[vis_arr]
        ob = np.array(obs)[vis_arr]
        A = np.column_stack([np.ones_like(ks, dtype=float), ks.astype(float)])
        (ph_new, pitch_new), *_ = np.linalg.lstsq(A, ob, rcond=None)
        if not (pmin * 0.9 <= pitch_new <= pmax * 1.1):
            break
        ph_fit, pitch_fit = float(ph_new), float(pitch_new)  # aligned with this pass's numbering
        best_phase, pitch = ph_fit % pitch_fit, pitch_fit
    # Index-aligned with obs/snr/vis (same divider numbering as the last search pass).
    pos_pred = ph_fit + pitch_fit * np.arange(len(obs))
    resid = np.array(obs)[vis_arr] - pos_pred[vis_arr]
    residual_px = float(np.sqrt(np.mean(resid ** 2))) if resid.size else 0.0
    # Keep dividers from first to last visible (interior gaps are inferred).
    vis_idx = np.nonzero(vis_arr)[0]
    first, last = int(vis_idx.min()), int(vis_idx.max())
    # Row ends: a car parked over the end divider hides it. Extend up to 2 stalls per end
    # when the extension lies on pavement and is supported by a vehicle or weak paint.
    vp = veh_profile[a:b] if veh_profile is not None else np.zeros(len(prof))
    n_pred = len(pos_pred)

    def _supported(k_in: int, k_out: int) -> bool:
        if not (0 <= k_out < n_pred):
            return False
        lo, hi = sorted((pos_pred[k_in], pos_pred[k_out]))
        lo_i, hi_i = int(max(0, lo)), int(min(len(prof), hi + 1))
        if hi_i - lo_i < 0.8 * pitch:  # runs off the pavement / profile
            return False
        return snr[k_out] >= 0.5 * cfg.min_divider_snr or float(vp[lo_i:hi_i].mean()) >= 0.3

    for _ in range(2):
        if _supported(first, first - 1):
            first -= 1
    for _ in range(2):
        if _supported(last, last + 1):
            last += 1
    divs = []
    for k in range(first, last + 1):
        u = (obs[k] if vis[k] else pos_pred[k]) + a
        divs.append(Divider(float(u), snr[k], bool(vis[k])))
    if len(divs) - 1 < cfg.min_stalls_per_row:
        return None
    return divs, pitch, residual_px


def _refine_band(D: np.ndarray, divs: list[Divider], a: float, b: float, dmin: float, dmax: float,
                 parallel: bool = False) -> tuple[float, float] | None:
    """Snap a row band's outer edges to where its visible dividers actually start/end.
    Dividers that continue past ONE edge (double-loaded bays) keep the split edge. If they run
    past BOTH edges they are long lane/edge lines, not stall dividers -> None (reject row)."""
    cols = [int(round(d.u)) for d in divs if d.visible]
    if len(cols) < 3:
        return a, b
    h, w = D.shape
    lo, hi = int(max(0, a - 1.6 * dmax)), int(min(h, b + 1.6 * dmax))
    sub = np.stack([D[lo:hi, max(0, c - 1):min(w, c + 2)].max(1) for c in cols if 0 <= c < w], 1)
    prof = np.median(sub, 1)
    core = prof[int(a) - lo:int(b) - lo]
    if core.size == 0 or core.max() <= 0:
        return a, b
    on = prof >= 0.4 * float(np.median(core))
    mid = int((a + b) / 2) - lo
    if not (0 <= mid < len(on)) or not on[mid]:
        return a, b
    i0 = mid
    while i0 > 0 and on[i0 - 1]:
        i0 -= 1
    i1 = mid
    while i1 < len(on) - 1 and on[i1 + 1]:
        i1 += 1
    top, bot = lo + i0, lo + i1 + 1
    ext_top, ext_bot = a - top, bot - b
    if ext_top > 0.25 * dmin and ext_bot > 0.25 * dmin:
        return None  # runs past both edges
    if max(ext_top, ext_bot) > 1.35 * dmax:
        return None  # longer than a back-to-back pair of stalls: a lane/edge line
    if parallel and max(ext_top, ext_bot) > 0.25 * dmin:
        return None  # parallel-stall dividers are short marks bounded on both sides
    na = a if top < a - 0.25 * dmin else max(float(top), a - 0.4 * dmax)
    nb = b if bot > b + 0.25 * dmin else min(float(bot), b + 0.4 * dmax)
    if dmin * 0.9 <= nb - na <= dmax * 1.05:
        return na, nb
    return a, b


def _interior_line(S: np.ndarray, divs: list[Divider], a: float, b: float) -> float:
    """Strongest along-row paint line inside the band's middle 60 %. Stall interiors are
    paint-free; the median over u ignores cars and short marks, so only a continuous line
    (e.g. another row's end divider) scores high."""
    u0, u1 = int(divs[0].u), int(divs[-1].u)
    h = b - a
    v0, v1 = int(a + 0.2 * h), int(b - 0.2 * h)
    if v1 <= v0 or u1 - u0 < 4:
        return 0.0
    sub = S[v0:v1, u0:u1]
    return float(np.median(sub, axis=1).max()) if sub.size else 0.0


def _candidate(strength: np.ndarray, mask: np.ndarray, gsd: float, div_deg: float, beta_signed: float,
               spec: StallSpec, cfg: GridConfig, veh: np.ndarray | None = None) -> tuple[float, list[dict], _Frame] | None:
    fr = _make_frame(div_deg, beta_signed, strength.shape)
    if fr is None:
        return None
    beta = abs(beta_signed)
    sinb = math.sin(math.radians(beta))
    S = cv2.warpAffine(strength, fr.A, fr.size, flags=cv2.INTER_LINEAR, borderValue=0)
    M = cv2.warpAffine(mask.astype(np.uint8), fr.A, fr.size, flags=cv2.INTER_NEAREST, borderValue=0)
    Vh = (cv2.warpAffine(veh.astype(np.float32), fr.A, fr.size, flags=cv2.INTER_NEAREST, borderValue=0)
          if veh is not None else None)
    dmin, dmax = (d * sinb / gsd for d in spec.depth_m)
    pmin, pmax = (w / sinb / gsd for w in spec.width_m)
    # vertical ridge response: average along v, minus along-u background
    L = max(3, int(0.45 * dmin))
    V = cv2.blur(S, (1, L))
    Vbg = cv2.blur(V, (max(3, int(pmin * 0.8)) | 1, 1))
    D_full = np.clip(V - Vbg, 0, None)  # unmasked: line extents must see already-fitted rows
    D = D_full * (M > 0)
    # rows: v-profile of ridge energy normalised by mask width
    width = np.maximum(M.sum(1), 1)
    py = D.sum(1) / width
    py = np.convolve(py, np.ones(3) / 3, mode="same")
    if py.max() <= 0:
        return None
    rows = []
    for v0, v1 in _runs(py > 0.30 * py.max()):
        h = v1 - v0
        if h < 0.6 * dmin:
            continue
        n_rows = max(1, int(round(h / ((dmin + dmax) / 2))))
        if n_rows > 2:
            n_rows = 2 if h <= 2.4 * dmax else n_rows
        for r in range(n_rows):
            a = v0 + r * h / n_rows
            b = v0 + (r + 1) * h / n_rows
            hh = b - a
            if hh > dmax:  # snap to max depth, centred
                c = (a + b) / 2
                a, b = c - dmax / 2, c + dmax / 2
            elif hh < dmin * 0.85:
                continue
            rows.append((a, b))
    fits, total = [], 0.0
    for (a, b) in rows:
        ia, ib = int(math.floor(a)), int(math.ceil(b))
        band = D[ia:ib]
        mband = M[ia:ib]
        cover = mband.mean(0)
        prof = band.sum(0) / np.maximum(mband.sum(0), 1)
        vprof = Vh[ia:ib].mean(0) if Vh is not None else None
        res = _fit_row(prof, cover > 0.5, pmin, pmax, cfg, vprof)
        if res is None:
            continue
        divs, pitch, resid = res
        nvis = sum(d.visible for d in divs)
        mean_snr = float(np.mean([d.snr for d in divs if d.visible]))
        # Row acceptance gates: a real painted row is mostly visible and very regular.
        if (nvis / len(divs) < cfg.min_visible_fraction or resid * gsd * sinb > cfg.max_row_residual_m
                or mean_snr < 1.5 * cfg.min_divider_snr):
            continue
        q = nvis * min(mean_snr, 10) * math.exp(-(resid * gsd / 0.15) ** 2)
        band = _refine_band(D_full, divs, a, b, dmin, dmax, parallel=spec.angle_deg == 0)
        if band is None:
            continue
        a, b = band
        if _interior_line(S, divs, a, b) > cfg.max_interior_paint:
            continue  # a painted line runs lengthwise through the "stalls": not a stall row
        total += q
        fits.append({"v0": a, "v1": b, "dividers": divs, "pitch_px": pitch, "resid_px": resid,
                     "nvis": nvis, "mean_snr": mean_snr})
    if not fits:
        return None
    return total, fits, fr


def _mask_axes(mask: np.ndarray) -> list[float]:
    """Edge orientations of the mask's minimum-area rectangle (lot / bay outline)."""
    pts = cv2.findNonZero(mask.astype(np.uint8))
    if pts is None:
        return []
    (_, _), (_, _), ang = cv2.minAreaRect(pts)
    return [float(ang % 180), float((ang + 90) % 180)]


def _layout_candidates(angles: list[float], mask: np.ndarray, specs: list[StallSpec],
                       tol_deg: float = 8.0):
    """Pair a divider orientation with an *observed* row-axis orientation (lines running along
    the row, or the lot outline) and keep pairs whose included angle is a legal stall angle.
    Returns (divider_deg, signed_beta, spec, prior_weight)."""
    row_axes = list(angles) + _mask_axes(mask)
    out, seen = [], set()
    for d in angles:
        for r in row_axes:
            beta = ((d - r + 90.0) % 180.0) - 90.0  # signed, (-90, 90]
            for spec in specs:
                B = 90 if spec.angle_deg in (0, 90) else spec.angle_deg
                if abs(abs(beta) - B) <= tol_deg:
                    sb = float(B if B == 90 else math.copysign(B, beta))
                    key = (round(d, 1), sb, spec.angle_deg)
                    if key not in seen:
                        seen.add(key)
                        out.append((d, sb, spec, 1.0))
    if not out:  # no row-axis evidence: allow any legal angle, prefer 90 deg
        for d in angles:
            for spec in specs:
                B = 90 if spec.angle_deg in (0, 90) else spec.angle_deg
                for sgn in ((1,) if B == 90 else (1, -1)):
                    out.append((d, float(sgn * B), spec, 1.0 if B == 90 else 0.7))
    return out


def fit_lot(strength: np.ndarray, mask: np.ndarray, binary: np.ndarray, gsd: float,
            cfg: GridConfig, veh_mask: np.ndarray | None = None, max_blocks: int = 4) -> list[RowFit]:
    """Fit stall rows for one lot. Returns rows with stall polygons in image pixels."""
    remaining = mask.astype(np.uint8).copy()
    rows_out: list[RowFit] = []
    row_counter = 0
    for _block in range(max_blocks):
        if remaining.sum() * gsd * gsd < 2.4 * 5.0 * cfg.min_stalls_per_row:
            break
        rem_bin = binary * (remaining > 0).astype(np.uint8)
        angles = dominant_angles(rem_bin, gsd, top_k=4)
        best = None
        for div_deg, beta_signed, spec, prior in _layout_candidates(angles, remaining, cfg.layouts):
            cand = _candidate(strength, remaining, gsd, div_deg, beta_signed, spec, cfg, veh_mask)
            if cand and (best is None or cand[0] * prior > best[0]):
                best = (cand[0] * prior, cand[1], cand[2], spec, div_deg)
        if best is None or best[0] <= 0:
            break
        # Sub-degree refinement of the winning orientation (histogram peaks are ~1 deg coarse).
        _, _, _, spec_b, div_b = best
        beta_b = 90.0 if spec_b.angle_deg in (0, 90) else best[2].beta_signed
        for dd in (-2.0, -1.0, -0.5, 0.5, 1.0, 2.0):
            cand = _candidate(strength, remaining, gsd, div_b + dd, beta_b, spec_b, cfg, veh_mask)
            if cand and cand[0] > best[0]:
                best = (cand[0], cand[1], cand[2], spec_b, div_b + dd)
        _, fits, fr, spec, div_deg = best
        beta = 90 if spec.angle_deg in (0, 90) else spec.angle_deg
        sinb = math.sin(math.radians(beta))
        for f in fits:
            v0, v1 = f["v0"], f["v1"]
            divs: list[Divider] = f["dividers"]
            u0, u1 = divs[0].u, divs[-1].u
            corners = _to_img(fr, np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]]))
            rpoly = ShpPolygon(corners)
            if any(rpoly.intersection(ShpPolygon(o.corners_px)).area > 0.3 * min(rpoly.area, ShpPolygon(o.corners_px).area)
                   for o in rows_out):
                continue  # duplicate of an accepted row
            row = RowFit(row_counter, spec.angle_deg, div_deg, f["pitch_px"] * gsd * sinb,
                         f["resid_px"] * gsd * sinb, f["nvis"], sum(not d.visible for d in divs),
                         f["mean_snr"], corners)
            for k in range(len(divs) - 1):
                L, R = divs[k], divs[k + 1]
                c = _to_img(fr, np.array([[L.u, v0], [R.u, v0], [R.u, v1], [L.u, v1]]))
                row.stalls.append(StallPx(c, row_counter, k, L, R, (R.u - L.u) * gsd * sinb,
                                          (v1 - v0) * gsd / sinb, spec.angle_deg))
            rows_out.append(row)
            row_counter += 1
            removed = np.zeros_like(remaining)
            cv2.fillPoly(removed, [np.round(corners).astype(np.int32)], 1)
            pad = max(3, int(round(0.6 / gsd)))
            removed = cv2.dilate(removed, np.ones((pad, pad), np.uint8))
            remaining[removed > 0] = 0
    return rows_out


def tag_occlusion(rows: list[RowFit], veh_mask: np.ndarray, luminance: np.ndarray, lot_mask: np.ndarray) -> None:
    """Fill vehicle_overlap / shadow_ratio and set each stall's status."""
    lum_ref = float(np.median(luminance[lot_mask > 0])) if (lot_mask > 0).any() else 0.5
    shadow = luminance < 0.55 * lum_ref
    h, w = veh_mask.shape
    for row in rows:
        for st in row.stalls:
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [np.round(st.corners_px).astype(np.int32)], 1)
            area = max(int(m.sum()), 1)
            st.vehicle_overlap = float((veh_mask & m).sum() / area)
            st.shadow_ratio = float((shadow & (m > 0)).sum() / area)
            inferred = not (st.left.visible and st.right.visible)
            if not inferred:
                st.status = STATUS_VISIBLE
            elif st.vehicle_overlap >= 0.25:
                st.status = STATUS_OCCLUDED
            else:
                st.status = STATUS_FADED

