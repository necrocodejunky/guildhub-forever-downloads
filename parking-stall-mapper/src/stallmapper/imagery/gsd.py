"""Ground-sample-distance validation: nominal resolution and an effective-resolution check
that catches imagery which was upsampled (blurry tiles served at a deeper zoom than the
source data supports)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass
class GSDReport:
    nominal_gsd_m: float
    effective_gsd_m: float
    upsample_factor: float
    max_acceptable_gsd_m: float

    @property
    def ok(self) -> bool:
        return self.effective_gsd_m <= self.max_acceptable_gsd_m

    def message(self) -> str:
        s = (f"GSD nominal={self.nominal_gsd_m*100:.1f} cm/px, "
             f"effective~{self.effective_gsd_m*100:.1f} cm/px (upsample x{self.upsample_factor:.1f})")
        if not self.ok:
            s += (f" -- WARNING: coarser than {self.max_acceptable_gsd_m*100:.0f} cm/px; painted "
                  "lines (~10-15 cm wide) will be sub-pixel and stall results will be low confidence")
        return s


def estimate_upsample_factor(img: np.ndarray, rel_tol: float = 0.012) -> float:
    """Largest factor k such that the image has (almost) no spectral energy above 0.5/k
    cycles/px, i.e. the image looks like it was upsampled k times from coarser data.

    Sharp imagery keeps a few percent of its (mid/high-band) energy above 0.33 cycles/px even
    after JPEG compression; an image upsampled k times keeps well under 1 % above 0.5/k.
    Conservative: tends to under- rather than over-estimate k by one step.
    """
    g = img.astype(np.float32)
    if g.ndim == 3:
        g = cv2.cvtColor(g, cv2.COLOR_RGB2GRAY)
    h, w = g.shape
    if min(h, w) < 64:
        return 1.0
    if max(h, w) > 1024:  # analyse a central window for speed
        cy, cx = h // 2, w // 2
        g = g[max(0, cy - 512):cy + 512, max(0, cx - 512):cx + 512]
        h, w = g.shape
    g = g - g.mean()
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    P = np.abs(np.fft.fftshift(np.fft.fft2(g * win))) ** 2
    fy = np.fft.fftshift(np.fft.fftfreq(h))
    fx = np.fft.fftshift(np.fft.fftfreq(w))
    R = np.hypot(*np.meshgrid(fx, fy))
    base = float(P[R > 0.04].sum()) + 1e-9
    best = 1.0
    for f in (1.5, 2.0, 3.0, 4.0):
        if float(P[R > 0.5 / f].sum()) / base <= rel_tol:
            best = f
        else:
            break
    return best


def validate_gsd(rgb: np.ndarray, nominal_gsd_m: float, max_acceptable_gsd_m: float) -> GSDReport:
    factor = estimate_upsample_factor(rgb)
    rep = GSDReport(nominal_gsd_m, nominal_gsd_m * factor, factor, max_acceptable_gsd_m)
    (log.warning if not rep.ok else log.info)(rep.message())
    return rep


def resolution_score(gsd_m: float) -> float:
    """1.0 at <=7.5 cm/px, ~0.85 at 15 cm, 0 at >=40 cm (lines vanish)."""
    if gsd_m <= 0.075:
        return 1.0
    if gsd_m >= 0.40:
        return 0.0
    if gsd_m <= 0.15:
        return 1.0 - (gsd_m - 0.075) / 0.075 * 0.15
    return 0.85 * (0.40 - gsd_m) / 0.25
