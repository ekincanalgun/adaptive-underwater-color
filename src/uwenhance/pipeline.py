"""Tüm adımları birleştiren ana akış."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Params
from .correction import apply_correction
from .dehaze import limit_red_overshoot, protect_highlights, remove_veil, water_map
from .global_blend import blend_toward_global
from .image_io import read_image
from .postprocess import postprocess
from .regions import RegionStats, analyze_regions
from .rule import Correction, compute_correction
from .smoothing import coefficient_maps


@dataclass
class EnhanceResult:
    output: np.ndarray        # son görüntü (RGB, 0-1)
    corrected: np.ndarray     # yalnızca renk/parlaklık düzeltmesi, CLAHE öncesi
    stats: RegionStats        # bölge ortalamaları
    correction: Correction    # bölge başına s, w, kazanç, gamma
    gain_map: np.ndarray      # (H, W, 3) piksel başına kazanç
    gamma_map: np.ndarray     # (H, W)    piksel başına gamma
    beta: float = 1.0         # harmanlama oranı: 0 = tamamen global, 1 = tamamen bölgesel


def enhance(img: np.ndarray, p: Params = Params()) -> EnhanceResult:
    """Okunmuş (ve küçültülmüş) bir RGB 0-1 görüntüyü iyileştirir.

    Kullanıcı hiçbir ayar yapmaz; düzeltme miktarına görüntünün kendisi karar verir.
    """
    h, w = img.shape[:2]
    stats = analyze_regions(img, p.grid_rows, p.grid_cols, p.trim_percent)        # 2-3
    corr = compute_correction(stats.mean_rgb, p)                                   # 4
    beta = 1.0
    if p.use_global_blend:
        corr, beta = blend_toward_global(img, corr, p)                             # 4b
    gain_map, gamma_map = coefficient_maps(corr.gains, corr.gamma, h, w,           # 5
                                           p.smooth_kernel, p.use_smoothing)
    if p.use_dehaze:  # görsel mod: parlak yerler pembeleşmesin
        gain_map = protect_highlights(img, gain_map)                               # 6a
    corrected = apply_correction(img, gain_map, gamma_map)                         # 6
    if p.use_red_guard:  # görsel mod: eklenen kırmızı taşmasın
        corrected = limit_red_overshoot(corrected, img, water_map(img),
                                        p.red_q_dark, p.red_q_bright)              # 6b
    if p.use_dehaze:     # görsel mod: renksiz sis perdesi
        corrected = remove_veil(corrected, p.dehaze_lo, p.dehaze_hi, p.dehaze_strength,
                                p.dehaze_color_boost)                              # 6c
    output = postprocess(corrected, p) if p.use_postprocess else corrected        # 7
    return EnhanceResult(output, corrected, stats, corr, gain_map, gamma_map, beta)


def enhance_file(path: str | Path, p: Params = Params()) -> tuple[np.ndarray, EnhanceResult]:
    """Dosyayı okuyup küçültür ve iyileştirir. (orijinal, sonuç) döndürür."""
    img = read_image(path, p.max_side)                                             # 1
    return img, enhance(img, p)