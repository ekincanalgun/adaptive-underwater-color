"""Tüm adımları birleştiren ana akış."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Params
from .correction import apply_correction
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


def enhance(img: np.ndarray, p: Params = Params()) -> EnhanceResult:
    """Okunmuş (ve küçültülmüş) bir RGB 0-1 görüntüyü iyileştirir.

    Kullanıcı hiçbir ayar yapmaz; düzeltme miktarına görüntünün kendisi karar verir.
    """
    h, w = img.shape[:2]
    stats = analyze_regions(img, p.grid_rows, p.grid_cols, p.trim_percent)        # 2-3
    corr = compute_correction(stats.mean_rgb, p)                                   # 4
    gain_map, gamma_map = coefficient_maps(corr.gains, corr.gamma, h, w,           # 5
                                           p.smooth_kernel, p.use_smoothing)
    corrected = apply_correction(img, gain_map, gamma_map)                         # 6
    output = postprocess(corrected, p) if p.use_postprocess else corrected        # 7
    return EnhanceResult(output, corrected, stats, corr, gain_map, gamma_map)


def enhance_file(path: str | Path, p: Params = Params()) -> tuple[np.ndarray, EnhanceResult]:
    """Dosyayı okuyup küçültür ve iyileştirir. (orijinal, sonuç) döndürür."""
    img = read_image(path, p.max_side)                                             # 1
    return img, enhance(img, p)
