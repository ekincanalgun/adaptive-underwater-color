"""Tüm adımları birleştiren ana akış.

Tam çözünürlük: ANALİZ (bölgeler, kural, CLAHE miktarı) her zaman uzun kenarı max_side
(640) olan küçük bir kopyada yapılır; çıkan katsayı haritaları orijinal boyuta büyütülüp
düzeltme ORİJİNAL fotoğrafa uygulanır. Bunu bir terziye benzetebiliriz: ölçü küçük bir
kalıp üzerinde alınır, kumaş gerçek boyutunda kesilir. Böylece detay kaybolmaz.
Fotoğraf zaten 640 px veya daha küçükse (deneylerde olduğu gibi) iki kopya aynıdır.
"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import Params
from .contrast import clahe_amount_grid
from .correction import apply_correction
from .dehaze import limit_red_overshoot, protect_highlights, remove_veil, water_map
from .global_blend import blend_toward_global
from .image_io import read_image, resize_max_side
from .postprocess import postprocess
from .regions import RegionStats, analyze_regions
from .rule import Correction, compute_correction
from .smoothing import blocky, coefficient_maps, neighbor_average, upsample


@dataclass
class EnhanceResult:
    output: np.ndarray        # son görüntü (RGB, 0-1), girdiyle aynı boyutta
    corrected: np.ndarray     # yalnızca renk/parlaklık düzeltmesi, CLAHE öncesi
    stats: RegionStats        # bölge ortalamaları (analiz kopyasında)
    correction: Correction    # bölge başına s, w, ρ, kazanç, gamma
    gain_map: np.ndarray      # (H, W, 3) piksel başına kazanç
    gamma_map: np.ndarray     # (H, W)    piksel başına gamma
    beta: float = 1.0         # harmanlama oranı: 0 = tamamen global, 1 = tamamen bölgesel
    clahe_amount: np.ndarray | None = None   # (rows, cols) bölge başına CLAHE miktarı a


def grid_to_map(grid: np.ndarray, height: int, width: int, kernel: int, smooth: bool) -> np.ndarray:
    """Bölge ızgarasındaki tek bir değeri (ör. CLAHE miktarı) piksel haritasına çevirir (5. adımla aynı yol)."""
    if smooth:
        return upsample(neighbor_average(grid, kernel), height, width)
    return blocky(grid, height, width)


def enhance(img: np.ndarray, p: Params = Params()) -> EnhanceResult:
    """Okunmuş bir RGB 0-1 görüntüyü iyileştirir; sonuç girdiyle aynı boyuttadır.

    Kullanıcı hiçbir ayar yapmaz; düzeltme miktarına görüntünün kendisi karar verir.
    """
    h, w = img.shape[:2]
    small = resize_max_side(img, p.max_side)                                       # 1 (analiz kopyası)
    scale = max(h, w) / max(small.shape[:2])

    stats = analyze_regions(small, p.grid_rows, p.grid_cols, p.trim_percent)      # 2-3
    corr = compute_correction(stats.mean_rgb, p)                                   # 4 (+ renk koruma, dinamik sınır)
    beta = 1.0
    if p.use_global_blend:
        corr, beta = blend_toward_global(small, corr, p)                           # 4b
    gain_map, gamma_map = coefficient_maps(corr.gains, corr.gamma, h, w,           # 5 (doğrudan tam boyuta)
                                           p.smooth_kernel, p.use_smoothing)
    if p.use_dehaze:  # görsel mod: parlak yerler pembeleşmesin
        gain_map = protect_highlights(img, gain_map)                               # 6a
    corrected = apply_correction(img, gain_map, gamma_map)                         # 6
    if p.use_red_guard:  # görsel mod: eklenen kırmızı taşmasın
        water = water_map(small)
        if water.shape != (h, w):
            water = cv2.resize(water, (w, h), interpolation=cv2.INTER_LINEAR)
        corrected = limit_red_overshoot(corrected, img, water,
                                        p.red_q_dark, p.red_q_bright)              # 6b
    if p.use_dehaze:     # görsel mod: renksiz sis perdesi
        corrected = remove_veil(corrected, p.dehaze_lo, p.dehaze_hi, p.dehaze_strength,
                                p.dehaze_color_boost)                              # 6c

    amount_grid = None
    if not p.use_postprocess:
        output = corrected
    elif p.use_adaptive_clahe:
        small_corr = corrected if corrected.shape == small.shape else resize_max_side(corrected, p.max_side)
        amount_grid = clahe_amount_grid(small_corr, p)                             # 7a (bizim kural)
        amount_map = grid_to_map(amount_grid, h, w, p.smooth_kernel, p.use_smoothing)
        output = postprocess(corrected, p, amount_map, scale)                      # 7
    else:
        output = postprocess(corrected, p, None, scale)                            # 7 (her yere aynı)
    return EnhanceResult(output, corrected, stats, corr, gain_map, gamma_map, beta, amount_grid)


def enhance_file(path: str | Path, p: Params = Params(),
                 full_res: bool = False) -> tuple[np.ndarray, EnhanceResult]:
    """Dosyayı okuyup iyileştirir. (orijinal, sonuç) döndürür.

    full_res=False: fotoğraf 640 px'e küçültülür (deneylerdeki gibi).
    full_res=True : orijinal boyutta (en fazla output_max_side) düzeltilir.
    """
    img = read_image(path, p.output_max_side if full_res else p.max_side)         # 1
    return img, enhance(img, p)
