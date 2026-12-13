"""4b. adım: bölgesel düzeltmeyi gerektiğinde tek-ayarlı (global) düzeltmeye doğru çekmek.

Neden? Fotoğrafın her yeri aynı şekilde bozuksa (ör. baştan sona yeşil sis) ya da her
yeri zaten iyiyse, 64 karenin her birine ayrı karar vermenin bir faydası yok; tersine
küçük kare farkları gereksiz dalgalanma getirir. Bu durumda en iyisi tüm fotoğrafa
tek bir ayar uygulamaktır. Bozulma bölgeden bölgeye değişiyorsa bölgesel düzeltme kalır.

    yayılım  = std(s)                                   (s: karelerin bozulma skoru)
    β        = smoothstep(blend_s0, blend_s1, yayılım)  (0 = global, 1 = bölgesel)
    kazanç   = β · bölgesel_kazanç + (1 - β) · global_kazanç
    gamma    = β · bölgesel_gamma  + (1 - β) · 1

Global katsayılar baselines.global_gray_world ile birebir aynı şekilde hesaplanır;
böylece β = 0 olduğunda sonucumuz karşılaştırma yöntemiyle aynı olur.
Kendi kodumuz, yalnızca NumPy.
"""
from dataclasses import replace

import numpy as np

from .config import Params
from .regions import trimmed_stats
from .rule import Correction, channel_gains, smoothstep


def score_spread(score: np.ndarray) -> float:
    """Karelerin bozulma skorlarının standart sapması: 'bozulma ne kadar bölgesel?'"""
    return float(np.std(score))


def global_coefficients(img: np.ndarray, p: Params) -> np.ndarray:
    """Tüm fotoğraf için tek kazanç üçlüsü (gR, gG, gB); karşılaştırma yöntemiyle aynı."""
    mean_rgb = trimmed_stats(img.reshape(-1, 3), p.trim_percent)[:3]
    return channel_gains(mean_rgb, np.float32(1.0), p).astype(np.float32)


def blend_toward_global(img: np.ndarray, corr: Correction, p: Params,
                        beta: float | None = None) -> tuple[Correction, float]:
    """Bölgesel katsayıları yayılıma göre global katsayılarla harmanlar. (yeni düzeltme, β) döndürür.

    beta verilirse yayılıma bakılmaz, o kullanılır (ör. karşılaştırma için β = 0: tamamen global).
    """
    if beta is None:
        beta = float(smoothstep(p.blend_s0, p.blend_s1, score_spread(corr.score)))
    g_global = global_coefficients(img, p)                       # (3,)
    gains = beta * corr.gains + (1.0 - beta) * g_global          # (rows, cols, 3)
    gamma = beta * corr.gamma + (1.0 - beta) * 1.0               # (rows, cols)
    return replace(corr, gains=gains.astype(np.float32), gamma=gamma.astype(np.float32)), beta
