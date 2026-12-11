"""4. adım: düzeltme kuralı — projenin özgün kısmı (kendi kodumuz, yalnızca NumPy).

Her bölge için:
  1. Bozulmayı ölç:
       d = max(0, 1 - R / ((G + B) / 2))      kırmızı eksikliği
       c = std(R, G, B) / ort(R, G, B)        genel renk kayması
       s = max(d, c)                          bozulma skoru
  2. Gereksiz işlem yapmama:
       w = smoothstep(t0, t1, s)              s < t0 → 0 (dokunma), s > t1 → 1 (tam düzelt)
  3. Kanal kazançları (gri dünya):
       k_c = M / c̄  (M = üç kanalın ortalaması), sınırlandırılır
       g_c = 1 + w (k_c - 1)
  4. Parlaklık (gamma):
       γ = log(hedef) / log(L')               L' = kazançlardan sonraki parlaklık
       γ sınırlandırılır ve |L' - hedef| ile ağırlıklandırılır.

Bütün işlemler vektörel; tek bölge için de (3,) dizisiyle çalışır.
"""
from dataclasses import dataclass

import numpy as np

from .config import Params
from .regions import LUMA

EPS = 1e-6


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    """edge0'ın altında 0, edge1'in üstünde 1, arada yumuşak (3t² - 2t³) geçiş."""
    t = np.clip((np.asarray(x, dtype=np.float32) - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def distortion_score(mean_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kırmızı eksikliği d, renk kayması c ve bozulma skoru s = max(d, c)."""
    r, g, b = mean_rgb[..., 0], mean_rgb[..., 1], mean_rgb[..., 2]
    d = np.maximum(0.0, 1.0 - r / ((g + b) / 2.0 + EPS))
    c = mean_rgb.std(axis=-1) / (mean_rgb.mean(axis=-1) + EPS)
    return d, c, np.maximum(d, c)


def channel_gains(mean_rgb: np.ndarray, w: np.ndarray, p: Params) -> np.ndarray:
    """Ağırlıklandırılmış, sınırlandırılmış gri dünya kazançları (..., 3)."""
    m = mean_rgb.mean(axis=-1, keepdims=True)
    k = m / (mean_rgb + EPS)
    lo = np.array([p.red_gain_range[0], p.gb_gain_range[0], p.gb_gain_range[0]], dtype=np.float32)
    hi = np.array([p.red_gain_range[1], p.gb_gain_range[1], p.gb_gain_range[1]], dtype=np.float32)
    k = np.clip(k, lo, hi)
    return 1.0 + w[..., None] * (k - 1.0)


def brightness_gamma(lum: np.ndarray, p: Params) -> tuple[np.ndarray, np.ndarray]:
    """Parlaklığı hedefe yaklaştıran gamma ve bunun ağırlığı.

    out = in ** γ olarak uygulanır; γ < 1 aydınlatır, γ > 1 karartır.
    """
    lum = np.clip(lum, 0.02, 0.98)
    gamma = np.log(p.target_luminance) / np.log(lum)
    gamma = np.clip(gamma, *p.gamma_range)
    w_lum = smoothstep(p.lum_t0, p.lum_t1, np.abs(lum - p.target_luminance))
    return 1.0 + w_lum * (gamma - 1.0), w_lum


@dataclass
class Correction:
    """Her bölge için hesaplanan düzeltme. Diziler (rows, cols[, 3]) boyutundadır."""
    score: np.ndarray       # s
    red_deficit: np.ndarray  # d
    color_cast: np.ndarray  # c
    weight: np.ndarray      # w
    gains: np.ndarray       # g_R, g_G, g_B
    gamma: np.ndarray       # uygulanacak gamma
    gamma_weight: np.ndarray


def compute_correction(mean_rgb: np.ndarray, p: Params) -> Correction:
    """Bölge ortalamalarından düzeltme katsayılarını hesaplar."""
    mean_rgb = np.asarray(mean_rgb, dtype=np.float32)
    d, c, s = distortion_score(mean_rgb)
    w = smoothstep(p.t0, p.t1, s) if p.use_weight else np.ones_like(s)
    gains = channel_gains(mean_rgb, w, p)

    # Gamma, renk düzeltmesinden SONRAKİ bölge parlaklığına göre belirlenir;
    # böylece kırmızıyı artırmanın getirdiği aydınlanma iki kez sayılmaz.
    lum_after = np.clip(mean_rgb * gains, 0.0, 1.0) @ LUMA
    gamma, w_lum = brightness_gamma(lum_after, p)

    return Correction(score=s, red_deficit=d, color_cast=c, weight=w,
                      gains=gains.astype(np.float32), gamma=gamma.astype(np.float32),
                      gamma_weight=w_lum)
