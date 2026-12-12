"""4. adım: düzeltme kuralı — projenin özgün kısmı (kendi kodumuz, yalnızca NumPy).

Her bölge için:
  0. Doğal renk koruma (ızgara üzerinde):
       Her bölgenin renk tonunu çevresindeki 5x5 bölgenin ORTANCA (median) tonuyla karşılaştırırız.
       Bölge çevresinden çok farklıysa (kırmızı mercan, sarı balık) bu fark büyük ihtimalle
       suyun değil NESNENİN rengidir. O bölgenin "suyun rengi" tahmini, kendi ortalaması
       yerine çevresinin tonuna kaydırılır. Fark, "çevrenin tonu → gri" çizgisine uzaklıkla
       ölçülür; çünkü bu çizgi üzerindeki bölge yalnızca suyun daha az etkilediği bir yerdir
       (yüzeye yakın, parlak), nesne değildir:
         ton_c = c / (R + G + B)
         δ = Σ_c |ton_c(bölge) - çizgideki en yakın nokta_c|
         ρ = smoothstep(protect_d0, protect_d1, δ)    (renk koruma katsayısı, 0-1)
         tahmin = (1 - ρ) · bölge + ρ · çevre (bölgenin parlaklığına ölçeklenmiş)
       Sonraki bütün adımlar (skor, ağırlık, kazanç) bu tahminle yapılır.
  1. Bozulmayı ölç (0. adımdaki tahminle):
       d = max(0, 1 - R / ((G + B) / 2))      kırmızı eksikliği
       c = std(R, G, B) / ort(R, G, B)        genel renk kayması
       s = max(d, c)                          bozulma skoru
  2. Gereksiz işlem yapmama:
       w = smoothstep(t0, t1, s)              s < t0 → 0 (dokunma), s > t1 → 1 (tam düzelt)
  3. Kanal kazançları (gri dünya):
       k_c = M / c̄  (M = üç kanalın ortalaması), sınırlandırılır
       g_c = 1 + w (k_c - 1)
     Kırmızının üst sınırı bölgenin parlaklığına bağlıdır (dinamik sınır):
       sınır_R = red_cap_dark + (red_cap_bright - red_cap_dark) · smoothstep(l0, l1, L)
     Karanlık bölgede kırmızı kanal neredeyse yalnızca gürültüdür; onu çok büyütmek
     gürültüyü de büyütür. Bu yüzden karanlıkta sınır düşük, aydınlıkta yüksek.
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


def red_gain_cap(lum: np.ndarray, p: Params) -> np.ndarray:
    """Bölge parlaklığına bağlı kırmızı kazanç üst sınırı (dinamik sınır).

    Örnek (varsayılanlarla): L = 0,10 → 1,4   L = 0,30 → 1,64   L = 0,55 → 2,0
    """
    t = smoothstep(p.red_cap_l0, p.red_cap_l1, lum)
    return p.red_cap_dark + (p.red_cap_bright - p.red_cap_dark) * t


def channel_gains(mean_rgb: np.ndarray, w: np.ndarray, p: Params,
                  red_cap: np.ndarray | None = None) -> np.ndarray:
    """Ağırlıklandırılmış, sınırlandırılmış gri dünya kazançları (..., 3).

    red_cap verilmezse kırmızı için sabit üst sınır red_gain_range[1] kullanılır
    (global karşılaştırma yöntemi hep böyle çalışır, böylece o değişmez).
    """
    m = mean_rgb.mean(axis=-1, keepdims=True)
    k = m / (mean_rgb + EPS)
    lo = np.array([p.red_gain_range[0], p.gb_gain_range[0], p.gb_gain_range[0]], dtype=np.float32)
    hi = np.array([p.red_gain_range[1], p.gb_gain_range[1], p.gb_gain_range[1]], dtype=np.float32)
    hi = np.broadcast_to(hi, k.shape).copy()
    if red_cap is not None:
        hi[..., 0] = np.maximum(red_cap, p.red_gain_range[0])
    k = np.clip(k, lo, hi)
    return 1.0 + w[..., None] * (k - 1.0)


def _neighborhood_median(grid: np.ndarray, size: int) -> np.ndarray:
    """(rows, cols, C) ızgarada her hücrenin size x size komşuluğunun ORTANCASI (kenar tekrarı).

    Ortalama yerine ortanca: komşuluk iki farklı bölge içeriyorsa (ör. üstte kara, altta su)
    ortanca çoğunluğun rengini verir, ikisinin karışımı olan yapay bir renk vermez.
    Tek bir mercan bölgesi de ortancayı değiştiremez; ortanca "suyun rengi" kalır.
    """
    r = size // 2
    padded = np.pad(grid, [(r, r), (r, r), (0, 0)], mode="edge")
    rows, cols = grid.shape[:2]
    stack = [padded[dy:dy + rows, dx:dx + cols] for dy in range(size) for dx in range(size)]
    return np.median(np.stack(stack), axis=0).astype(np.float32)


def protect_natural_colors(mean_rgb: np.ndarray, p: Params) -> tuple[np.ndarray, np.ndarray]:
    """Doğal renk koruma: (suyun rengi tahmini, ρ) döndürür. Yalnızca ızgarada (rows, cols, 3) çalışır."""
    if mean_rgb.ndim < 3:
        return mean_rgb, np.zeros(mean_rgb.shape[:-1], dtype=np.float32)
    tone = mean_rgb / (mean_rgb.sum(axis=-1, keepdims=True) + EPS)
    tone_around = _neighborhood_median(tone, p.protect_size)
    tone_around = tone_around / (tone_around.sum(axis=-1, keepdims=True) + EPS)
    # Suyun tonundan griye giden çizgi: bu çizgi üzerindeki bir bölge "aynı suyun daha az
    # etkilediği" bir yerdir (yüzeye yakın, parlak): kendi ortalaması güvenilirdir, koruma gerekmez.
    # Çizgiden uzaktaki (başka renk tonu) ya da griyi geçen (çevresinden kırmızı) bölge nesnedir.
    seg = (1.0 / 3.0) - tone_around
    t = np.clip(((tone - tone_around) * seg).sum(axis=-1, keepdims=True)
                / ((seg * seg).sum(axis=-1, keepdims=True) + EPS), 0.0, 1.0)
    delta = np.abs(tone - (tone_around + t * seg)).sum(axis=-1)
    rho = smoothstep(p.protect_d0, p.protect_d1, delta)
    # Çevrenin rengi, bölgenin kendi parlaklığına ölçeklenir (yalnızca TON çevreden alınır).
    around_scaled = tone_around * mean_rgb.sum(axis=-1, keepdims=True)
    estimate = (1.0 - rho[..., None]) * mean_rgb + rho[..., None] * around_scaled
    return estimate.astype(np.float32), rho.astype(np.float32)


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
    protect: np.ndarray | None = None   # ρ: doğal renk koruma katsayısı (0 = yok)
    red_cap: np.ndarray | None = None   # bölgenin kırmızı kazanç üst sınırı


def compute_correction(mean_rgb: np.ndarray, p: Params) -> Correction:
    """Bölge ortalamalarından düzeltme katsayılarını hesaplar."""
    mean_rgb = np.asarray(mean_rgb, dtype=np.float32)
    if p.use_color_protect:                                                  # 0. doğal renk koruma
        cast, rho = protect_natural_colors(mean_rgb, p)
    else:
        cast, rho = mean_rgb, np.zeros(mean_rgb.shape[:-1], dtype=np.float32)
    d, c, s = distortion_score(cast)                                         # 1. bozulma
    w = smoothstep(p.t0, p.t1, s) if p.use_weight else np.ones_like(s)       # 2. ağırlık
    red_cap = red_gain_cap(mean_rgb @ LUMA, p) if p.use_dynamic_red else None
    gains = channel_gains(cast, w, p, red_cap)                               # 3. kazanç

    # Gamma, renk düzeltmesinden SONRAKİ bölge parlaklığına göre belirlenir;
    # böylece kırmızıyı artırmanın getirdiği aydınlanma iki kez sayılmaz.
    lum_after = np.clip(mean_rgb * gains, 0.0, 1.0) @ LUMA                   # 4. gamma
    gamma, w_lum = brightness_gamma(lum_after, p)

    return Correction(score=s, red_deficit=d, color_cast=c, weight=w,
                      gains=gains.astype(np.float32), gamma=gamma.astype(np.float32),
                      gamma_weight=w_lum, protect=rho,
                      red_cap=None if red_cap is None else np.asarray(red_cap, dtype=np.float32))
