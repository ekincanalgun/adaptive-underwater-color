"""7a. adım: adaptif CLAHE miktarı (kendi kodumuz, yalnızca NumPy).

CLAHE yerel kontrastı artıran hazır bir OpenCV aracıdır. Hazır aracı her yere aynı
şiddette uygulamak yerine, NEREDE ve NE KADAR uygulanacağına bizim kuralımız karar verir.
Bunu bir fotoğrafçının fırçasına benzetebiliriz: CLAHE fırçadır, a ise her bölgede
fırçaya ne kadar bastırıldığıdır.

Her bölge için (renk düzeltmesinden sonraki görüntüde):
    kontrast = parlaklığın standart sapması                     (bölge ne kadar "canlı/net"?)
    parlaklık = parlaklığın ortalaması
    gürültü  = 1,4826 · medyan(|L - 3x3 ortalama(L)|)          (piksel piksel titreşim)

    ihtiyaç        = 1 - smoothstep(contrast_lo, contrast_hi, kontrast)   soluk → 1, net → 0
    karanlık_freni = smoothstep(dark_lo, dark_hi, parlaklık)              çok karanlık → 0
    gürültü_freni  = 1 - 0,7 · smoothstep(noise_lo, noise_hi, gürültü / kontrast)
    a              = clahe_amount_max · ihtiyaç · karanlık_freni · gürültü_freni

Örnekler (varsayılanlarla, a_max = 0,8):
    zaten net ve kontrastlı (std 0,15)          → a ≈ 0
    hafif soluk (std 0,10)                       → a ≈ 0,28
    düşük kontrastlı (std 0,07)                  → a ≈ 0,63
    çok soluk ve aydınlık (std 0,03, L 0,6)      → a ≈ 0,80
    çok karanlık ve gürültülü (L 0,05)           → a ≈ 0 (sınırlı)

Son birleştirme (postprocess.py): CLAHE'li görüntü önce renkli uzaya çevrilir, sonra
    son = (1 - a) · orijinal + a · CLAHE'li     (renk kırpılmasın diye renkli uzayda karıştırılır)

Aynı ölçümler iki iş daha görür:
    gürültü payı n = smoothstep(noise_lo, noise_hi, gürültü / kontrast)   (0 = temiz, 1 = gürültülü)
        → uyarlanır keskinleştirme: k = sharpen_amount · (1 - su) · (1 - n)
    kontrast ihtiyacı (yukarıdaki "ihtiyaç") → iyi bölge koruma maskesi (pipeline.py)
"""
import numpy as np

from .config import Params
from .regions import LUMA, split_regions
from .rule import smoothstep


def box3(x: np.ndarray) -> np.ndarray:
    """3x3 kutu ortalaması (kenar tekrarı). Kendi kodumuz."""
    padded = np.pad(x, 1, mode="edge")
    h, w = x.shape
    out = np.zeros_like(x, dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            out += padded[dy:dy + h, dx:dx + w]
    return out / 9.0


def region_contrast_stats(img: np.ndarray, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Her bölge için (kontrast, parlaklık, gürültü) ızgaraları, her biri (rows, cols)."""
    lum = (img @ LUMA).astype(np.float32)
    residual = np.abs(lum - box3(lum))
    slices = split_regions(img.shape, rows, cols)
    contrast = np.zeros((rows, cols), dtype=np.float32)
    bright = np.zeros((rows, cols), dtype=np.float32)
    noise = np.zeros((rows, cols), dtype=np.float32)
    for i in range(rows):
        for j in range(cols):
            ys, xs = slices[i][j]
            block = lum[ys, xs]
            contrast[i, j] = block.std()
            bright[i, j] = block.mean()
            noise[i, j] = 1.4826 * np.median(residual[ys, xs])
    return contrast, bright, noise


def noise_share(contrast: np.ndarray, noise: np.ndarray, p: Params) -> np.ndarray:
    """Gürültü payı n (0-1): bölgedeki titreşimin, gerçek kontrasta oranı ne kadar büyük?"""
    return smoothstep(p.noise_lo, p.noise_hi, noise / np.maximum(contrast, 1e-4)).astype(np.float32)


def contrast_need(contrast: np.ndarray, p: Params) -> np.ndarray:
    """Kontrast ihtiyacı (0-1): soluk bölge → 1, zaten net bölge → 0."""
    return (1.0 - smoothstep(p.contrast_lo, p.contrast_hi, contrast)).astype(np.float32)


def clahe_amount(contrast: np.ndarray, bright: np.ndarray, noise: np.ndarray, p: Params) -> np.ndarray:
    """Bölge başına CLAHE miktarı a (0 - clahe_amount_max)."""
    need = contrast_need(contrast, p)
    dark_brake = smoothstep(p.dark_lo, p.dark_hi, bright)
    noise_brake = 1.0 - 0.7 * noise_share(contrast, noise, p)
    return (p.clahe_amount_max * need * dark_brake * noise_brake).astype(np.float32)


def clahe_amount_grid(img: np.ndarray, p: Params) -> np.ndarray:
    """Görüntüden doğrudan bölge başına a ızgarası (rows, cols)."""
    contrast, bright, noise = region_contrast_stats(img, p.grid_rows, p.grid_cols)
    return clahe_amount(contrast, bright, noise, p)
