"""2-3. adımlar: bölgelere ayırma ve bölgesel analiz (kendi kodumuz, yalnızca NumPy)."""
from dataclasses import dataclass

import numpy as np

# ITU-R BT.601 parlaklık katsayıları
LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def luminance(img: np.ndarray) -> np.ndarray:
    """RGB görüntünün (veya ... x 3 dizinin) parlaklığını hesaplar."""
    return img @ LUMA


def grid_edges(length: int, parts: int) -> np.ndarray:
    """0..length aralığını parts eşit parçaya bölen sınırlar.

    Boyut bölünemiyorsa parçalar en fazla 1 piksel farklı olur
    (ör. 480 / 7 → 68 ve 69 piksellik parçalar).
    """
    if parts < 1 or parts > length:
        raise ValueError(f"{length} piksel {parts} parçaya bölünemez.")
    return np.round(np.linspace(0, length, parts + 1)).astype(int)


def split_regions(shape: tuple[int, int], rows: int, cols: int) -> list[list[tuple[slice, slice]]]:
    """Görüntüyü rows x cols ızgaraya böler, her bölge için (satır, sütun) dilimlerini döndürür."""
    h, w = shape[:2]
    ys, xs = grid_edges(h, rows), grid_edges(w, cols)
    return [[(slice(ys[i], ys[i + 1]), slice(xs[j], xs[j + 1])) for j in range(cols)]
            for i in range(rows)]


def trimmed_stats(pixels: np.ndarray, trim_percent: float) -> np.ndarray:
    """Bir bölgenin piksellerinden (N x 3) ortalama R, G, B ve parlaklığı hesaplar.

    En karanlık ve en parlak trim_percent yüzdelik piksel (parlaklığa göre)
    ortalamaya katılmaz; böylece tek bir parlak yansıma ya da kara gölge
    bölgenin ortalamasını bozmaz.
    """
    lum = luminance(pixels)
    if trim_percent > 0 and len(lum) >= 20:
        lo, hi = np.percentile(lum, [trim_percent, 100 - trim_percent])
        keep = (lum >= lo) & (lum <= hi)
        if keep.any():
            pixels, lum = pixels[keep], lum[keep]
    rgb = pixels.mean(axis=0)
    return np.array([rgb[0], rgb[1], rgb[2], lum.mean()], dtype=np.float32)


@dataclass
class RegionStats:
    """Izgaradaki her bölgenin ortalamaları. Diziler (rows, cols) boyutundadır."""
    mean_rgb: np.ndarray       # (rows, cols, 3)
    mean_lum: np.ndarray       # (rows, cols)
    slices: list               # split_regions çıktısı, görselleştirme için


def analyze_regions(img: np.ndarray, rows: int, cols: int, trim_percent: float = 1.0) -> RegionStats:
    """Her bölge için kırpılmış ortalama R, G, B ve parlaklığı hesaplar."""
    slices = split_regions(img.shape, rows, cols)
    stats = np.zeros((rows, cols, 4), dtype=np.float32)
    for i in range(rows):
        for j in range(cols):
            ys, xs = slices[i][j]
            stats[i, j] = trimmed_stats(img[ys, xs].reshape(-1, 3), trim_percent)
    return RegionStats(mean_rgb=stats[..., :3], mean_lum=stats[..., 3], slices=slices)
