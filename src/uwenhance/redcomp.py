"""Kırmızı kanal telafisi (yalnızca görsel mod): çok yeşil / turkuaz fotoğraflar için.

Sorun: Kırmızısı neredeyse hiç kaydedilmemiş fotoğraflarda (ör. R ortalaması 11, G 177) kırmızıyı
kazançla çarpmak işe yaramaz: 0'ın 2,5 katı yine 0'dır. Sınırı kaldırıp 15 katına çıkarsak gürültü
ve pembe lekeler çıkar. Sonuç turkuaz kalır.

Fikir (Ancuti ve ark., "Color Balance and Fusion for Underwater Image Enhancement", IEEE TIP 2018):
Yeşil kanal sudan az etkilenir ve fotoğrafın bütün ayrıntısını taşır. Kırmızının eksik kısmı
yeşile bakılarak tamamlanır (renk değerleri 0-1):

    R' = R + α · (Ḡ - R̄) · (1 - R) · G

    (Ḡ - R̄) : fotoğrafın genelinde kırmızı yeşilden ne kadar eksik
    (1 - R)  : zaten kırmızısı olan piksele az eklenir (taşma olmaz)
    G        : yeşilin parlak olduğu yerde (ayrıntının olduğu yerde) daha çok eklenir

Bizim eklediğimiz kurallar:
  1. Bölge bölge karar (projenin ana fikri): fotoğraf 8 × 8 bölgeye ayrılır. Her bölgenin kendi
     R̄ / Ḡ oranı ve kendi eksiği (Ḡ - R̄) hesaplanır. Oran red_comp_r1'in üstünde → o bölgeye hiç
     dokunma, red_comp_r0'ın altında → tam telafi, arası yumuşak geçiş (t, 0-1). Böylece aynı
     fotoğrafta turkuaz su telafi alır, kırmızımsı mercan ya da balık almaz. Bölge değerleri
     komşularla yumuşatılıp piksellere büyütülür (ana yöntemdeki gibi), ek yeri görünmez.
     Fotoğrafın hiçbir bölgesinde oran düşük değilse adım tamamen atlanır (UIEB'de yaklaşık
     her 5 fotoğraftan 4'ü). Tek bir oranı her fotoğrafa uygulamak 60 fotoğrafın 37'sinde
     devreye girip renk canlılığını düşürüyordu.
  2. Sonuç hafif su rengini korusun: telafili sonuç, telafisiz sonuçla (1 - red_comp_tint) oranında
     karıştırılır. Tamamen gri bir deniz dibi doğal ama donuk görünüyordu.
  3. Telafi sonrası fotoğraf koyulaşıyordu: renk canlılığı red_comp_sat kat artırılır, ortalama
     parlaklık orijinalin red_comp_bright katına gamma ile çekilir (beyazlar patlamaz).
"""
import numpy as np

from .smoothing import neighbor_average, upsample

LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _smoothstep_down(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """x ≤ lo → 1, x ≥ hi → 0, arası yumuşak geçiş."""
    z = np.clip((hi - x) / max(hi - lo, 1e-6), 0.0, 1.0)
    return z * z * (3.0 - 2.0 * z)


def region_means(img: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """(rows, cols, 3) bölge renk ortalamaları (kendi yazdığımız basit bölme)."""
    h, w = img.shape[:2]
    ys = np.linspace(0, h, rows + 1).astype(int)
    xs = np.linspace(0, w, cols + 1).astype(int)
    out = np.zeros((rows, cols, 3), np.float32)
    for i in range(rows):
        for j in range(cols):
            out[i, j] = img[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].reshape(-1, 3).mean(axis=0)
    return out


def red_comp_grids(small: np.ndarray, rows: int, cols: int, r0: float, r1: float,
                   kernel: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Bölge başına telafi payı t ve kırmızı eksiği (Ḡ - R̄), komşularla yumuşatılmış.

    small: analiz kopyası (en fazla 640 px). Dönüş: (t ızgarası, eksik ızgarası), ikisi de (rows, cols).
    """
    means = region_means(small, rows, cols)
    r, g = means[..., 0], means[..., 1]
    ratio = r / np.maximum(g, 1e-3)
    t = np.where(g > 0.02, _smoothstep_down(ratio, r0, r1), 0.0).astype(np.float32)
    deficit = np.maximum(g - r, 0.0).astype(np.float32)
    return neighbor_average(t, kernel), neighbor_average(deficit, kernel)


def compensate_red(img: np.ndarray, t_map: np.ndarray, deficit_map: np.ndarray) -> np.ndarray:
    """Ancuti 2018 formülü, bölgesel: R' = R + t · (Ḡ - R̄)_bölge · (1 - R) · G.

    t_map, deficit_map: (H, W) piksel haritaları (bölge değerlerinden büyütülmüş).
    """
    out = img.astype(np.float32, copy=True)
    r, g = out[..., 0], out[..., 1]
    out[..., 0] = np.clip(r + t_map * deficit_map * (1.0 - r) * g, 0.0, 1.0)
    return out


def finish(original: np.ndarray, with_comp: np.ndarray, without_comp: np.ndarray, t_map: np.ndarray,
           tint: float, sat: float, bright: float) -> np.ndarray:
    """Telafili sonucu biraz su rengiyle karıştırır, canlılığı ve parlaklığı düzeltir.

    Son olarak her piksel kendi t değeri oranında uygulanır: telafi almayan bölgeler telafisiz
    sonuçla birebir aynı kalır. Parlaklık hedefi de yalnızca telafi alan bölgelerden ölçülür.
    """
    t = t_map[..., None]
    x = (1.0 - tint) * with_comp + tint * without_comp
    lum = (x @ LUMA)[..., None]
    x = np.clip(lum + (x - lum) * sat, 1e-4, 1.0)
    wsum = float(t_map.sum())
    if wsum > 1e-3:
        target = min(float(((original @ LUMA) * t_map).sum() / wsum) * bright, 0.95)
        current = float(((x @ LUMA) * t_map).sum() / wsum)
        if 1e-3 < current < 1.0 and 1e-3 < target:
            x = x ** (np.log(target) / np.log(current))
    return np.clip(t * x + (1.0 - t) * without_comp, 0.0, 1.0).astype(np.float32)
