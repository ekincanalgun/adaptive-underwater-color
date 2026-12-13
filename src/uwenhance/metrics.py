"""Kalite ölçümleri: PSNR, SSIM ve UCIQE (kendi kodumuz, yalnızca NumPy).

Tüm fonksiyonlar RGB, float, 0-1 aralığındaki görüntülerle çalışır
(projenin geri kalanıyla aynı biçim).

- PSNR  (referanslı):  sonuç, referansa piksel piksel ne kadar yakın? Birim dB, büyük = iyi.
- SSIM  (referanslı):  parlaklık, kontrast ve doku yapısı ne kadar benzer? 0-1, 1 = aynı.
- UCIQE (referanssız): renk çeşitliliği + parlaklık kontrastı + doygunluk. Büyük = canlı.

Gereksinim analizindeki ek ölçütler (referanssız):
- Bölgesel renk tutarlılığı: 64 bölgenin renk kayması (c) ne kadar farklı? std(c), küçük = tutarlı.
- Kırpılma oranı: en az bir kanalı tam 0 ya da tam 1 olan piksellerin yüzdesi.
- Yeni kırpılma oranı: orijinalde kırpılmamışken sonuçta kırpılan piksellerin yüzdesi
  (fotoğrafta zaten var olan siyah/beyaz yerler yöntemin hatası sayılmaz).
- İyi bölge değişimi, iki tanımla (0-255, ortalama mutlak piksel değişimi):
    renk_iyi_mae : orijinalde rengi iyi (bozulma skoru s < 0,10) bölgeler
    tam_iyi_mae  : rengi iyi VE parlaklığı makul (|L - 0,45| < 0,15) VE düz olmayan (std L > 0,05) bölgeler
  "İyi yerlere dokunmuyoruz" iddiasının doğrudan ölçüsü. İkinci tanım, algoritmanın koruma maskesinin
  baktığı üç ölçüye (renk, parlaklık, kontrast) karşılık gelir; ama eşikleri algoritmadan bağımsız ve
  sabittir (ölçüt, ayarlanan yönteme göre değişmesin diye). Bazı fotoğraflarda hiç iyi bölge yoktur;
  o zaman değer NaN olur ve özet tablosunda kaç fotoğraftan hesaplandığı ayrıca yazılır.
"""
import numpy as np

from .regions import analyze_regions, split_regions
from .rule import distortion_score

EPS = 1e-12


# ----------------------------------------------------------------------------- PSNR
def mse(a: np.ndarray, b: np.ndarray) -> float:
    """Ortalama kare hata: her pikselde farkın karesi, sonra hepsinin ortalaması."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Boyutlar farklı: {a.shape} ve {b.shape}")
    return float(np.mean((a - b) ** 2))


def psnr(output: np.ndarray, reference: np.ndarray, data_range: float = 1.0) -> float:
    """PSNR = 10 · log10(MAX² / MSE).  Görüntüler aynıysa sonsuz döner."""
    m = mse(output, reference)
    if m == 0:
        return float("inf")
    return float(10.0 * np.log10(data_range ** 2 / m))


# ----------------------------------------------------------------------------- SSIM
def gaussian_kernel_1d(size: int = 11, sigma: float = 1.5) -> np.ndarray:
    """Toplamı 1 olan, ortası ağır, kenarları hafif 1 boyutlu Gauss penceresi."""
    x = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    k = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    return k / k.sum()


def _filter_1d(img: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    """Tek eksende kayan ağırlıklı ortalama ('valid': kenara taşan pencereler atılır)."""
    k = len(kernel)
    n = img.shape[axis] - k + 1
    out = np.zeros_like(np.take(img, range(n), axis=axis))
    for i, wgt in enumerate(kernel):
        out += wgt * np.take(img, range(i, i + n), axis=axis)
    return out


def gaussian_filter(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """2 boyutlu Gauss ortalaması = önce satırlar, sonra sütunlar boyunca 1 boyutlu ortalama."""
    return _filter_1d(_filter_1d(img, kernel, axis=0), kernel, axis=1)


def ssim_channel(x: np.ndarray, y: np.ndarray, data_range: float = 1.0,
                 size: int = 11, sigma: float = 1.5) -> float:
    """Tek kanal (H, W) için SSIM (Wang ve ark., 2004).

    Her küçük pencerede:
        SSIM = ((2 μx μy + C1)(2 σxy + C2)) / ((μx² + μy² + C1)(σx² + σy² + C2))
    Sonuç, bütün pencerelerin ortalamasıdır.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if min(x.shape) < size:
        raise ValueError(f"Görüntü {size}x{size} pencereden küçük: {x.shape}")
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    k = gaussian_kernel_1d(size, sigma)

    mu_x, mu_y = gaussian_filter(x, k), gaussian_filter(y, k)
    var_x = gaussian_filter(x * x, k) - mu_x ** 2
    var_y = gaussian_filter(y * y, k) - mu_y ** 2
    cov_xy = gaussian_filter(x * y, k) - mu_x * mu_y

    num = (2 * mu_x * mu_y + c1) * (2 * cov_xy + c2)
    den = (mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2)
    return float(np.mean(num / den))


def ssim(output: np.ndarray, reference: np.ndarray, data_range: float = 1.0) -> float:
    """Renkli görüntüde SSIM: R, G, B için ayrı ayrı hesaplanıp ortalaması alınır."""
    if output.shape != reference.shape:
        raise ValueError(f"Boyutlar farklı: {output.shape} ve {reference.shape}")
    if output.ndim == 2:
        return ssim_channel(output, reference, data_range)
    return float(np.mean([ssim_channel(output[..., c], reference[..., c], data_range)
                          for c in range(output.shape[-1])]))


# ----------------------------------------------------------------------------- UCIQE
# D65 beyaz noktası ve sRGB → XYZ dönüşüm matrisi (IEC 61966-2-1 standardı)
_RGB2XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                     [0.2126729, 0.7151522, 0.0721750],
                     [0.0193339, 0.1191920, 0.9503041]])
_WHITE_D65 = np.array([0.95047, 1.0, 1.08883])


def rgb_to_lab(img: np.ndarray) -> np.ndarray:
    """sRGB (0-1) → CIELab.  L: 0-100 (parlaklık), a: yeşil(-)/kırmızı(+), b: mavi(-)/sarı(+).

    1. Ekran gamasını geri al (doğrusal ışık miktarına dön).
    2. Doğrusal RGB → XYZ (insan gözünün renk tepkisine dayalı uzay).
    3. XYZ → Lab (göze 'eşit adımlı' gelen uzay).
    """
    rgb = np.clip(np.asarray(img, dtype=np.float64), 0.0, 1.0)
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = (lin @ _RGB2XYZ.T) / _WHITE_D65

    delta = 6.0 / 29.0
    f = np.where(xyz > delta ** 3, np.cbrt(xyz), xyz / (3 * delta ** 2) + 4.0 / 29.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


# Yang ve Sowmya (2015) makalesindeki katsayılar
UCIQE_WEIGHTS = (0.4680, 0.2745, 0.2576)


def uciqe_parts(img: np.ndarray) -> dict[str, float]:
    """UCIQE'nin üç parçası (raporda ayrı ayrı göstermek için).

    sigma_c : renk yoğunluğunun (chroma) standart sapması → renk çeşitliliği
    con_l   : en parlak %1 ile en karanlık %1 pikselin L farkı → parlaklık kontrastı
    mu_s    : ortalama doygunluk → renkler ne kadar 'dolu'

    Ölçek: L, a, b 100'e bölünür (L 0-1 olur). Doygunluk S = C / sqrt(C² + L²)
    alınır; bu 0-1 arasında kalır ve çok karanlık piksellerde patlamaz.
    Hangi yöntem ölçülürse ölçülsün aynı ölçek kullanıldığı için karşılaştırma adildir.
    """
    lab = rgb_to_lab(img).reshape(-1, 3) / 100.0
    L, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
    chroma = np.sqrt(a ** 2 + b ** 2)

    sigma_c = float(np.std(chroma))

    n = max(1, int(round(0.01 * L.size)))
    L_sorted = np.sort(L)
    con_l = float(L_sorted[-n:].mean() - L_sorted[:n].mean())

    sat = chroma / (np.sqrt(chroma ** 2 + L ** 2) + EPS)
    mu_s = float(np.mean(sat))
    return {"sigma_c": sigma_c, "con_l": con_l, "mu_s": mu_s}


def uciqe(img: np.ndarray) -> float:
    """UCIQE = 0.4680 · σc + 0.2745 · con_l + 0.2576 · μs  (referans gerekmez)."""
    p = uciqe_parts(img)
    c1, c2, c3 = UCIQE_WEIGHTS
    return float(c1 * p["sigma_c"] + c2 * p["con_l"] + c3 * p["mu_s"])


# ----------------------------------------------------------------------------- ek ölçütler
CLIP_TOL = 0.5 / 255.0   # 8 bitlik bir görüntüde 0 ya da 255 olan değerler


def regional_consistency(img: np.ndarray, rows: int = 8, cols: int = 8) -> float:
    """Bölgeler arası renk kayması farkı: std(c) (c = std(R,G,B) / ort(R,G,B), her bölge için).

    Küçük = bölgeler birbirine benzer biçimde dengelenmiş. Dikkat: fotoğrafta doğal olarak farklı
    renkli nesneler (kırmızı mercan, sarı balık) de bu sayıyı büyütür; tek başına başarı ölçütü değildir.
    """
    stats = analyze_regions(img, rows, cols, trim_percent=1.0)
    _, color_cast, _ = distortion_score(stats.mean_rgb)
    return float(np.std(color_cast))


def clipped_mask(img: np.ndarray) -> np.ndarray:
    """En az bir kanalı tam siyah (0) ya da tam beyaz (1) olan pikseller (H, W)."""
    return np.any((img <= CLIP_TOL) | (img >= 1.0 - CLIP_TOL), axis=-1)


def clipping_ratio(img: np.ndarray) -> float:
    """Kırpılmış piksellerin yüzdesi (0-100)."""
    return float(np.mean(clipped_mask(img)) * 100.0)


def new_clipping_ratio(original: np.ndarray, output: np.ndarray) -> float:
    """Orijinalde kırpılmamışken sonuçta kırpılan piksellerin yüzdesi (0-100)."""
    return float(np.mean(clipped_mask(output) & ~clipped_mask(original)) * 100.0)


GOOD_SCORE = 0.10        # renk: bozulma skoru bunun altında
GOOD_LUM_DIFF = 0.15     # parlaklık: |L - 0,45| bunun altında
GOOD_MIN_STD = 0.05      # kontrast: bölge parlaklık std'si bunun üstünde (düz/soluk değil)


def good_region_mask(original: np.ndarray, rows: int = 8, cols: int = 8, t0: float = GOOD_SCORE,
                     full: bool = False) -> np.ndarray:
    """Orijinalde "iyi" bölgelerin pikselleri (H, W), True = iyi bölge.

    full=False: yalnızca renk (s < t0).  full=True: renk + parlaklık + kontrast.
    Her yöntem için AYNI orijinalden belirlenir; böylece yöntemler aynı pikseller üzerinde karşılaştırılır.
    """
    stats = analyze_regions(original, rows, cols, trim_percent=1.0)
    _, _, score = distortion_score(stats.mean_rgb)
    good = score < t0
    slices = split_regions(original.shape, rows, cols)
    if full:
        lum_img = original @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        lum = stats.mean_rgb @ np.array([0.299, 0.587, 0.114])
        std = np.array([[lum_img[ys, xs].std() for ys, xs in row] for row in slices])
        good &= (np.abs(lum - 0.45) < GOOD_LUM_DIFF) & (std > GOOD_MIN_STD)
    mask = np.zeros(original.shape[:2], dtype=bool)
    for i, row in enumerate(slices):
        for j, (ys, xs) in enumerate(row):
            mask[ys, xs] = good[i, j]
    return mask


def good_region_mae(original: np.ndarray, output: np.ndarray, mask: np.ndarray | None = None) -> float:
    """İyi bölgelerde ortalama mutlak değişim (0-255). İyi bölge yoksa NaN."""
    mask = good_region_mask(original) if mask is None else mask
    if not mask.any():
        return float("nan")
    return float(np.abs(output - original)[mask].mean() * 255.0)


# ----------------------------------------------------------------------------- hepsi bir arada
def evaluate(output: np.ndarray, reference: np.ndarray | None = None,
             original: np.ndarray | None = None) -> dict[str, float]:
    """Bir sonuç görüntüsü için bütün puanlar.

    Her zaman UCIQE; referans varsa PSNR ve SSIM; orijinal (ham fotoğraf) verilirse
    bölgesel tutarlılık, kırpılma, yeni kırpılma ve iyi bölge değişimi de hesaplanır.
    """
    scores = {"uciqe": uciqe(output)}
    if reference is not None:
        scores["psnr"] = psnr(output, reference)
        scores["ssim"] = ssim(output, reference)
    if original is not None:
        scores["tutarlilik"] = regional_consistency(output)
        scores["kirpilma"] = clipping_ratio(output)
        scores["yeni_kirpilma"] = new_clipping_ratio(original, output)
        scores["renk_iyi_mae"] = good_region_mae(original, output, good_region_mask(original))
        scores["tam_iyi_mae"] = good_region_mae(original, output, good_region_mask(original, full=True))
    return scores
