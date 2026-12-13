"""Görsel mod adımları (web sitesi için; deneylerde kapalı). Kendi kodumuz, yalnızca NumPy.

6a. protect_highlights  : çok parlak yerlerde (köpük, gökyüzü, güneş) yeşil/maviyi AZALTMAYI kapatır.
6b. limit_red_overshoot : düzeltmenin eklediği kırmızının taşmasını (pembeleşme) frenler.
6c. remove_veil         : renksiz sis perdesini kaldırır, ama koyu yerlerde rengi patlatmaz.
    haze_strength       : sis gidermenin ŞİDDETİNİ fotoğrafın ne kadar puslu olduğuna göre seçer.

Neden ayrı adımlar? Bölge kuralı (4. adım) bir karedeki ORTALAMA renge bakar. Aynı karede
ortalamadan daha kırmızımsı pikseller de vardır (yüzeye yakın parlak su, gümüş balık).
Bölgenin kırmızı kazancı bu piksellere de uygulanınca kırmızı "taşar", pikseller pembeleşir.
"""
import cv2
import numpy as np

LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _smooth01(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """a'nın altında 0, b'nin üstünde 1, arada yumuşak geçiş (smoothstep)."""
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _sample(img: np.ndarray) -> np.ndarray:
    """Büyük fotoğrafta yüzdelikler seyrek bir örnekten hesaplanır (hız); 640 px'te tüm pikseller."""
    step = max(1, int(np.ceil(max(img.shape[:2]) / 640)))
    return img[::step, ::step]


def haze_strength(img: np.ndarray, s_min: float, s_max: float, h0: float, h1: float,
                  r0: float, r1: float, lo: float = 1.0) -> tuple[float, float, float]:
    """Uyarlanır sis giderme şiddeti. (şiddet, pus oranı h, parlaklık aralığı) döndürür.

    Benzetme: gözlüğü ne kadar sileceğimize, camın ne kadar buğulu olduğuna bakarak karar veririz.
        perde v   = kanalların en karanlık %lo değerlerinin en küçüğü (remove_veil ile aynı)
        pus oranı = v / p99(parlaklık)     → en parlak yerin ne kadarı "perde"?
        aralık    = p99 - p1               → fotoğrafta gerçek bir siyah-beyaz farkı var mı?
        şiddet    = [s_min + (s_max - s_min) · smoothstep(h0, h1, h)] · smoothstep(r0, r1, aralık)
    Varsayılanlarla (s_min 0,10, s_max 0,80, h0 0,10, h1 0,50):
        net (h ≈ 0,05)          → 0,10        hafif puslu (h ≈ 0,25) → ≈ 0,33
        orta puslu (h ≈ 0,35)   → ≈ 0,58      yoğun puslu (h ≥ 0,50) → 0,80
        düz gri (aralık ≈ 0)    → 0 (dokunma)
    """
    sample = _sample(img)
    lum = sample @ LUMA
    p1, p99 = np.percentile(lum, [1, 99])
    veil = float(np.percentile(sample.reshape(-1, 3), lo, axis=0).min())
    h = veil / max(float(p99), 1e-3)
    dyn = float(p99 - p1)
    s = (s_min + (s_max - s_min) * float(_smooth01(np.float32(h), h0, h1))) * float(_smooth01(np.float32(dyn), r0, r1))
    return s, h, dyn


def remove_veil(img: np.ndarray, lo: float = 1.0, hi: float = 99.5, strength: float = 1.0,
                max_color_boost: float = 1.3) -> np.ndarray:
    """RGB 0-1 görüntüden renksiz sis perdesini kaldırır.

    Su altında ışık parçacıklara çarpıp saçılır, fotoğrafın üstüne puslu, gri bir perde ekler.
      1. Her kanalın en karanlık %lo değerini bul; üçünün en küçüğü = renksiz perde (v).
      2. Parlaklığı (L) perdeden arındır ve yay:  L' = (L - v) / beyaz
      3. Pikselin rengini (L'den farkını) aynı oranda büyüt; ama renk canlılığı en fazla
         max_color_boost kat artsın. Perdeyi düz çıkarmak koyu yerlerde rengi 3-4 kat
         patlatıyordu (koyu mor dip, kırmızı lekeler); bu sınır onu önler.
      4. Sonucu orijinalle 'strength' oranında karıştır (1 = tam etki).
    Gri bir piksel gri kalır: perde üç kanalda eşit olduğu için renk dengesi değişmez.

    Güvenlik: parlaklık aralığı (p99 - p1) 0,05'ten darsa (düz gri duvar, tek renk) güvenilir bir
    siyah/beyaz noktası yoktur; "perde" diye fotoğrafın kendisi çıkarılır ve her şey kararır
    (0,45 gri → 0,09). Bu durumda görüntüye dokunulmaz.
    """
    sample = _sample(img)
    lum_s = sample @ LUMA
    p1, p99 = np.percentile(lum_s, [1, 99])
    if strength <= 0 or p99 - p1 < 0.05:
        return img.astype(np.float32, copy=True)
    black = np.percentile(sample.reshape(-1, 3), lo, axis=0)
    veil = float(black.min())
    white = float(np.percentile((sample - veil).max(axis=-1), hi))
    white = max(white, 1e-3)

    lum = (img @ LUMA)[..., None]
    lum_new = np.clip((lum - veil) / white, 0.0, 1.0)
    scale = lum_new / np.maximum(lum, 1e-4)                     # parlaklık kaç katına çıktı
    boost = np.clip(lum / np.maximum(lum - veil, 1e-4), 1.0, max_color_boost)
    out = np.clip(lum_new + boost * scale * (img - lum), 0.0, 1.0)
    return (strength * out + (1.0 - strength) * img).astype(np.float32)


def protect_highlights(img: np.ndarray, gain_map: np.ndarray, l0: float = 0.6, l1: float = 0.9) -> np.ndarray:
    """6a: çok parlak piksellerde 1'den küçük kazançları 1'e doğru çeker.

    Gri dünya düzeltmesi yeşil/maviyi 0,7'ye kadar azaltabilir. Beyaza yakın bir
    pikselde bu, beyazı pembeye çevirir. Parlaklık l0'ın altında: kazançlar aynen;
    l1'in üstünde: 1'den küçük kazançlar 1 olur.
    """
    s = _smooth01(img @ LUMA, l0, l1)[..., None]           # 0 → koruma yok, 1 → tam koruma
    lowered = gain_map < 1.0
    return np.where(lowered, gain_map + (1.0 - gain_map) * s, gain_map).astype(np.float32)


def water_map(img: np.ndarray, d0: float = 0.008, d1: float = 0.02, win: int = 15) -> np.ndarray:
    """"Burası açık su mu?" haritası (H, W), 0-1. Kendi kuralımız; cv2 yalnızca kutu ortalaması için.

    Açık su pürüzsüzdür: komşu pikseller hemen hemen aynı parlaklıktadır. Mercan, balık, kaya,
    insan ise dokuludur (kenarlar, desenler). Her pikselin çevresindeki win x win pencerede
    parlaklığın standart sapmasını (yerel doku) ölçeriz:
        doku < d0  → su (1),   doku > d1 → nesne (0),   arada yumuşak geçiş.
    Harita sonra biraz bulanıklaştırılır; böylece suyun içindeki tek tük balıklar delik açmaz.
    """
    lum = (img @ LUMA).astype(np.float32)
    mean = cv2.blur(lum, (win, win))
    mean_sq = cv2.blur(lum * lum, (win, win))
    detail = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
    water = 1.0 - _smooth01(detail, d0, d1)
    return cv2.blur(water, (2 * win + 1, 2 * win + 1))


def limit_red_overshoot(img: np.ndarray, original: np.ndarray, water: np.ndarray | None = None,
                        q_dark: float = 1.4, q_bright: float = 0.85,
                        l0: float = 0.45, l1: float = 0.8) -> np.ndarray:
    """6b: düzeltilmiş görüntüde (img) kırmızının taşmasını (pembeleşmeyi) frenler.

    Ölçü:  q = R / referans
        koyu/orta, dokulu yerlerde referans = (G + B) / 2,  izin q_dark (1,4): gerçek kırmızı
            nesneler (mercan, balık) burada olabilir, kızarmalarına izin var.
        parlak yerlerde ve açık suda referans = min(G, B), izin q_bright (0,85): kırmızı,
            yeşil ve mavinin küçüğünü geçemez, su mavimsi kalır, beyazlar pembeleşmez.
        Arası yumuşak geçiş: t = max(parlaklık payı, su payı).
    Fren yumuşaktır (keskin kesme değil): diz noktası a = 0,85 · izin. q, a'yı geçince yavaşlar,
    sınıra (a / 0,85) yaklaşır ama asla geçmez:
        q' = a + m · fazla / (m + fazla),   fazla = q - a,   m = sınır - a
    Orijinalinde zaten kırmızı olan bir şey (turuncu halat) frenlenmez: a, orijinal fotoğraftaki
    q'dan küçük olamaz. Biz yalnızca KENDİ eklediğimiz fazlalığı keseriz.
    Sarı/kahverengi nesneler (orijinalde B, G'den çok küçük: mercan, bronz heykel) de frenlenmez;
    onlarda kırmızının artması pembe değil turuncu/altın rengi demektir, istenen budur.
    """
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    t = _smooth01(img @ LUMA, l0, l1)                       # 0 = koyu/orta, 1 = parlak
    if water is not None:
        t = np.maximum(t, water)
    ref = (1.0 - t) * (g + b) / 2.0 + t * np.minimum(g, b)
    ref = np.maximum(ref, 1e-4)
    q = r / ref
    ref_orig = (1.0 - t) * (original[..., 1] + original[..., 2]) / 2.0 \
        + t * np.minimum(original[..., 1], original[..., 2])
    q_orig = original[..., 0] / np.maximum(ref_orig, 1e-4)  # orijinal fotoğraftaki aynı ölçü
    a = np.maximum(0.85 * (q_dark + (q_bright - q_dark) * t), q_orig)   # diz noktası
    qmax = a / 0.85                                                       # sınır
    m = qmax - a
    extra = np.maximum(q - a, 0.0)
    r_new = np.where(q > a, ref * (a + m * extra / (m + extra + 1e-6)), r)
    # Pembeleşme riski yalnızca mavimsi/camgöbeği piksellerde var (orijinalde B, G'ye yakın).
    # Sarı/kahverengi nesnelerde (mercan, heykel: B, G'den çok küçük) R > G turuncu demektir,
    # doğaldır; onlarda fren kapalı.
    bluish = _smooth01(original[..., 2] / np.maximum(original[..., 1], 1e-4), 0.55, 0.85)
    r_new = bluish * r_new + (1.0 - bluish) * r
    out = img.copy()
    out[..., 0] = np.clip(r_new, 0.0, 1.0)
    return out.astype(np.float32)
