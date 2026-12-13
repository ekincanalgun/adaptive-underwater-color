"""Görsel mod adımları (web sitesi için; deneylerde kapalı). Kendi kodumuz, yalnızca NumPy.

6a. protect_highlights  : çok parlak yerlerde (köpük, gökyüzü, güneş) yeşil/maviyi AZALTMAYI kapatır.
6b. limit_red_overshoot : düzeltmenin eklediği kırmızının taşmasını (pembeleşme) frenler.
6c. remove_veil         : renksiz sis perdesini kaldırır, ama koyu yerlerde rengi patlatmaz.
    haze_strength       : sis gidermenin ŞİDDETİNİ fotoğrafın ne kadar puslu olduğuna göre seçer.
6d. lost_channel_share, mute_colors : yeşil/mavi kanalı neredeyse boş fotoğraflarda (göl, yosunlu
    yeşil su) uydurma renk yerine soluk, nötre yakın renk (her modda; UIEB'de tetiklenmez).

Neden ayrı adımlar? Bölge kuralı (4. adım) bir karedeki ORTALAMA renge bakar. Aynı karede
ortalamadan daha kırmızımsı pikseller de vardır (yüzeye yakın parlak su, gümüş balık).
Bölgenin kırmızı kazancı bu piksellere de uygulanınca kırmızı "taşar", pikseller pembeleşir.
"""
import cv2
import numpy as np

LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)
LOST_MEDIAN = 0.04   # kanalın ortancası bunun altındaysa pus ölçümünde "boş kanal" sayılır


def _smooth01(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """a'nın altında 0, b'nin üstünde 1, arada yumuşak geçiş (smoothstep)."""
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _sample(img: np.ndarray) -> np.ndarray:
    """Büyük fotoğrafta yüzdelikler seyrek bir örnekten hesaplanır (hız); 640 px'te tüm pikseller."""
    step = max(1, int(np.ceil(max(img.shape[:2]) / 640)))
    return img[::step, ::step]


def haze_strength(img: np.ndarray, s_min: float, s_max: float, h0: float, h1: float,
                  r0: float, r1: float, lo: float = 1.0, source: str = "gb",
                  contrast: float | None = None, c_lo: float = 0.06, c_hi: float = 0.12,
                  c_cut: float = 0.5) -> tuple[float, float, float]:
    """Uyarlanır sis giderme şiddeti. (şiddet, pus oranı h, parlaklık aralığı) döndürür.

    Benzetme: gözlüğü ne kadar sileceğimize, camın ne kadar buğulu olduğuna bakarak karar veririz.
    Üç bilgi birlikte kullanılır:
      1. Karanlık düzey (perde v): fotoğrafın en karanlık yerleri bile ne kadar açık?
           source = "gb"  : v = yeşil ve mavinin küçüğünün en karanlık %lo değeri
           source = "rgb" : v = üç kanalın en karanlık %lo değerlerinin en küçüğü (eski yol)
         Neden "gb"? Su altında kırmızı zaten neredeyse sıfırdır. Eski yolda puslu bir fotoğrafta bile
         v ≈ 0 çıkıyor, sis giderme hep en düşük şiddette kalıyordu (34 fotoğrafın 29'unda 0,10).
      2. Parlaklık aralığı p99 - p1: gerçek bir siyah-beyaz farkı var mı? (çok darsa dokunma)
      3. Yerel kontrast (bölgelerin parlaklık std'sinin ortancası): dokular zaten keskinse fotoğraf
         puslu değildir, sadece aydınlıktır. Kontrast c_lo'dan c_hi'ye çıktıkça pus tahmini c_cut
         oranında (varsayılan yarıya) indirilir.
        pus oranı h = v / p99(parlaklık) · [1 - c_cut · smoothstep(c_lo, c_hi, kontrast)]
        şiddet      = [s_min + (s_max - s_min) · smoothstep(h0, h1, h)] · smoothstep(r0, r1, aralık)
    Varsayılanlarla (s_min 0,10, s_max 0,80, h0 0,10, h1 0,50):
        net (h ≈ 0,05)          → 0,10        hafif puslu (h ≈ 0,25) → ≈ 0,32
        orta puslu (h ≈ 0,35)   → ≈ 0,58      yoğun puslu (h ≥ 0,50) → 0,80
        düz gri (aralık ≈ 0)    → 0 (dokunma)
    """
    sample = _sample(img)
    lum = sample @ LUMA
    p1, p99 = np.percentile(lum, [1, 99])
    if source == "gb":
        # Kanallardan biri neredeyse boşsa (ör. yeşil suda mavi ≈ 0) onu ölçüme katma; yoksa
        # "en karanlık değer" hep 0 çıkar ve en sisli fotoğraf bile puslu sayılmaz.
        g_med, b_med = np.median(sample[..., 1]), np.median(sample[..., 2])
        if b_med < LOST_MEDIAN <= g_med:
            dark = sample[..., 1]
        elif g_med < LOST_MEDIAN <= b_med:
            dark = sample[..., 2]
        else:
            dark = np.minimum(sample[..., 1], sample[..., 2])
        veil = float(np.percentile(dark, lo))
    elif source == "rgb":
        veil = float(np.percentile(sample.reshape(-1, 3), lo, axis=0).min())
    else:
        raise ValueError(f"Bilinmeyen pus kaynağı: {source} (gb ya da rgb olmalı)")
    h = veil / max(float(p99), 1e-3)
    if contrast is not None:
        h *= 1.0 - c_cut * float(_smooth01(np.float32(contrast), c_lo, c_hi))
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


def lost_channel_share(img: np.ndarray, c0: float = 0.02, c1: float = 0.06) -> float:
    """Yeşil ya da mavi kanal ne kadar "kaybolmuş"? 0 = hayır, 1 = tamamen.

    Okyanusta kaybolan renk kırmızıdır; yöntemimiz bunu kazançla geri getirir. Göl ya da yosunlu
    yeşil suda ise MAVİ kaybolur: piksellerin yarısından çoğunda mavi tam 0 olabilir. 0'ı hangi
    kazançla çarparsak çarpalım 0 kalır; kırmızı + yeşil kalır, o da sarı-zeytin demektir.
    Ölçü: kanalın ortancası (piksellerin yarısı bundan koyu). Ortanca c1'in üstündeyse 0,
    c0'ın altındaysa 1, arada yumuşak geçiş. Kırmızıya bakılmaz (onu kural zaten düzeltiyor).
    UIEB'deki 491 fotoğrafın en küçük mavi/yeşil ortancası ≈ 0,09; yani orada hep 0 çıkar.
    """
    sample = _sample(img)
    med = np.median(sample[..., 1:3].reshape(-1, 2), axis=0)
    return float((1.0 - _smooth01(np.float32(med.min()), c0, c1)))


def mute_colors(img: np.ndarray, keep: float) -> np.ndarray:
    """Renkleri parlaklığa doğru kısar: sonuç = L + keep · (renk - L).

    keep = 1 hiçbir şey yapmaz, keep = 0 siyah-beyaz yapar. Kanal kaybolmuşsa gerçek rengi
    bilemeyiz; uydurma (yanlış) bir renk yerine dürüst, soluk bir renk göstermek daha doğrudur.
    Benzetme: siyah-beyaz fotoğrafı rastgele boyamak yerine hafif renkli bırakmak.
    """
    lum = (img @ LUMA)[..., None]
    return np.clip(lum + keep * (img - lum), 0.0, 1.0).astype(np.float32)
