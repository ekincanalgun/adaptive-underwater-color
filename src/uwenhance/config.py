"""Tüm ayarlanabilir parametreler tek yerde."""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Params:
    # 1. Okuma ve küçültme
    max_side: int = 640                # ANALİZ bu boyutta yapılır (deneyler de bu boyutta ölçülür)
    output_max_side: int = 3000        # web sitesi/tek fotoğraf: düzeltme en fazla bu boyutta uygulanır

    # 2-3. Bölgelere ayırma ve analiz
    grid_rows: int = 8
    grid_cols: int = 8
    trim_percent: float = 1.0          # en parlak ve en karanlık %1 piksel ortalamaya katılmaz

    # 4. Düzeltme kuralı
    t0: float = 0.10                   # bu skorun altında bölgeye dokunulmaz (w = 0)
    t1: float = 0.50                   # bu skorun üstünde tam düzeltme (w = 1)
    red_gain_range: tuple[float, float] = (1.0, 1.8)   # sabit sınır (global yöntem ve "sabit_kirmizi")
    gb_gain_range: tuple[float, float] = (0.7, 1.2)
    target_luminance: float = 0.45
    gamma_range: tuple[float, float] = (0.6, 1.4)
    lum_t0: float = 0.05               # |L - hedef| bunun altındaysa gamma uygulanmaz
    lum_t1: float = 0.25               # |L - hedef| bunun üstündeyse tam gamma

    # 4. Dinamik kırmızı sınırı: karanlık bölgede düşük (gürültü büyümesin), aydınlıkta yüksek
    red_cap_dark: float = 1.4          # bölge parlaklığı red_cap_l0'ın altındaysa
    red_cap_bright: float = 2.0        # bölge parlaklığı red_cap_l1'in üstündeyse
    red_cap_l0: float = 0.15
    red_cap_l1: float = 0.50

    # 4. Doğal renk koruma: çevresinden çok farklı renkteki bölge (mercan, balık) nesne sayılır
    protect_size: int = 5              # "çevre" = 5x5 bölge
    protect_d0: float = 0.06           # ton farkı bunun altında: koruma yok (ρ = 0)
    protect_d1: float = 0.18           # ton farkı bunun üstünde: tam koruma (ρ = 1)

    # 5. Yumuşatma
    smooth_kernel: int = 3             # komşu ortalaması penceresi (bölge cinsinden, tek sayı)

    # 6b. Kırmızı taşmasını önleme (web sitesi için; deneylerde kapalı)
    red_q_dark: float = 1.4            # koyu/orta, dokulu yerlerde R, (G+B)/2'yi en fazla 1,4 kat geçebilir
    red_q_bright: float = 0.85         # parlak yerlerde ve açık suda R, min(G,B)'nin 0,85'ini geçemez

    # 6c. Sis perdesini kaldırma (web sitesi için; deneylerde varsayılan kapalı)
    dehaze_lo: float = 1.0             # her kanalın en karanlık %1'i "perde" sayılır
    dehaze_hi: float = 99.5            # en parlak %0,5 beyaza yayılır
    dehaze_strength: float = 1.0       # 1 = tam etki, 0 = hiç
    dehaze_color_boost: float = 1.3    # sis giderme rengi en fazla 1,3 kat canlandırır

    # 7. Destekleyici iyileştirme
    clahe_clip: float = 1.0
    clahe_tile: int = 8

    # 7. Adaptif CLAHE: her bölge için "ne kadar CLAHE" kararını bizim kural verir
    #   L_son = (1 - a) · L + a · L_CLAHE,   a = a_max · ihtiyaç · karanlık_freni · gürültü_freni
    clahe_amount_max: float = 0.8      # a'nın en büyük değeri (çok soluk ve aydınlık bölge)
    contrast_lo: float = 0.04          # bölge kontrastı (parlaklık std) bunun altında: tam ihtiyaç
    contrast_hi: float = 0.14          # bunun üstünde: ihtiyaç yok (zaten net)
    dark_lo: float = 0.06              # bölge bundan karanlıksa CLAHE çok kısılır
    dark_hi: float = 0.25              # bundan aydınlıksa karanlık freni yok
    noise_lo: float = 0.35             # gürültü / kontrast oranı bunun üstündeyse fren başlar
    noise_hi: float = 0.80             # bunun üstünde en güçlü fren
    denoise: bool = False
    sharpen_amount: float = 0.2
    sharpen_sigma: float = 1.0

    # 4b. Global harmanlama (2. ayar turu)
    # Bozulma skoru s kareler arasında az değişiyorsa (her yer aynı bozuk ya da her yer iyi)
    # bölgesel katsayılar tüm-fotoğraf (global) katsayılarına doğru çekilir.
    #   yayılım = std(s)  →  β = smoothstep(blend_s0, blend_s1, yayılım)
    #   β = 0: tamamen global,  β = 1: tamamen bölgesel
    blend_s0: float = 0.15
    blend_s1: float = 0.30

    # Ablasyon anahtarları (deneylerde kapatılıp açılır)
    use_weight: bool = True            # False → her bölgede w = 1 ("gereksiz işlem yapmama" kapalı)
    use_smoothing: bool = True
    use_postprocess: bool = True
    use_global_blend: bool = True      # False → harmanlama yok (1. turdaki sürüm)
    use_dehaze: bool = False           # True → 6a ve 6c açık (web sitesindeki "görsel mod")
    use_red_guard: bool = False        # True → 6b açık
    use_dynamic_red: bool = True       # False → kırmızıya sabit sınır (ablasyon: "sabit_kirmizi")
    use_color_protect: bool = True     # False → doğal renk koruma yok (ablasyon: "korumasiz")
    use_adaptive_clahe: bool = True    # False → her yere aynı CLAHE (ablasyon: "sabit_clahe")

    @classmethod
    def visual(cls) -> "Params":
        """Web sitesi için 'göze hoş gelen' ayarlar: kırmızı freni + su haritası, sis giderme, hafif kontrast."""
        return cls(use_dehaze=True, use_red_guard=True, dehaze_strength=0.8, dehaze_hi=99.8,
                   clahe_clip=1.5, sharpen_amount=0.25)

    def with_(self, **changes) -> "Params":
        """Bazı alanları değiştirilmiş yeni bir kopya döndürür."""
        return replace(self, **changes)
