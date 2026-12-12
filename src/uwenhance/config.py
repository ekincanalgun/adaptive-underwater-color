"""Tüm ayarlanabilir parametreler tek yerde."""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Params:
    # 1. Okuma ve küçültme
    max_side: int = 640

    # 2-3. Bölgelere ayırma ve analiz
    grid_rows: int = 8
    grid_cols: int = 8
    trim_percent: float = 1.0          # en parlak ve en karanlık %1 piksel ortalamaya katılmaz

    # 4. Düzeltme kuralı
    t0: float = 0.10                   # bu skorun altında bölgeye dokunulmaz (w = 0)
    t1: float = 0.50                   # bu skorun üstünde tam düzeltme (w = 1)
    red_gain_range: tuple[float, float] = (1.0, 1.8)
    gb_gain_range: tuple[float, float] = (0.7, 1.2)
    target_luminance: float = 0.45
    gamma_range: tuple[float, float] = (0.6, 1.4)
    lum_t0: float = 0.05               # |L - hedef| bunun altındaysa gamma uygulanmaz
    lum_t1: float = 0.25               # |L - hedef| bunun üstündeyse tam gamma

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

    @classmethod
    def visual(cls) -> "Params":
        """Web sitesi için 'göze hoş gelen' ayarlar: kırmızı freni + su haritası, sis giderme, hafif kontrast."""
        return cls(use_dehaze=True, use_red_guard=True, dehaze_strength=0.8, dehaze_hi=99.8,
                   clahe_clip=1.5, sharpen_amount=0.25)

    def with_(self, **changes) -> "Params":
        """Bazı alanları değiştirilmiş yeni bir kopya döndürür."""
        return replace(self, **changes)