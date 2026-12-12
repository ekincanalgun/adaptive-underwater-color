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
    red_gain_range: tuple[float, float] = (1.0, 1.8)   # DEĞİŞTİ (eski: 1.0, 2.5)
    gb_gain_range: tuple[float, float] = (0.7, 1.2)
    target_luminance: float = 0.45
    gamma_range: tuple[float, float] = (0.6, 1.4)
    lum_t0: float = 0.05               # |L - hedef| bunun altındaysa gamma uygulanmaz
    lum_t1: float = 0.25               # |L - hedef| bunun üstündeyse tam gamma

    # 5. Yumuşatma
    smooth_kernel: int = 3             # komşu ortalaması penceresi (bölge cinsinden, tek sayı)

    # 7. Destekleyici iyileştirme
    clahe_clip: float = 1.0            # DEĞİŞTİ (eski: 2.0)
    clahe_tile: int = 8
    denoise: bool = False
    sharpen_amount: float = 0.2        # DEĞİŞTİ (eski: 0.5)
    sharpen_sigma: float = 1.0

    # Ablasyon anahtarları (deneylerde kapatılıp açılır)
    use_weight: bool = True            # False → her bölgede w = 1 ("gereksiz işlem yapmama" kapalı)
    use_smoothing: bool = True
    use_postprocess: bool = True

    def with_(self, **changes) -> "Params":
        """Bazı alanları değiştirilmiş yeni bir kopya döndürür."""
        return replace(self, **changes)