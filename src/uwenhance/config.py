"""Tüm ayarlanabilir parametreler tek yerde."""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Params:
    # 1 Okuma ve küçültme
    max_side: int = 640

    # 2-3.Bölgelere ayırma ve analiz
    grid_rows: int = 8
    grid_cols: int = 8
    trim_percent: float = 1.0

    # 4. Düzeltme kuralı
    t0: float = 0.10
    t1: float = 0.50
    red_gain_range: tuple[float, float] = (1.0, 2.5)
    gb_gain_range: tuple[float, float] = (0.7, 1.2)
    target_luminance: float = 0.45
    gamma_range: tuple[float, float] = (0.6, 1.4)

    # 5.Yumuşatma
    smooth_kernel: int = 3

    #7.Destekleyici iyileştirme
    clahe_clip: float = 2.0
    clahe_tile: int = 8
    denoise: bool = False
    sharpen_amount: float = 0.5

    
    use_weight: bool = False
    use_smoothing: bool = True
    use_postprocess: bool = True

    def with_(self, **changes) -> "Params":
        #Bazı alanları değiştirilmiş yeni bir kopya döndürür.
        return replace(self, **changes)