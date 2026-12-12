"""6. adım: düzeltmeyi uygulama (kendi kodumuz, yalnızca NumPy)."""
import numpy as np


def apply_correction(img: np.ndarray, gain_map: np.ndarray, gamma_map: np.ndarray) -> np.ndarray:
    """Her pikseli kendi kanal kazancıyla çarpar, gamma uygular, 0-1 aralığına kırpar.

    img:       (H, W, 3) RGB, 0-1
    gain_map:  (H, W, 3) piksel başına kanal kazançları
    gamma_map: (H, W)    piksel başına gamma (out = in ** γ)
    """
    out = np.clip(img * gain_map, 0.0, 1.0)
    out = np.power(out, gamma_map[..., None])
    return np.clip(out, 0.0, 1.0).astype(np.float32)
