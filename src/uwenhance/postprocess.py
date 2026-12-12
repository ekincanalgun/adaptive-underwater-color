"""7. adım: destekleyici iyileştirme (OpenCV + kendi harmanlama kuralımız).

- Lab uzayında yalnızca L kanalına CLAHE (renkleri bozmadan yerel kontrast).
  amount (a) haritası verilirse CLAHE her yere aynı uygulanmaz:
      L_son = (1 - a) · L + a · L_CLAHE          (a: contrast.py'deki kuralımızdan)
  amount verilmezse eski davranış: her yere tam CLAHE (global yöntem böyle çalışır).
- İsteğe bağlı gürültü giderme (fastNlMeansDenoisingColored)
- Unsharp mask ile keskinleştirme (GaussianBlur + addWeighted)
"""
import cv2
import numpy as np

from .config import Params
from .image_io import to_float, to_uint8_bgr


def clahe_l_channel(bgr: np.ndarray, clip: float, tile: int, amount: np.ndarray | None = None) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
    l_clahe = clahe.apply(l)
    if amount is not None:  # bizim kuralımız: her piksel kendi a oranında karışır
        mixed = (1.0 - amount) * l.astype(np.float32) + amount * l_clahe.astype(np.float32)
        l_clahe = np.clip(mixed + 0.5, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge((l_clahe, a, b)), cv2.COLOR_LAB2BGR)


def unsharp(bgr: np.ndarray, amount: float, sigma: float) -> np.ndarray:
    if amount <= 0:
        return bgr
    blurred = cv2.GaussianBlur(bgr, (0, 0), sigma)
    return cv2.addWeighted(bgr, 1.0 + amount, blurred, -amount, 0)


def postprocess(img: np.ndarray, p: Params, amount: np.ndarray | None = None,
                scale: float = 1.0) -> np.ndarray:
    """RGB float 0-1 görüntüye CLAHE, isteğe bağlı gürültü giderme ve keskinleştirme uygular.

    amount: (H, W) piksel başına CLAHE miktarı; None → her yere tam CLAHE.
    scale : görüntü analiz boyutundan kaç kat büyük (tam çözünürlükte keskinleştirme
            yarıçapı da aynı oranda büyür; böylece 640 px'teki görünüm korunur).
    """
    bgr = to_uint8_bgr(img)
    bgr = clahe_l_channel(bgr, p.clahe_clip, p.clahe_tile, amount)
    if p.denoise:
        bgr = cv2.fastNlMeansDenoisingColored(bgr, None, 5, 5, 7, 21)
    bgr = unsharp(bgr, p.sharpen_amount, p.sharpen_sigma * scale)
    return to_float(bgr)
