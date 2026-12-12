"""7. adım: destekleyici iyileştirme (OpenCV).

- Lab uzayında yalnızca L kanalına CLAHE (renkleri bozmadan yerel kontrast)
- İsteğe bağlı gürültü giderme (fastNlMeansDenoisingColored)
- Unsharp mask ile keskinleştirme (GaussianBlur + addWeighted)
"""
import cv2
import numpy as np

from .config import Params
from .image_io import to_float, to_uint8_bgr


def clahe_l_channel(bgr: np.ndarray, clip: float, tile: int) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
    return cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)


def unsharp(bgr: np.ndarray, amount: float, sigma: float) -> np.ndarray:
    if amount <= 0:
        return bgr
    blurred = cv2.GaussianBlur(bgr, (0, 0), sigma)
    return cv2.addWeighted(bgr, 1.0 + amount, blurred, -amount, 0)


def postprocess(img: np.ndarray, p: Params) -> np.ndarray:
    """RGB float 0-1 görüntüye CLAHE, isteğe bağlı gürültü giderme ve keskinleştirme uygular."""
    bgr = to_uint8_bgr(img)
    bgr = clahe_l_channel(bgr, p.clahe_clip, p.clahe_tile)
    if p.denoise:
        bgr = cv2.fastNlMeansDenoisingColored(bgr, None, 5, 5, 7, 21)
    bgr = unsharp(bgr, p.sharpen_amount, p.sharpen_sigma)
    return to_float(bgr)
