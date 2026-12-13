"""7. adım: destekleyici iyileştirme (OpenCV + kendi harmanlama kurallarımız).

CLAHE (yerel kontrast):
    Lab uzayında yalnızca L kanalına CLAHE uygulanır, sonuç ÖNCE renkli (BGR) görüntüye çevrilir,
    SONRA orijinal görüntüyle a haritası oranında karıştırılır:
        son = (1 - a) · orijinal + a · CLAHE'li_görüntü
    Neden bu sıra? Eski yolda L karıştırılıp a, b aynen bırakılıyordu. Mavi su gibi doygun
    renklerde L azalınca aynı a, b ile renk "gösterilebilir renkler" dışına düşer; dönüşte
    OpenCV kırmızıyı 0'a kırpar. Ölçümde bazı fotoğrafların üçte birinde kırmızı sıfırlanıyordu.
    Karıştırma renkli uzayda yapılınca sonuç iki geçerli rengin arasında kalır, kırpılma azalır.
    a verilmezse her yere tam CLAHE (global yöntem böyle çalışır).
İsteğe bağlı gürültü giderme (fastNlMeansDenoisingColored).
Keskinleştirme (unsharp mask):
        son = görüntü + k · (görüntü - bulanık)
    k tek bir sayı olabilir ya da piksel başına bir harita (uyarlanır keskinleştirme, pipeline.py).
"""
import cv2
import numpy as np

from .config import Params
from .image_io import to_float, to_uint8_bgr


def clahe_l_channel(bgr: np.ndarray, clip: float, tile: int, amount: np.ndarray | None = None) -> np.ndarray:
    """L kanalına CLAHE; amount (H, W) verilirse sonuç renkli uzayda orijinalle karıştırılır."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
    enhanced = cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)
    if amount is None:
        return enhanced
    alpha = np.asarray(amount, dtype=np.float32)[..., None]     # bizim kural: her piksel kendi a oranında
    mixed = (1.0 - alpha) * bgr.astype(np.float32) + alpha * enhanced.astype(np.float32)
    return np.clip(mixed + 0.5, 0, 255).astype(np.uint8)


def unsharp(bgr: np.ndarray, amount, sigma: float) -> np.ndarray:
    """Keskinleştirme. amount: tek sayı ya da (H, W) harita."""
    amount_arr = np.asarray(amount, dtype=np.float32)
    if amount_arr.ndim == 0 and float(amount_arr) <= 0:
        return bgr
    src = bgr.astype(np.float32)
    blurred = cv2.GaussianBlur(src, (0, 0), sigma)
    k = amount_arr[..., None] if amount_arr.ndim == 2 else amount_arr
    return np.clip(src + k * (src - blurred) + 0.5, 0, 255).astype(np.uint8)


def postprocess(img: np.ndarray, p: Params, amount: np.ndarray | None = None,
                scale: float = 1.0, sharpen_map: np.ndarray | None = None) -> np.ndarray:
    """RGB float 0-1 görüntüye CLAHE, isteğe bağlı gürültü giderme ve keskinleştirme uygular.

    amount     : (H, W) piksel başına CLAHE miktarı; None → her yere tam CLAHE.
    scale      : görüntü analiz boyutundan kaç kat büyük (tam çözünürlükte keskinleştirme
                 yarıçapı da aynı oranda büyür; böylece 640 px'teki görünüm korunur).
    sharpen_map: (H, W) piksel başına keskinleştirme; None → her yere p.sharpen_amount.
    """
    bgr = to_uint8_bgr(img)
    if p.use_clahe:
        bgr = clahe_l_channel(bgr, p.clahe_clip, p.clahe_tile, amount)
    if p.denoise:
        bgr = cv2.fastNlMeansDenoisingColored(bgr, None, 5, 5, 7, 21)
    k = p.sharpen_amount if sharpen_map is None else sharpen_map
    bgr = unsharp(bgr, k, p.sharpen_sigma * scale)
    return to_float(bgr)
