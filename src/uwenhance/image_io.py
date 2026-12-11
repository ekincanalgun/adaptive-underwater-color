"""1. adım: okuma, küçültme ve kaydetme (OpenCV).

İçeride görüntüler her zaman RGB sırasında, float32 ve 0-1 aralığındadır.
Windows'ta Türkçe karakterli yollarda (ör. "Masaüstü") cv2.imread çalışmadığı için
dosyalar np.fromfile + cv2.imdecode ile okunur, cv2.imencode + tofile ile yazılır.
"""
from pathlib import Path

import cv2
import numpy as np

# Kayıpsız TIFF için LZW sıkıştırması (libtiff kodu 5)
_TIFF_LZW = 5

FORMATS = {
    "jpeg": ".jpg",
    "png": ".png",
    "tiff": ".tiff",
}


def to_float(img_bgr_u8: np.ndarray) -> np.ndarray:
    """OpenCV'nin BGR uint8 görüntüsünü RGB float32 0-1 aralığına çevirir."""
    rgb = cv2.cvtColor(img_bgr_u8, cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32) / 255.0


def to_uint8_bgr(img_rgb: np.ndarray) -> np.ndarray:
    """RGB float 0-1 görüntüyü OpenCV'nin beklediği BGR uint8 biçimine çevirir."""
    u8 = np.clip(img_rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return cv2.cvtColor(u8, cv2.COLOR_RGB2BGR)


def resize_max_side(img: np.ndarray, max_side: int) -> np.ndarray:
    """Uzun kenarı max_side olacak şekilde küçültür; zaten küçükse dokunmaz."""
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1.0:
        return img
    new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)


def decode_image(data: bytes, max_side: int | None = None) -> np.ndarray:
    """Bayt dizisinden (ör. Streamlit yüklemesi) görüntü okur."""
    buf = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Görüntü okunamadı (desteklenmeyen ya da bozuk dosya).")
    if max_side:
        bgr = resize_max_side(bgr, max_side)
    return to_float(bgr)


def read_image(path: str | Path, max_side: int | None = None) -> np.ndarray:
    """Dosyadan görüntü okur, isteğe bağlı küçültür, RGB float 0-1 döndürür."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    return decode_image(np.fromfile(str(path), dtype=np.uint8).tobytes(), max_side)


def encode_image(img_rgb: np.ndarray, fmt: str = "png", jpeg_quality: int = 95) -> bytes:
    """Görüntüyü seçilen biçimde bayt dizisine çevirir (indirme butonu için).

    jpeg: kayıplı, küçük dosya. png: kayıpsız. tiff: LZW ile kayıpsız.
    """
    fmt = fmt.lower()
    if fmt not in FORMATS:
        raise ValueError(f"Bilinmeyen biçim: {fmt}. Seçenekler: {list(FORMATS)}")
    bgr = to_uint8_bgr(img_rgb)
    if fmt == "jpeg":
        flags = [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)]
    elif fmt == "tiff":
        flags = [cv2.IMWRITE_TIFF_COMPRESSION, _TIFF_LZW]
    else:
        flags = []
    ok, buf = cv2.imencode(FORMATS[fmt], bgr, flags)
    if not ok:
        raise RuntimeError(f"{fmt} kodlanamadı.")
    return buf.tobytes()


def save_image(img_rgb: np.ndarray, path: str | Path, jpeg_quality: int = 95) -> Path:
    """Uzantıya göre biçimi seçip kaydeder (.jpg/.jpeg, .png, .tif/.tiff)."""
    path = Path(path)
    ext = path.suffix.lower()
    fmt = {".jpg": "jpeg", ".jpeg": "jpeg", ".png": "png", ".tif": "tiff", ".tiff": "tiff"}.get(ext)
    if fmt is None:
        raise ValueError(f"Desteklenmeyen uzantı: {ext}")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.frombuffer(encode_image(img_rgb, fmt, jpeg_quality), dtype=np.uint8).tofile(str(path))
    return path
