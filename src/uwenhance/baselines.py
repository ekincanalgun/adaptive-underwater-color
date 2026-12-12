"""Karşılaştırma yöntemi: tüm görüntüye tek ayar (gri dünya + CLAHE).

Bizim yöntemimizin bölgesel olmayan karşılığı. Aynı kazanç sınırları ve aynı
son işlem kullanılır; tek fark, düzeltmenin tüm fotoğraf için bir kez hesaplanması.
"""
import numpy as np

from .config import Params
from .postprocess import postprocess
from .regions import trimmed_stats
from .rule import channel_gains


def global_gray_world(img: np.ndarray, p: Params = Params(), with_clahe: bool = True) -> np.ndarray:
    mean_rgb = trimmed_stats(img.reshape(-1, 3), p.trim_percent)[:3]
    gains = channel_gains(mean_rgb, np.float32(1.0), p)
    out = np.clip(img * gains, 0.0, 1.0).astype(np.float32)
    return postprocess(out, p) if with_clahe else out
