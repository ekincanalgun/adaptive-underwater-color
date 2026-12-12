"""5. adım: katsayıları yumuşatma.

Komşu ortalaması kendi kodumuz (NumPy); ızgaradan piksel çözünürlüğüne
bilineer büyütme cv2.resize ile yapılır.
"""
import cv2
import numpy as np


def neighbor_average(grid: np.ndarray, kernel: int = 3) -> np.ndarray:
    """(rows, cols[, C]) ızgarada her hücreyi kernel x kernel komşularının ortalamasıyla değiştirir.

    Kenarlarda ızgara dışına taşan komşular yerine en yakın kenar hücresi kullanılır
    (kenar tekrarı), böylece kenar bölgeler ortaya doğru çekilmez.
    """
    if kernel <= 1:
        return grid.copy()
    if kernel % 2 == 0:
        raise ValueError("kernel tek sayı olmalı.")
    r = kernel // 2
    pad = [(r, r), (r, r)] + [(0, 0)] * (grid.ndim - 2)
    padded = np.pad(grid, pad, mode="edge")
    rows, cols = grid.shape[:2]
    out = np.zeros_like(grid, dtype=np.float32)
    for dy in range(kernel):
        for dx in range(kernel):
            out += padded[dy:dy + rows, dx:dx + cols]
    return out / (kernel * kernel)


def upsample(grid: np.ndarray, height: int, width: int) -> np.ndarray:
    """Izgarayı bilineer olarak görüntü boyutuna büyütür.

    cv2.resize hücre merkezlerini hizalar: her bölgenin merkezindeki piksel
    tam o bölgenin katsayısını alır, aradaki pikseller doğrusal geçiş yapar.
    """
    return cv2.resize(grid.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)


def blocky(grid: np.ndarray, height: int, width: int) -> np.ndarray:
    """Yumuşatmasız sürüm (ablasyon): her piksel kendi bölgesinin katsayısını aynen alır."""
    return cv2.resize(grid.astype(np.float32), (width, height), interpolation=cv2.INTER_NEAREST)


def coefficient_maps(gains: np.ndarray, gamma: np.ndarray, height: int, width: int,
                     kernel: int = 3, smooth: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Bölge katsayılarından piksel başına kazanç (H, W, 3) ve gamma (H, W) haritaları."""
    if smooth:
        g = upsample(neighbor_average(gains, kernel), height, width)
        gm = upsample(neighbor_average(gamma, kernel), height, width)
    else:
        g = blocky(gains, height, width)
        gm = blocky(gamma, height, width)
    return g, gm
