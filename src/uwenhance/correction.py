"""6. adım: düzeltmeyi uygulama (kendi kodumuz, yalnızca NumPy).

İki gamma yolu var (config.py → gamma_mode):

"kanal" (eski yol): γ her kanala ayrı uygulanır:  R' = R^γ, G' = G^γ, B' = B^γ
    Sorun: γ < 1 (aydınlatma) küçük değerleri büyüklerden daha çok büyütür. Örnek, γ = 0,7:
        R 0,10 → 0,20 (2 kat)   G 0,40 → 0,53 (1,3 kat)   B 0,60 → 0,70 (1,2 kat)
    Kanalların birbirine oranı değişir, renk solar (doygunluk düşer), ton kayar.

"parlaklik" (yeni yol): γ yalnızca parlaklığa (L) uygulanır, üç kanal AYNI oranla çarpılır:
        L' = L^γ,   oran = L' / L,   R' = oran · R,  G' = oran · G,  B' = oran · B
    Aynı örnekte (L ≈ 0,33 → 0,46, oran 1,39): R 0,14, G 0,56, B 0,83; oranlar aynen korunur.
    Kırpılma olmasın diye oran, en büyük kanalı 1'in üstüne taşıyamaz:
        oran ≤ 1 / max(R, G, B)
    Bu yüzden çok parlak ve doygun bir piksel hedef parlaklığa tam ulaşamayabilir; renk bozulmaz.
"""
import numpy as np

LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def apply_gamma_luminance(img: np.ndarray, gamma_map: np.ndarray) -> np.ndarray:
    """γ'yı parlaklığa uygular, üç kanalı aynı oranla ölçekler (renk oranları korunur, kırpılma yok)."""
    lum = img @ LUMA
    new_lum = np.power(np.clip(lum, 0.0, 1.0), gamma_map)
    ratio = new_lum / np.maximum(lum, 1e-6)
    ratio = np.minimum(ratio, 1.0 / np.maximum(img.max(axis=-1), 1e-6))   # en büyük kanal ≤ 1
    ratio = np.where(lum > 1e-6, ratio, 1.0)                               # tam siyah piksel aynen kalır
    return img * ratio[..., None]


def apply_correction(img: np.ndarray, gain_map: np.ndarray, gamma_map: np.ndarray,
                     mode: str = "kanal") -> np.ndarray:
    """Her pikseli kendi kanal kazancıyla çarpar, gamma uygular, 0-1 aralığına kırpar.

    img:       (H, W, 3) RGB, 0-1
    gain_map:  (H, W, 3) piksel başına kanal kazançları
    gamma_map: (H, W)    piksel başına gamma (out = in ** γ)
    mode:      "kanal" (her kanala ayrı γ) ya da "parlaklik" (γ parlaklığa, renk oranı korunur)
    """
    out = np.clip(img * gain_map, 0.0, 1.0)
    if mode == "parlaklik":
        out = apply_gamma_luminance(out, gamma_map)
    elif mode == "kanal":
        out = np.power(out, gamma_map[..., None])
    else:
        raise ValueError(f"Bilinmeyen gamma_mode: {mode} (kanal ya da parlaklik olmalı)")
    return np.clip(out, 0.0, 1.0).astype(np.float32)
