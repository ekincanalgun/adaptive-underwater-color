"""Tüm adımları birleştiren ana akış.

Tam çözünürlük: ANALİZ (bölgeler, kural, CLAHE miktarı) her zaman uzun kenarı max_side
(640) olan küçük bir kopyada yapılır; çıkan katsayı haritaları orijinal boyuta büyütülüp
düzeltme ORİJİNAL fotoğrafa uygulanır. Bunu bir terziye benzetebiliriz: ölçü küçük bir
kalıp üzerinde alınır, kumaş gerçek boyutunda kesilir. Böylece detay kaybolmaz.
Fotoğraf zaten 640 px veya daha küçükse (deneylerde olduğu gibi) iki kopya aynıdır.

Adımlar:
    1    okuma ve analiz kopyası
    2-3  8x8 bölge, bölge ortalamaları
    4    kural: renk koruma, bozulma skoru, ağırlık, kazanç (dinamik kırmızı sınırı), gamma
    4b   global harmanlama (β)
    5    yumuşatma ve piksel haritaları
    5b   kırmızı sınırını büyütülmüş haritada YENİDEN uygulama
         (komşu ortalaması ve harmanlama, bölgede konan sınırı aşabiliyordu)
    6a   parlak yerleri koruma (görsel mod)
    6    düzeltmeyi uygulama (gamma: kanal ya da parlaklık yolu)
    6b   kırmızı taşmasını frenleme (görsel mod)
    6c   uyarlanır sis giderme (görsel mod): pus yeşil-mavi kanaldan ölçülür, yerel kontrast yüksekse
         azaltılır; fotoğrafın çoğu zaten iyiyse (maske ortalaması düşük) şiddet ayrıca hafifletilir
    (yarı su üstü fotoğraf: enhance_auto su yüzeyini bulur, enhance_split yalnızca altını düzeltir)
    6d   kaybolmuş kanal koruması: yeşil ya da mavi neredeyse boşsa (göl, yosunlu yeşil su) gerçek
         renk bilinemez; uydurma sarı yerine renkler kısılır (her modda; UIEB'de tetiklenmez)
    7    CLAHE (uyarlanır), keskinleştirme (uyarlanır). Görsel modda açık su koruması: düz suda
         CLAHE azaltılır ve kenar koruyucu yumuşatma yapılır (sıkıştırma kareleri büyümesin)
    8    iyi bölgeleri koruma maskesi m (0 = orijinali koru, 1 = işle). Bölgesel işlemlerin hepsi
         m ile sınırlanır: renk/gamma sonucu (1-m)·orijinal + m·düzeltilmiş olur, CLAHE ve
         keskinleştirme miktarları m ile çarpılır. Sis giderme ise fotoğrafın tamamına aynı şiddette
         uygulanan TEK bir karardır (şiddeti pusa göre); maskeden sonra gelir, böylece korunan ve
         işlenen bölgeler arasında "yama" görüntüsü oluşmaz.
"""
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from .config import Params
from .contrast import clahe_amount, noise_share, region_contrast_stats
from .redcomp import compensate_red, finish, red_comp_grids
from .correction import apply_correction
from .dehaze import (haze_strength, limit_red_overshoot, lost_channel_share, mute_colors, protect_highlights,
                     remove_veil, water_map)
from .global_blend import blend_toward_global
from .image_io import read_image, resize_max_side
from .postprocess import postprocess
from .regions import LUMA, RegionStats, analyze_regions, split_regions
from .rule import Correction, compute_correction, smoothstep
from .smoothing import blocky, coefficient_maps, neighbor_average, upsample
from .waterline import detect_waterline, line_rows


@dataclass
class EnhanceResult:
    output: np.ndarray        # son görüntü (RGB, 0-1), girdiyle aynı boyutta
    corrected: np.ndarray     # yalnızca renk/parlaklık düzeltmesi, CLAHE öncesi
    stats: RegionStats        # bölge ortalamaları (analiz kopyasında)
    correction: Correction    # bölge başına s, w, ρ, kazanç, gamma
    gain_map: np.ndarray      # (H, W, 3) piksel başına kazanç
    gamma_map: np.ndarray     # (H, W)    piksel başına gamma
    beta: float = 1.0         # harmanlama oranı: 0 = tamamen global, 1 = tamamen bölgesel
    clahe_amount: np.ndarray | None = None   # (rows, cols) bölge başına CLAHE miktarı a
    keep: np.ndarray | None = None           # (rows, cols) işlem maskesi: 0 = orijinal korundu, 1 = işlendi
    sharpen: np.ndarray | None = None        # (rows, cols) bölge başına ortalama keskinleştirme
    dehaze: float | None = None              # kullanılan sis giderme şiddeti (görsel mod)
    haze: float | None = None                # ölçülen pus oranı h (görsel mod)
    lost: float = 0.0                        # kaybolmuş kanal payı (0 = yok, 1 = yeşil/mavi tamamen boş)
    top: int = 0                             # yarı su üstü fotoğrafta su altı bölümünün başladığı satır
    red_comp: float = 0.0                    # kırmızı telafisi alan bölge payı (ortalama t; 0 = uygulanmadı)


def grid_to_map(grid: np.ndarray, height: int, width: int, kernel: int, smooth: bool) -> np.ndarray:
    """Bölge ızgarasındaki tek bir değeri (ör. CLAHE miktarı) piksel haritasına çevirir (5. adımla aynı yol)."""
    if smooth:
        return upsample(neighbor_average(grid, kernel), height, width)
    return blocky(grid, height, width)


def region_means(values: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """(H, W) bir haritanın bölge ortalamaları (rows, cols)."""
    slices = split_regions(values.shape, rows, cols)
    return np.array([[values[ys, xs].mean() for ys, xs in row] for row in slices], dtype=np.float32)


def final_red_cap(corr: Correction, beta: float, p: Params, h: int, w: int) -> np.ndarray | None:
    """5b: piksel boyutunda kırmızı kazanç sınırı haritası (H, W) ya da None.

    Bölgedeki dinamik sınır, harmanlamayla aynı oranda global sınıra (red_gain_range[1]) karışır;
    böylece β = 0'da (tamamen global) sınır global yöntemin sınırıyla aynıdır ve sonuç değişmez.
    Sınır haritası komşu ortalaması OLMADAN, yalnızca bilineer büyütülür: her bölgenin merkezinde
    tam kendi sınırı geçerlidir.
    """
    if corr.red_cap is None or not p.use_final_red_cap:
        return None
    cap = beta * corr.red_cap + (1.0 - beta) * p.red_gain_range[1]
    cap = np.maximum(cap, p.red_gain_range[0]).astype(np.float32)
    return grid_to_map(cap, h, w, 1, p.use_smoothing)


def keep_grid(stats: RegionStats, small: np.ndarray, corr: Correction, p: Params) -> np.ndarray:
    """8: bölge başına işlem maskesi (0 = orijinali koru, 1 = sonucu kullan).

    İhtiyaç ORİJİNAL fotoğraftan ölçülür (her yöntem için aynı karar):
        renk ihtiyacı      = w (4. adımdaki ağırlık)
        parlaklık ihtiyacı = smoothstep(lum_t0, lum_t1, |L - hedef|)
        kontrast ihtiyacı  = 1 - smoothstep(keep_contrast_lo, keep_contrast_hi, std(L))
        ihtiyaç            = en büyüğü (biri bile "gerek var" diyorsa bölge işlenir)
        maske              = smoothstep(0, keep_t1, ihtiyaç)
    """
    lum = stats.mean_rgb @ LUMA
    bright_need = smoothstep(p.lum_t0, p.lum_t1, np.abs(lum - p.target_luminance))
    contrast, _, _ = region_contrast_stats(small, p.grid_rows, p.grid_cols)
    flat_need = 1.0 - smoothstep(p.keep_contrast_lo, p.keep_contrast_hi, contrast)
    need = np.maximum.reduce([corr.weight, bright_need, flat_need])
    return smoothstep(0.0, p.keep_t1, need).astype(np.float32)


def enhance(img: np.ndarray, p: Params = Params()) -> EnhanceResult:
    """Okunmuş bir RGB 0-1 görüntüyü iyileştirir; sonuç girdiyle aynı boyuttadır.

    Görsel modda (use_red_comp) kırmızısı neredeyse hiç olmayan fotoğraflara önce kırmızı telafisi
    uygulanır (redcomp.py). Bu fotoğraflarda yöntem iki kez çalışır: telafili ve telafisiz; sonuç
    ikisinin karışımıdır. Diğer bütün fotoğraflarda sonuç telafi yokmuş gibi birebir aynıdır.
    """
    if not p.use_red_comp:
        return _enhance_core(img, p)
    base = p.with_(use_red_comp=False)
    plain = _enhance_core(img, base)
    t_grid, deficit_grid = red_comp_grids(resize_max_side(img, p.max_side), p.grid_rows, p.grid_cols,
                                          p.red_comp_r0, p.red_comp_r1)
    if float(t_grid.max()) <= 0.01:            # hiçbir bölgede kırmızı çok az değil: adımı atla
        return plain
    h, w = img.shape[:2]
    t_map, deficit_map = upsample(t_grid, h, w), upsample(deficit_grid, h, w)
    comp = _enhance_core(compensate_red(img, t_map, deficit_map), base)
    out = finish(img, comp.output, plain.output, t_map, p.red_comp_tint, p.red_comp_sat, p.red_comp_bright)
    return replace(comp, output=out, red_comp=float(t_grid.mean()))


def _enhance_core(img: np.ndarray, p: Params = Params()) -> EnhanceResult:
    """Okunmuş bir RGB 0-1 görüntüyü iyileştirir; sonuç girdiyle aynı boyuttadır.

    Kullanıcı hiçbir ayar yapmaz; düzeltme miktarına görüntünün kendisi karar verir.
    """
    h, w = img.shape[:2]
    small = resize_max_side(img, p.max_side)                                       # 1 (analiz kopyası)
    scale = max(h, w) / max(small.shape[:2])

    stats = analyze_regions(small, p.grid_rows, p.grid_cols, p.trim_percent)      # 2-3
    corr = compute_correction(stats.mean_rgb, p)                                   # 4 (+ renk koruma, dinamik sınır)
    beta = 1.0
    if p.force_global:
        corr, beta = blend_toward_global(small, corr, p, beta=0.0)                 # 4b (karşılaştırma)
    elif p.use_global_blend:
        corr, beta = blend_toward_global(small, corr, p)                           # 4b
    keep = mask = None
    if p.use_keep_mask:                                                            # 8 (karar orijinalden)
        keep = keep_grid(stats, small, corr, p)
        mask = grid_to_map(keep, h, w, p.smooth_kernel, p.use_smoothing)
    gain_map, gamma_map = coefficient_maps(corr.gains, corr.gamma, h, w,           # 5 (doğrudan tam boyuta)
                                           p.smooth_kernel, p.use_smoothing)
    cap_map = final_red_cap(corr, beta, p, h, w)
    if cap_map is not None:
        gain_map[..., 0] = np.minimum(gain_map[..., 0], cap_map)                   # 5b
    if p.use_dehaze:  # görsel mod: parlak yerler pembeleşmesin
        gain_map = protect_highlights(img, gain_map)                               # 6a
    corrected = apply_correction(img, gain_map, gamma_map, p.gamma_mode)           # 6

    water = None
    if p.use_red_guard or (p.use_postprocess and p.use_adaptive_sharpen) or p.clahe_water_cut > 0 \
            or p.denoise_water > 0:
        water = water_map(small)
        if water.shape != (h, w):
            water = cv2.resize(water, (w, h), interpolation=cv2.INTER_LINEAR)
    if p.denoise_water > 0:
        smooth = cv2.bilateralFilter(corrected.astype(np.float32), 5, 0.035, 5)
        a = (p.denoise_water * water)[..., None]
        corrected = ((1.0 - a) * corrected + a * smooth).astype(np.float32)
    if p.use_red_guard:  # görsel mod: eklenen kırmızı taşmasın
        corrected = limit_red_overshoot(corrected, img, water,
                                        p.red_q_dark, p.red_q_bright)              # 6b
    if mask is not None:  # 8: ihtiyacı olmayan bölgede renk/parlaklık düzeltmesi geri alınır
        corrected = ((1.0 - mask[..., None]) * img + mask[..., None] * corrected).astype(np.float32)
    dehaze_s = haze = None
    if p.use_dehaze:     # görsel mod: renksiz sis perdesi, şiddeti pusa göre
        if p.dehaze_adaptive:
            small_c = corrected if corrected.shape == small.shape else resize_max_side(corrected, p.max_side)
            local_contrast = float(np.median(region_contrast_stats(small_c, p.grid_rows, p.grid_cols)[0]))
            dehaze_s, haze, _ = haze_strength(corrected, p.dehaze_min, p.dehaze_strength,
                                              p.haze_h0, p.haze_h1, p.range_r0, p.range_r1, p.dehaze_lo,
                                              p.haze_source, local_contrast, p.haze_contrast_lo,
                                              p.haze_contrast_hi, p.haze_contrast_cut)
        else:
            dehaze_s = p.dehaze_strength
        if keep is not None and p.dehaze_need_link > 0:   # fotoğrafın çoğu iyiyse sis giderme hafifler
            dehaze_s *= (1.0 - p.dehaze_need_link) + p.dehaze_need_link * float(keep.mean())
        corrected = remove_veil(corrected, p.dehaze_lo, p.dehaze_hi, dehaze_s,
                                p.dehaze_color_boost)                              # 6c

    lost = 0.0
    if p.use_lost_guard:                                                           # 6d
        lost = lost_channel_share(img, p.lost_c0, p.lost_c1)
        if lost > 0:
            corrected = mute_colors(corrected, 1.0 - (1.0 - p.lost_color_keep) * lost)

    amount_grid = sharpen_grid = None
    if not p.use_postprocess:
        output = corrected
    else:
        small_corr = corrected if corrected.shape == small.shape else resize_max_side(corrected, p.max_side)
        contrast, bright, noise = region_contrast_stats(small_corr, p.grid_rows, p.grid_cols)
        amount_map = None
        if p.use_clahe and p.use_adaptive_clahe:
            amount_grid = clahe_amount(contrast, bright, noise, p)                 # 7a (bizim kural)
            if keep is not None:
                amount_grid = amount_grid * keep
            amount_map = grid_to_map(amount_grid, h, w, p.smooth_kernel, p.use_smoothing)
            if p.clahe_water_cut > 0:
                amount_map = (amount_map * (1.0 - p.clahe_water_cut * water)).astype(np.float32)
        elif p.use_clahe and mask is not None:
            amount_map = mask                                                      # sabit CLAHE, ama yalnızca gereken yerde
        sharpen_map = None
        if p.use_adaptive_sharpen:                                                 # 7b (bizim kural)
            clean = 1.0 - grid_to_map(noise_share(contrast, noise, p), h, w, p.smooth_kernel, p.use_smoothing)
            sharpen_map = (p.sharpen_amount * (1.0 - water) * clean).astype(np.float32)
        if mask is not None:
            sharpen_map = (p.sharpen_amount if sharpen_map is None else sharpen_map) * mask
        if sharpen_map is not None:
            sharpen_grid = region_means(sharpen_map, p.grid_rows, p.grid_cols)
        output = postprocess(corrected, p, amount_map, scale, sharpen_map)         # 7
    return EnhanceResult(output, corrected, stats, corr, gain_map, gamma_map, beta, amount_grid,
                         keep, sharpen_grid, dehaze_s, haze, lost)


def enhance_split(img: np.ndarray, p: Params, waterline, soft: float = 0.03) -> EnhanceResult:
    """Yarı su üstü, yarı su altı ("split shot") fotoğraf: yalnızca su yüzeyinin ALTI düzeltilir.

    waterline: su yüzeyinin yeri, üstten oran. Ya tek sayı (0,4 = fotoğrafın %40 aşağısı, düz çizgi;
               kullanıcı seçer) ya da sütun sütun oranlar dizisi (eğri çizgi; detect_waterline bulur).
    soft     : geçiş bandının yarı genişliği, fotoğraf yüksekliğine oran (0,03 = %3).

    Neden ayrı? Gökyüzü ve dağlar su altı gibi düzeltilirse kırmızı eklenir, pembe/mor olur. Ayrıca
    analiz (bozulma skoru, global harmanlama, pus) gökyüzünü de görüp yanlış karar verir.
    Çözüm: analizi ve düzeltmeyi SADECE çizginin biraz üstünden başlayan su altı parçasında yap,
    sonra yumuşak bir geçişle birleştir:
        maske(satır, sütun) = 0 (çizginin üstü, orijinal kalır) → 1 (çizginin altı, düzeltilmiş)
    Benzetme: duvarın yalnızca alt yarısını boyarken bant çekmek; bandı da hafif silikleştirmek ki
    sınır çizgi gibi görünmesin.
    """
    h, w = img.shape[:2]
    half = max(1.0, soft * h)
    rows_line = line_rows(np.clip(waterline, 0.0, 1.0), h, w)               # sütun başına satır
    top = int(max(0.0, rows_line.min() - half))
    if h - top < 16:              # su altı parçası çok küçük: dokunma
        res = enhance(img, p)
        return replace(res, output=img.copy(), corrected=img.copy(), top=h)
    res = enhance(img[top:], p)
    rows = np.arange(h, dtype=np.float32)[:, None]
    m = smoothstep(0.0, 1.0, (rows - (rows_line[None, :] - half)) / (2.0 * half))[..., None]
    out = img.copy()
    out[top:] = res.output
    out = ((1.0 - m) * img + m * out).astype(np.float32)
    corrected = img.copy()
    corrected[top:] = res.corrected
    return replace(res, output=out, corrected=corrected, top=top)


def enhance_auto(img: np.ndarray, p: Params) -> tuple[EnhanceResult, float | None]:
    """Su yüzeyini kendisi arar: bulursa yalnızca altını düzeltir, bulamazsa normal düzeltir.
    (sonuç, yüzeyin ortalama yeri ya da None) döndürür."""
    line, info = detect_waterline(img)
    if line is None:
        return enhance(img, p), None
    return enhance_split(img, p, line), info["ortalama_yer"]


def enhance_file(path: str | Path, p: Params = Params(),
                 full_res: bool = False) -> tuple[np.ndarray, EnhanceResult]:
    """Dosyayı okuyup iyileştirir. (orijinal, sonuç) döndürür.

    full_res=False: fotoğraf 640 px'e küçültülür (deneylerdeki gibi).
    full_res=True : orijinal boyutta (en fazla output_max_side) düzeltilir.
    """
    img = read_image(path, p.output_max_side if full_res else p.max_side)         # 1
    return img, enhance(img, p)
