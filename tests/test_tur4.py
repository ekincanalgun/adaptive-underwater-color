"""4. turda eklenen adımların testleri: renkli uzayda CLAHE karışımı, uyarlanır sis giderme,
son kırmızı sınırı, iyi bölge koruma maskesi, parlaklık gamması, uyarlanır keskinleştirme,
yeni ölçütler ve deney betiğindeki düzeltmeler."""
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest

from uwenhance import Params, enhance
from uwenhance.correction import apply_correction, apply_gamma_luminance
from uwenhance.dehaze import haze_strength, remove_veil
from uwenhance.image_io import to_float, to_uint8_bgr
from uwenhance.metrics import (clipping_ratio, evaluate, good_region_mae, new_clipping_ratio,
                               regional_consistency)
from uwenhance.pipeline import final_red_cap
from uwenhance.postprocess import clahe_l_channel, postprocess

P = Params()
RNG = np.random.default_rng(42)


def doku(h=120, w=160, seed=0, ince=0.3):
    """Gerçekçi doku: yumuşak lekeler + ince ayrıntı (0-1). ince büyüdükçe bölge kontrastı artar."""
    rng = np.random.default_rng(seed)
    kaba = cv2.resize(rng.uniform(0, 1, (6, 8)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip((1 - ince) * kaba + ince * rng.uniform(0, 1, (h, w)), 0, 1).astype(np.float32)


def desen(h=120, w=160, seed=0):
    """Kaya/mercan gibi ayrıntılı doku: birkaç piksel boyunda lekeler (gürültü değil), 0-1, ortalama ≈ 0,5."""
    rng = np.random.default_rng(seed)
    f = cv2.GaussianBlur(rng.uniform(0, 1, (h, w)).astype(np.float32), (0, 0), 2)
    return ((f - f.min()) / (f.max() - f.min())).astype(np.float32)


def iyi_fotograf(t):
    """Dengeli renkli (hafif sıcak), kontrastlı, orta parlaklıkta (≈ 0,45) 'zaten iyi' bir sahne."""
    return np.clip(np.stack([0.07 + 0.8 * t, 0.05 + 0.8 * t, 0.03 + 0.8 * t], -1), 0, 1).astype(np.float32)


# ---------- 1. CLAHE renkli uzayda karıştırılır ----------

def test_clahe_miktari_sifirsa_goruntu_aynen_kalir():
    bgr = to_uint8_bgr(np.clip(RNG.uniform(0, 1, (64, 64, 3)), 0, 1).astype(np.float32))
    out = clahe_l_channel(bgr, 2.0, 8, np.zeros((64, 64), np.float32))
    assert np.array_equal(out, bgr)


def test_renkli_karisim_eski_yola_gore_kirmiziyi_daha_az_sifirlar():
    """Doygun mavi su: eski yol (L karıştırıp a, b aynen) kırmızıyı 0'a kırpar; yeni yol daha az kırpar."""
    t = doku()
    rgb = np.stack([0.02 + 0.03 * t, 0.25 + 0.35 * t, 0.45 + 0.45 * t], -1).astype(np.float32)
    bgr = to_uint8_bgr(rgb)
    amount = np.full(t.shape, 0.6, np.float32)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l_c = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    l_mix = np.clip(0.4 * l + 0.6 * l_c.astype(np.float32) + 0.5, 0, 255).astype(np.uint8)
    eski = cv2.cvtColor(cv2.merge((l_mix, a, b)), cv2.COLOR_LAB2BGR)
    yeni = clahe_l_channel(bgr, 2.0, 8, amount)
    kirmizi_sifir = lambda x: np.mean(x[..., 2] == 0)
    assert kirmizi_sifir(yeni) <= kirmizi_sifir(eski)
    assert new_clipping_ratio(rgb, to_float(yeni)) <= new_clipping_ratio(rgb, to_float(eski))


# ---------- 2. Uyarlanır sis giderme ----------

def test_duz_gri_goruntu_kararmaz():
    """Eski görsel mod 0,45 griyi 0,09'a indiriyordu (güvenilir siyah/beyaz noktası yok)."""
    gri = np.full((120, 160, 3), 0.45, np.float32)
    assert np.allclose(remove_veil(gri), gri)
    assert enhance(gri, Params.visual()).output.mean() == pytest.approx(0.45, abs=0.03)


def test_sis_siddeti_pusa_gore_degisir():
    sahne = np.repeat(doku()[..., None], 3, axis=-1)
    net = 0.02 + 0.96 * sahne                          # gerçek siyah ve beyaz var
    sisli = 0.45 * sahne + 0.45                        # yarısı perde
    s_net, h_net, _ = haze_strength(net, 0.1, 0.8, 0.1, 0.5, 0.03, 0.1)
    s_sis, h_sis, _ = haze_strength(sisli, 0.1, 0.8, 0.1, 0.5, 0.03, 0.1)
    s_duz, _, _ = haze_strength(np.full_like(net, 0.45), 0.1, 0.8, 0.1, 0.5, 0.03, 0.1)
    assert h_net < h_sis
    assert s_net == pytest.approx(0.1, abs=0.02)
    assert s_sis == pytest.approx(0.8, abs=0.02)
    assert s_duz == 0.0


# ---------- 3. Kırmızı sınırı haritada yeniden uygulanır ----------

def test_kirmizi_kazanci_sinir_haritasini_asmaz():
    """Üst yarı karanlık mavi (düşük sınır), alt yarı aydınlık mavi: komşu ortalaması sınırı aşmamalı."""
    img = np.empty((160, 160, 3), np.float32)
    img[:80] = [0.02, 0.10, 0.16]
    img[80:] = [0.10, 0.45, 0.60]
    img = np.clip(img + RNG.normal(0, 0.01, img.shape), 0, 1).astype(np.float32)
    p = P.with_(use_global_blend=False)
    res = enhance(img, p)
    cap = final_red_cap(res.correction, res.beta, p, 160, 160)
    assert np.all(res.gain_map[..., 0] <= cap + 1e-5)
    eski = enhance(img, p.with_(use_final_red_cap=False))
    assert eski.gain_map[..., 0].max() >= res.gain_map[..., 0].max()


# ---------- 4. İyi bölgeleri koruma maskesi ----------

def test_zaten_iyi_fotografa_neredeyse_dokunulmaz():
    iyi = iyi_fotograf(desen(seed=3))
    res = enhance(iyi, P)
    assert res.keep is not None and res.keep.mean() < 0.1           # bölgelerin büyük çoğunluğu korunur
    assert np.abs(res.output - iyi).mean() < 2.0 / 255             # ortalama değişim 2 gri tonundan az
    eski = enhance(iyi, P.with_(use_keep_mask=False)).output
    assert np.abs(eski - iyi).mean() > 3 * np.abs(res.output - iyi).mean()


def test_yarisi_bozuk_fotografta_iyi_yari_korunur():
    t = desen(seed=4)
    img = iyi_fotograf(t)                                                                      # dengeli
    img[:60] = np.stack([0.03 + 0.1 * t[:60], 0.30 + 0.3 * t[:60], 0.45 + 0.4 * t[:60]], -1)   # mavi sis
    out = enhance(img, P).output
    ust = np.abs(out[:40] - img[:40]).mean()
    alt = np.abs(out[-40:] - img[-40:]).mean()
    assert ust > 10 * alt


# ---------- 5. Parlaklık üzerinden gamma ----------

def test_parlaklik_gammasi_renk_oranini_korur_ve_kirpmaz():
    img = np.array([[[0.10, 0.40, 0.60], [0.50, 0.70, 0.95]]], np.float32)
    out = apply_gamma_luminance(img, np.full((1, 2), 0.6, np.float32))
    np.testing.assert_allclose(out[0, 0] / out[0, 0, 2], img[0, 0] / img[0, 0, 2], rtol=1e-5)
    assert out.max() <= 1.0 + 1e-6
    assert out[0, 0] @ np.array([0.299, 0.587, 0.114]) > img[0, 0] @ np.array([0.299, 0.587, 0.114])
    with pytest.raises(ValueError):
        apply_correction(img, np.ones_like(img), np.ones((1, 2), np.float32), mode="yanlis")


# ---------- 6. Uyarlanır keskinleştirme ----------

def test_keskinlestirme_haritasi_sifirsa_keskinlestirme_yok():
    img = np.clip(RNG.uniform(0.2, 0.8, (64, 64, 3)), 0, 1).astype(np.float32)
    p = P.with_(use_clahe=False)
    hic = postprocess(img, p.with_(sharpen_amount=0.0))
    np.testing.assert_allclose(postprocess(img, p, sharpen_map=np.zeros((64, 64), np.float32)), hic, atol=1 / 255)


def test_acik_suda_keskinlestirme_az_dokulu_yerde_cok():
    img = np.empty((160, 160, 3), np.float32)
    img[:, :80] = [0.10, 0.40, 0.55]                                   # düz su
    img[:, 80:] = np.stack([desen(160, 80, 5)] * 3, -1) * 0.8 + 0.1     # dokulu kaya
    res = enhance(img, P)
    assert res.sharpen[:, :3].mean() < 0.3 * res.sharpen[:, -3:].mean()


def test_yalnizca_clahe_kapatilinca_keskinlestirme_devam_eder():
    img = np.clip(np.stack([desen(seed=6)] * 3, -1) * [0.3, 0.8, 0.9], 0, 1).astype(np.float32)
    clahesiz = enhance(img, P.with_(use_clahe=False)).output
    son_islemsiz = enhance(img, P.with_(use_postprocess=False)).output
    assert np.abs(clahesiz - son_islemsiz).mean() > 0.5 / 255


# ---------- 7. Yeni ölçütler ----------

def test_kirpilma_olculeri():
    org = np.full((10, 10, 3), 0.5, np.float32)
    org[0] = 0.0                                                       # orijinalde zaten siyah satır
    out = org.copy()
    out[1] = 1.0                                                       # yöntem bir satırı beyaza kırptı
    assert clipping_ratio(out) == pytest.approx(20.0)
    assert new_clipping_ratio(org, out) == pytest.approx(10.0)        # zaten siyah olan sayılmaz


def test_iyi_bolge_ve_tutarlilik_olculeri():
    iyi = iyi_fotograf(desen(seed=7))
    assert good_region_mae(iyi, iyi) == 0.0
    assert good_region_mae(iyi, np.clip(iyi + 4 / 255, 0, 1)) == pytest.approx(4.0, abs=0.3)
    assert regional_consistency(np.full((64, 64, 3), [0.2, 0.4, 0.6], np.float32)) == pytest.approx(0.0, abs=1e-6)
    keys = set(evaluate(iyi, iyi, iyi))
    assert {"psnr", "ssim", "uciqe", "tutarlilik", "kirpilma", "yeni_kirpilma", "renk_iyi_mae", "tam_iyi_mae"} <= keys


# ---------- 8. Deney betiği ----------

def _deney_modulu():
    path = Path(__file__).resolve().parent.parent / "scripts" / "run_experiments.py"
    spec = importlib.util.spec_from_file_location("run_experiments", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_her_yontem_kendi_betasini_verir():
    mod = _deney_modulu()
    img = np.clip(np.stack([doku(seed=8)] * 3, -1) * [0.3, 0.8, 0.9], 0, 1).astype(np.float32)
    m = mod.make_methods(P)
    assert m["girdi"][1](img)[1] is None and m["global"][1](img)[1] is None
    assert m["global_adaptif"][1](img)[1] == 0.0
    assert m["bolgesel_adaptif"][1](img)[1] == 1.0 and m["harmansiz"][1](img)[1] == 1.0
    assert "gorsel_mod" in m


def test_birlesik_olcut_en_iyi_adayi_secer():
    mod = _deney_modulu()
    tablo = [{"psnr": 18, "ssim": 0.80, "uciqe": 0.30, "tutarlilik": 0.10, "yeni_kirpilma": 5.0},
             {"psnr": 20, "ssim": 0.85, "uciqe": 0.35, "tutarlilik": 0.05, "yeni_kirpilma": 1.0}]
    puan = mod.combined(tablo)
    assert puan[0] == pytest.approx(0.0) and puan[1] == pytest.approx(1.0)


def test_gorsel_mod_secilen_ayarlarin_ustune_kurulur():
    p = P.with_(blend_s0=0.2, blend_s1=0.4)
    v = p.to_visual()
    assert v.use_dehaze and v.use_red_guard and v.blend_s0 == 0.2
    assert Params.visual() == Params().to_visual()
