"""3. turda eklenen adımların testleri: dinamik kırmızı sınırı, doğal renk koruma,
adaptif CLAHE ve tam çözünürlüklü çıktı."""
import numpy as np
import pytest

from uwenhance import Params, enhance
from uwenhance.baselines import global_gray_world
from uwenhance.contrast import clahe_amount
from uwenhance.image_io import resize_max_side
from uwenhance.postprocess import postprocess
from uwenhance.rule import compute_correction, protect_natural_colors, red_gain_cap

P = Params()


# ---------- dinamik kırmızı sınırı ----------

def test_kirmizi_siniri_karanlikta_dusuk_aydinlikta_yuksek():
    cap = red_gain_cap(np.array([0.05, 0.30, 0.70], dtype=np.float32), P)
    assert cap[0] == pytest.approx(P.red_cap_dark)
    assert cap[2] == pytest.approx(P.red_cap_bright)
    assert cap[0] < cap[1] < cap[2]


def test_karanlik_mavi_bolgede_kirmizi_az_buyur():
    """Aynı mavi ton; karanlık bölge parlak bölgeden daha az kırmızı kazancı almalı (gürültü büyümesin)."""
    ton = np.array([0.10, 0.40, 0.55], dtype=np.float32)
    karanlik = compute_correction(ton * 0.25, P)
    parlak = compute_correction(ton * 1.3, P)
    assert karanlik.gains[0] <= P.red_cap_dark + 1e-6
    assert parlak.gains[0] > karanlik.gains[0]


def test_global_yontem_dinamik_sinirdan_etkilenmez():
    img = np.random.default_rng(1).uniform(0, 0.6, (40, 60, 3)).astype(np.float32)
    a = global_gray_world(img, P.with_(use_dynamic_red=True))
    b = global_gray_world(img, P.with_(use_dynamic_red=False))
    np.testing.assert_allclose(a, b)


# ---------- doğal renk koruma ----------

def test_duz_renkli_izgarada_koruma_yok():
    grid = np.full((8, 8, 3), [0.1, 0.4, 0.5], dtype=np.float32)
    est, rho = protect_natural_colors(grid, P)
    assert np.all(rho == 0)
    np.testing.assert_allclose(est, grid, atol=1e-6)


def test_mavi_suda_kirmizi_mercan_korunur():
    """Mavi suyun ortasında kırmızımsı bir bölge: koruma açıkken o bölge suyun düzeltmesini alır,
    yani kırmızısı bastırılmaz (kendi ortalamasına göre 'zaten kırmızı' sanılmaz)."""
    grid = np.full((8, 8, 3), [0.10, 0.35, 0.50], dtype=np.float32)
    grid[4, 4] = [0.40, 0.25, 0.30]                                   # mercan
    acik = compute_correction(grid, P.with_(use_dynamic_red=False))
    kapali = compute_correction(grid, P.with_(use_dynamic_red=False, use_color_protect=False))
    assert acik.protect[4, 4] > 0.9 and acik.protect[0, 0] < 0.1
    assert acik.gains[4, 4, 0] > kapali.gains[4, 4, 0] + 0.3        # mercan daha fazla kırmızı alır
    np.testing.assert_allclose(acik.gains[0, 0], kapali.gains[0, 0], atol=1e-6)  # uzaktaki su aynı


# ---------- adaptif CLAHE ----------

def test_clahe_miktari_tablodaki_gibi():
    c = np.array([0.20, 0.10, 0.07, 0.03, 0.03], dtype=np.float32)   # kontrast
    b = np.array([0.50, 0.50, 0.50, 0.60, 0.04], dtype=np.float32)   # parlaklık
    n = np.array([0.01, 0.01, 0.01, 0.003, 0.003], dtype=np.float32)  # gürültü
    a = clahe_amount(c, b, n, P)
    assert a[0] < 0.1                      # zaten net
    assert 0.15 < a[1] < 0.45              # hafif soluk
    assert 0.4 < a[2] < 0.75               # düşük kontrast
    assert a[3] == pytest.approx(P.clahe_amount_max, abs=0.02)  # çok soluk ve aydınlık
    assert a[4] < 0.05                     # çok karanlık: sınırlı
    assert np.all(a[1:4] <= P.clahe_amount_max + 1e-6)


def test_gurultulu_duz_bolgede_clahe_kisilir():
    sakin = clahe_amount(np.float32(0.05), np.float32(0.5), np.float32(0.005), P)
    gurultulu = clahe_amount(np.float32(0.05), np.float32(0.5), np.float32(0.045), P)
    assert gurultulu < 0.5 * sakin


def test_clahe_miktari_sifirsa_clahe_yok_birse_tam_clahe():
    img = np.random.default_rng(4).uniform(0.2, 0.5, (64, 64, 3)).astype(np.float32)
    q = P.with_(sharpen_amount=0.0)
    sifir = postprocess(img, q, np.zeros((64, 64), np.float32))
    tam = postprocess(img, q, np.ones((64, 64), np.float32))
    np.testing.assert_allclose(sifir, img, atol=4 / 255)            # yalnızca Lab dönüşümü yuvarlaması
    np.testing.assert_allclose(tam, postprocess(img, q), atol=1e-6)


# ---------- tam çözünürlük ----------

def test_cikti_girdiyle_ayni_boyutta_ve_kucugune_benzer():
    rng = np.random.default_rng(9)
    kucuk = np.clip(rng.normal([0.12, 0.40, 0.55], 0.06, (60, 80, 3)), 0, 1).astype(np.float32)
    import cv2
    buyuk = cv2.resize(kucuk, (1600, 1200), interpolation=cv2.INTER_LINEAR)
    sonuc = enhance(buyuk, P)
    assert sonuc.output.shape == buyuk.shape
    kucuk_sonuc = enhance(resize_max_side(buyuk, P.max_side), P).output
    geri = resize_max_side(sonuc.output, P.max_side)
    assert np.abs(geri - kucuk_sonuc).mean() < 0.03


def test_640_ve_altinda_davranis_degismez():
    """Deneylerdeki gibi zaten küçük fotoğrafta analiz kopyası fotoğrafın kendisidir."""
    img = np.random.default_rng(10).uniform(0, 0.7, (48, 64, 3)).astype(np.float32)
    assert resize_max_side(img, P.max_side) is img
    assert enhance(img, P).output.shape == img.shape
