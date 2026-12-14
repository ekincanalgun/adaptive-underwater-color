"""Kırmızı kanal telafisi (redcomp.py, yalnızca görsel mod) testleri."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from uwenhance import Params, enhance  # noqa: E402
from uwenhance.redcomp import compensate_red, red_comp_grids  # noqa: E402


def _green_photo(h=96, w=128, seed=0):
    """Kırmızısı neredeyse hiç olmayan yeşil su fotoğrafı (R ≈ 0,04, G ≈ 0,7, B ≈ 0,4)."""
    rng = np.random.default_rng(seed)
    base = np.array([0.04, 0.70, 0.40], np.float32)
    tex = rng.normal(0, 0.05, (h, w, 1)).astype(np.float32)
    return np.clip(base + tex, 0, 1)


def test_varsayilan_ayarda_kapali():
    """Deney (sade mod) ayarları telafi kullanmaz: rapordaki PSNR değişmez."""
    assert Params().use_red_comp is False
    assert Params().to_visual().use_red_comp is True


def test_yesil_fotografta_kirmizi_artar():
    img = _green_photo()
    t, deficit = red_comp_grids(img, 8, 8, 0.10, 0.25)
    assert t.min() > 0.9                                   # her bölge çok yeşil: tam telafi
    out = compensate_red(img, np.ones(img.shape[:2], np.float32), np.full(img.shape[:2], deficit.mean()))
    assert out[..., 0].mean() > img[..., 0].mean() + 0.2
    assert np.array_equal(out[..., 1:], img[..., 1:])       # yalnızca kırmızı değişir


def test_kirmizili_bolgeye_dokunmaz():
    """Bölgesel karar: sağ yarısı kırmızımsı (mercan) olan fotoğrafta o yarı telafi almaz."""
    img = _green_photo()
    img[:, 64:] = [0.55, 0.45, 0.35]
    t, _ = red_comp_grids(img, 8, 8, 0.10, 0.25)
    assert t[:, :3].min() > 0.9
    assert t[:, 6:].max() < 0.05


def test_normal_fotografta_sonuc_birebir_ayni():
    """Kırmızısı yeterli fotoğrafta telafi açık ya da kapalı sonuç piksel piksel aynı."""
    rng = np.random.default_rng(1)
    img = np.clip(np.array([0.45, 0.5, 0.55], np.float32) + rng.normal(0, 0.08, (96, 128, 3)), 0, 1).astype(np.float32)
    v = Params().to_visual()
    a = enhance(img, v)
    b = enhance(img, v.with_(use_red_comp=False))
    assert a.red_comp == 0.0
    assert np.array_equal(a.output, b.output)


def test_yesil_fotograf_daha_dengeli_ve_karanlik_degil():
    img = _green_photo()
    v = Params().to_visual()
    a = enhance(img, v).output
    b = enhance(img, v.with_(use_red_comp=False)).output
    gap = lambda x: abs(x[..., 1].mean() - x[..., 0].mean())   # yeşil ile kırmızı arası fark
    assert gap(a) < gap(b)
    lum = lambda x: float((x @ np.array([0.299, 0.587, 0.114], np.float32)).mean())
    assert lum(a) > 0.8 * lum(img)                           # koyulaşmadı
