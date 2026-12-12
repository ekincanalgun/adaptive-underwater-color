import numpy as np
import pytest

from uwenhance import Params, decode_image, encode_image, enhance
from uwenhance.correction import apply_correction
from uwenhance.smoothing import coefficient_maps, neighbor_average


def test_sabit_izgara_yumusatmada_degismez():
    g = np.full((8, 8, 3), 1.7, dtype=np.float32)
    np.testing.assert_allclose(neighbor_average(g, 3), g)


def test_yumusatma_sinirdaki_sicramayi_azaltir():
    gamma = np.ones((4, 4), dtype=np.float32)
    gamma[:, 2:] = 1.4
    gains = np.ones((4, 4, 3), dtype=np.float32)
    _, smooth = coefficient_maps(gains, gamma, 100, 100, smooth=True)
    _, hard = coefficient_maps(gains, gamma, 100, 100, smooth=False)
    jump = lambda m: np.abs(np.diff(m, axis=1)).max()
    assert jump(smooth) < jump(hard) / 5


def test_birim_katsayilar_goruntuyu_degistirmez():
    img = np.random.default_rng(1).uniform(0, 1, (20, 30, 3)).astype(np.float32)
    out = apply_correction(img, np.ones_like(img), np.ones(img.shape[:2], np.float32))
    np.testing.assert_allclose(out, img, atol=1e-6)


def test_uctan_uca_mavi_goruntu_kirmiziya_kayar():
    rng = np.random.default_rng(2)
    img = np.clip(rng.normal([0.12, 0.40, 0.55], 0.05, (120, 160, 3)), 0, 1).astype(np.float32)
    res = enhance(img, Params())
    assert res.output.shape == img.shape
    assert 0.0 <= res.output.min() and res.output.max() <= 1.0
    r_ratio = lambda x: x[..., 0].mean() / x[..., 2].mean()
    assert r_ratio(res.corrected) > 2 * r_ratio(img)


@pytest.mark.parametrize("fmt", ["png", "tiff"])
def test_kayipsiz_formatlar_birebir_geri_okunur(fmt):
    img = np.random.default_rng(3).integers(0, 256, (16, 16, 3)).astype(np.float32) / 255
    back = decode_image(encode_image(img, fmt))
    np.testing.assert_allclose(back, img, atol=1e-6)


def test_jpeg_kodlanir():
    img = np.full((16, 16, 3), 0.5, dtype=np.float32)
    assert encode_image(img, "jpeg")[:2] == b"\xff\xd8"
