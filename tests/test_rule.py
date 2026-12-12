import numpy as np
import pytest

from uwenhance.config import Params
from uwenhance.rule import compute_correction, distortion_score, smoothstep

# Dokümandaki sayısal örnek ilk sınırla (kırmızı en fazla 2,5, sabit) yazıldı. Sonradan
# varsayılanlar değişti (1. tur: 1,8; 3. tur: parlaklığa bağlı dinamik sınır ve doğal renk
# koruma). Örnek bozulmasın diye testte eski kural açıkça veriliyor.
P = Params().with_(red_gain_range=(1.0, 2.5), use_dynamic_red=False, use_color_protect=False)


def test_smoothstep_edges():
    assert smoothstep(0.1, 0.5, 0.05) == 0.0
    assert smoothstep(0.1, 0.5, 0.9) == 1.0
    assert smoothstep(0.1, 0.5, 0.3) == pytest.approx(0.5)


def test_doc_example_bozuk_bolge():
    """Gereksinim dokümanındaki örnek: R=35, G=105, B=145."""
    rgb = np.array([35, 105, 145], dtype=np.float32) / 255
    d, _, s = distortion_score(rgb)
    assert d == pytest.approx(0.72, abs=0.01)
    corr = compute_correction(rgb, P)
    assert corr.weight == pytest.approx(1.0)
    assert corr.gains[0] == pytest.approx(2.5)          # 2,71 → 2,5'te sınırlandı
    assert corr.gains[1] == pytest.approx(95 / 105, abs=1e-3)
    assert corr.gains[2] == pytest.approx(0.7)          # 0,66 → 0,7'de sınırlandı
    after = rgb * corr.gains * 255
    np.testing.assert_allclose(after, [87.5, 95, 101.5], atol=0.5)


def test_doc_example_dengeli_bolgeye_dokunulmaz():
    rgb = np.array([120, 125, 130], dtype=np.float32) / 255
    corr = compute_correction(rgb, P)
    assert corr.score == pytest.approx(0.06, abs=0.01)
    assert corr.weight == 0.0
    np.testing.assert_allclose(corr.gains, [1, 1, 1])


def test_agirlik_kapaliyken_dengeli_bolge_de_duzeltilir():
    rgb = np.array([120, 125, 130], dtype=np.float32) / 255
    corr = compute_correction(rgb, P.with_(use_weight=False))
    assert corr.weight == 1.0
    assert corr.gains[0] > 1.0


def test_gamma_karanlik_aydinlatir_aydinlik_karartir():
    dark = compute_correction(np.array([0.12, 0.12, 0.12], dtype=np.float32), P)
    bright = compute_correction(np.array([0.85, 0.85, 0.85], dtype=np.float32), P)
    mid = compute_correction(np.array([0.45, 0.45, 0.45], dtype=np.float32), P)
    assert dark.gamma < 1.0
    assert bright.gamma > 1.0
    assert mid.gamma == pytest.approx(1.0)
    lo, hi = P.gamma_range
    assert lo <= dark.gamma and bright.gamma <= hi


def test_izgara_uzerinde_vektorel_calisir():
    grid = np.random.default_rng(0).uniform(0.05, 0.9, (6, 8, 3)).astype(np.float32)
    corr = compute_correction(grid, P)
    assert corr.gains.shape == (6, 8, 3)
    assert corr.gamma.shape == corr.weight.shape == (6, 8)
    assert np.all(corr.gains[..., 0] >= 1.0) and np.all(corr.gains[..., 0] <= 2.5)
