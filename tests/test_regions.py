import numpy as np
import pytest

from uwenhance.regions import analyze_regions, grid_edges, split_regions, trimmed_stats


def test_grid_edges_bolunemeyen_boyut():
    e = grid_edges(480, 7)
    assert e[0] == 0 and e[-1] == 480
    assert set(np.diff(e)) <= {68, 69}


def test_bolgeler_goruntuyu_tam_kaplar():
    h, w = 37, 53
    cover = np.zeros((h, w), dtype=int)
    for row in split_regions((h, w), 5, 6):
        for ys, xs in row:
            cover[ys, xs] += 1
    assert np.all(cover == 1)


def test_kirpilmis_ortalama_parlak_noktayi_yok_sayar():
    px = np.full((1000, 3), 0.3, dtype=np.float32)
    px[:5] = 1.0                        # %0,5 parlak yansıma
    assert trimmed_stats(px, 1.0)[0] == pytest.approx(0.3)
    assert trimmed_stats(px, 0.0)[0] > 0.3


def test_analiz_bolge_ortalamalarini_bulur():
    img = np.zeros((80, 80, 3), dtype=np.float32)
    img[:40, :40] = [0.1, 0.4, 0.6]     # sol üst mavi
    img[40:, 40:] = [0.5, 0.5, 0.5]     # sağ alt gri
    st = analyze_regions(img, 2, 2)
    np.testing.assert_allclose(st.mean_rgb[0, 0], [0.1, 0.4, 0.6], atol=1e-5)
    np.testing.assert_allclose(st.mean_rgb[1, 1], [0.5, 0.5, 0.5], atol=1e-5)
    assert st.mean_lum.shape == (2, 2)
