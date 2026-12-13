import numpy as np
import pytest

from uwenhance import Params, enhance
from uwenhance.baselines import global_gray_world

P = Params()


def test_her_yeri_ayni_bozuk_fotograf_global_ile_ayni_olur():
    """Baştan sona aynı mavi: β = 0 olmalı ve renk düzeltmesi karşılaştırma yöntemiyle aynı çıkmalı.

    CLAHE adaptif olduğunda son görüntü farklıdır (bizimki CLAHE'yi bölgeye göre ayarlar);
    bu yüzden renk düzeltmesini CLAHE'siz, tam görüntüyü de adaptif CLAHE kapalıyken karşılaştırırız.
    """
    rng = np.random.default_rng(5)
    img = np.clip(rng.normal([0.12, 0.40, 0.55], 0.03, (120, 160, 3)), 0, 1).astype(np.float32)
    res = enhance(img, P)
    assert res.beta == pytest.approx(0.0)
    np.testing.assert_allclose(res.corrected, global_gray_world(img, P, with_clahe=False), atol=2 / 255)
    # Görüntüye bağlı ek adımlar (adaptif CLAHE, adaptif keskinleştirme, koruma maskesi) kapalıyken
    # son görüntü de karşılaştırma yöntemiyle aynı olmalı.
    sabit = enhance(img, P.with_(use_adaptive_clahe=False, use_adaptive_sharpen=False, use_keep_mask=False))
    np.testing.assert_allclose(sabit.output, global_gray_world(img, P), atol=2 / 255)


def test_yarisi_mavi_yarisi_dogal_fotograf_bolgesel_kalir():
    """Üst yarı mavi sis, alt yarı dengeli: bozulma bölgesel, β = 1 olmalı."""
    rng = np.random.default_rng(6)
    img = np.empty((120, 160, 3), dtype=np.float32)
    img[:60] = rng.normal([0.10, 0.40, 0.60], 0.03, (60, 160, 3))
    img[60:] = rng.normal([0.45, 0.45, 0.42], 0.03, (60, 160, 3))
    res = enhance(np.clip(img, 0, 1), P)
    assert res.beta == pytest.approx(1.0)


def test_harmanlama_kapaliyken_beta_bir():
    img = np.full((64, 64, 3), [0.2, 0.4, 0.5], dtype=np.float32)
    assert enhance(img, P.with_(use_global_blend=False)).beta == 1.0


def test_sis_perdesi_kalkinca_kontrast_artar_ve_sinirlar_korunur():
    from uwenhance.dehaze import remove_veil
    rng = np.random.default_rng(7)
    sahne = rng.uniform(0, 1, (60, 80, 3)).astype(np.float32)
    sisli = 0.5 * sahne + np.float32(0.3)                                   # renksiz puslu perde eklendi
    temiz = remove_veil(sisli)
    assert temiz.min() >= 0.0 and temiz.max() <= 1.0
    assert temiz.std() > 1.5 * sisli.std()
    assert np.allclose(remove_veil(sisli, strength=0.0), sisli)


def test_gorsel_mod_sis_gidermeyi_acar():
    assert Params.visual().use_dehaze and not Params().use_dehaze




def test_sis_giderme_rengi_degistirmez():
    """Gri bir sahneye renksiz sis eklenip kaldırılınca R, G, B yine eşit kalmalı (pembeleşme yok)."""
    from uwenhance.dehaze import remove_veil
    rng = np.random.default_rng(8)
    gri = rng.uniform(0, 1, (40, 40, 1)) * np.ones(3)
    out = remove_veil((0.6 * gri + 0.3).astype(np.float32))
    np.testing.assert_allclose(out[..., 0], out[..., 1], atol=1e-6)
    np.testing.assert_allclose(out[..., 1], out[..., 2], atol=1e-6)


def test_kirmizi_freni_parlak_mavide_pembelesmeyi_onler():
    """Parlak mavi su: R iki katına çıkarılınca pembeleşirdi; fren R'yi G ve B'nin altında tutar."""
    from uwenhance.dehaze import limit_red_overshoot
    orijinal = np.full((20, 20, 3), [0.45, 0.80, 0.95], dtype=np.float32)
    duzeltilmis = np.full((20, 20, 3), [0.90, 0.78, 0.85], dtype=np.float32)   # kırmızı taşmış
    out = limit_red_overshoot(duzeltilmis, orijinal)
    assert out[..., 0].max() < 0.78                          # artık pembe değil
    np.testing.assert_allclose(out[..., 1:], duzeltilmis[..., 1:])   # G ve B'ye dokunulmaz


def test_kirmizi_freni_orijinalde_kirmizi_olani_bozmaz():
    """Fotoğrafta zaten turuncu olan halat frenlenmez: yalnızca bizim eklediğimiz fazlalık kesilir."""
    from uwenhance.dehaze import limit_red_overshoot
    halat = np.full((10, 10, 3), [0.60, 0.40, 0.20], dtype=np.float32)
    np.testing.assert_allclose(limit_red_overshoot(halat, halat), halat, atol=1e-6)


def test_su_haritasi_duz_yeri_su_dokulu_yeri_nesne_sayar():
    from uwenhance.dehaze import water_map
    rng = np.random.default_rng(3)
    img = np.full((80, 160, 3), [0.2, 0.5, 0.7], dtype=np.float32)          # düz mavi su
    img[:, 80:] = rng.uniform(0, 1, (80, 80, 3))                             # sağ yarı: dokulu mercan
    su = water_map(img)
    assert su[:, :40].mean() > 0.9 and su[:, 120:].mean() < 0.1


def test_gorsel_mod_kirmizi_frenini_acar_deney_ayarlari_degismez():
    assert Params.visual().use_red_guard and not Params().use_red_guard
    assert not Params().use_dehaze


def test_kirmizi_freni_sari_mercani_yesil_birakmaz():
    """Sarımsı-yeşil mercan (B çok düşük): düzeltmenin eklediği kırmızı aynen kalmalı (altın rengi olsun)."""
    from uwenhance.dehaze import limit_red_overshoot
    orijinal = np.full((10, 10, 3), [0.55, 0.65, 0.20], dtype=np.float32)
    duzeltilmis = np.full((10, 10, 3), [0.90, 0.55, 0.25], dtype=np.float32)
    np.testing.assert_allclose(limit_red_overshoot(duzeltilmis, orijinal), duzeltilmis, atol=1e-6)
