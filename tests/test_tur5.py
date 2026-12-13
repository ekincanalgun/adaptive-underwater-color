"""5. turdaki değişikliklerin testleri: yeşil-mavi tabanlı pus tahmini, sis giderme ile genel
ihtiyaç bağı, ayarların JSON'a yazılıp okunması, birleşik ölçütte en küçük aralık (MIN_SPAN),
ana yöntemle aynı ayara düşen ablasyonların işaretlenmesi ve iki ayrı iyi bölge ölçütü."""
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest

from uwenhance import Params, enhance, load_params, save_params
from uwenhance.dehaze import haze_strength
from uwenhance.metrics import evaluate, good_region_mask

P = Params()


def desen(h=120, w=160, seed=0):
    """Kaya/mercan gibi ayrıntılı doku (0-1)."""
    rng = np.random.default_rng(seed)
    f = cv2.GaussianBlur(rng.uniform(0, 1, (h, w)).astype(np.float32), (0, 0), 2)
    return ((f - f.min()) / (f.max() - f.min())).astype(np.float32)


def puslu_mavi(seed=0):
    """Tipik puslu su altı: kırmızı neredeyse 0, yeşil ve mavi hiç kararmıyor (üstünde gri-mavi perde)."""
    t = desen(seed=seed)
    return np.clip(np.stack([0.01 + 0.04 * t, 0.35 + 0.25 * t, 0.45 + 0.30 * t], -1), 0, 1).astype(np.float32)


def _deney_modulu():
    path = Path(__file__).resolve().parent.parent / "scripts" / "run_experiments.py"
    spec = importlib.util.spec_from_file_location("run_experiments", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------- 1. Pus tahmini kırmızıya bağlı değil ----------

def test_yesil_mavi_tahmini_kirmizisiz_pusu_gorur():
    """Eski yol (üç kanalın en küçüğü) kırmızı 0 olduğu için pusu hiç görmez; yeni yol görür."""
    img = puslu_mavi()
    s_rgb, h_rgb, _ = haze_strength(img, 0.1, 0.8, 0.1, 0.5, 0.03, 0.1, source="rgb")
    s_gb, h_gb, _ = haze_strength(img, 0.1, 0.8, 0.1, 0.5, 0.03, 0.1, source="gb")
    assert h_rgb < 0.05 and s_rgb == pytest.approx(0.1, abs=0.01)
    assert h_gb > 0.4 and s_gb > 0.5


def test_yuksek_yerel_kontrast_pus_tahminini_dusurur():
    img = puslu_mavi()
    _, h_yok, _ = haze_strength(img, 0.1, 0.8, 0.1, 0.5, 0.03, 0.1, contrast=0.02)
    _, h_var, _ = haze_strength(img, 0.1, 0.8, 0.1, 0.5, 0.03, 0.1, contrast=0.20, c_cut=0.5)
    assert h_var == pytest.approx(0.5 * h_yok, rel=1e-4)


def test_bilinmeyen_pus_kaynagi_hata_verir():
    with pytest.raises(ValueError):
        haze_strength(puslu_mavi(), 0.1, 0.8, 0.1, 0.5, 0.03, 0.1, source="xyz")


# ---------- 2. Sis giderme fotoğrafın genel ihtiyacına bağlı ----------

def test_ihtiyac_bagi_sis_giderme_siddetini_dusurur_ama_artirmaz():
    v = Params.visual()
    img = puslu_mavi(seed=3)
    bagsiz = enhance(img, v.with_(dehaze_need_link=0.0))
    bagli = enhance(img, v.with_(dehaze_need_link=0.7))
    k = float(bagli.keep.mean())
    assert bagli.dehaze == pytest.approx(bagsiz.dehaze * (0.3 + 0.7 * k), rel=1e-4)
    assert bagli.dehaze <= bagsiz.dehaze + 1e-9


def test_deney_ayarlarinda_sis_giderme_kapali():
    """Deney (PSNR) ayarları değişmedi: sis giderme ve kırmızı freni yalnız görsel modda."""
    assert P.use_dehaze is False and P.use_red_guard is False
    assert enhance(puslu_mavi(), P).dehaze is None


# ---------- 3. Ayarlar JSON'a yazılır, aynen geri okunur ----------

def test_ayarlar_json_gidis_donus(tmp_path):
    p = P.with_(keep_t1=0.6, red_cap_dark=1.4, gamma_mode="parlaklik")
    path = save_params(p, tmp_path / "results" / "secilen_ayarlar.json")
    q = load_params(path)
    assert q == p
    assert q.to_visual() == p.to_visual()


def test_json_daki_bilinmeyen_anahtar_yok_sayilir(tmp_path):
    path = save_params(P, tmp_path / "a.json")
    text = path.read_text(encoding="utf-8").replace("{", '{\n    "eski_bir_ayar": 3,', 1)
    path.write_text(text, encoding="utf-8")
    assert load_params(path) == P


# ---------- 4. Birleşik ölçüt: anlamsız küçük fark büyütülmez ----------

def test_min_span_kucuk_farki_kucuk_tutar():
    mod = _deney_modulu()
    base = {"psnr": 18.50, "ssim": 0.800, "uciqe": 0.350, "tutarlilik": 0.050, "yeni_kirpilma": 1.00}
    a = dict(base)
    b = dict(base, psnr=18.55)                      # yalnızca 0,05 dB fark
    sa, sb = mod.combined([a, b])
    assert sb - sa == pytest.approx(0.30 * 0.05 / mod.MIN_SPAN["psnr"], abs=1e-6)   # 0,075, 0,30 değil
    c = dict(base, psnr=20.50)                      # gerçek fark: tam pay
    sa, sc = mod.combined([a, c])
    assert sc - sa == pytest.approx(0.30, abs=1e-6)


# ---------- 5. Ana yöntemle aynı ayara düşen ablasyonlar işaretlenir ----------

def test_ayni_ayar_ablasyonu_isaretlenir():
    mod = _deney_modulu()
    notes = mod.same_as(mod.make_methods(P.with_(use_keep_mask=False)))
    assert "maskesiz" in notes and "bizim" in notes["maskesiz"]
    assert "gorsel_maskesiz" in notes and "gorsel_mod" in notes["gorsel_maskesiz"]
    temiz = mod.same_as(mod.make_methods(P))
    assert "maskesiz" not in temiz and "gorsel_maskesiz" not in temiz


def test_gorsel_ablasyonlar_var_ve_farkli():
    mod = _deney_modulu()
    m = mod.make_methods(P)
    for name in ("gorsel_sissiz", "gorsel_sabit_sis", "gorsel_eski_pus", "gorsel_fren_yok", "gorsel_maskesiz"):
        assert name in m
        assert m[name][1].params != m["gorsel_mod"][1].params


# ---------- 6. İki ayrı iyi bölge ölçütü ----------

def test_tam_iyi_bolge_renk_iyi_bolgenin_alt_kumesi():
    rng = np.random.default_rng(5)
    t = desen(seed=5)
    sol = np.stack([0.07 + 0.8 * t, 0.05 + 0.8 * t, 0.03 + 0.8 * t], -1)     # dengeli, kontrastlı
    sag = np.stack([0.05 + 0.02 * t, 0.50 + 0.1 * t, 0.60 + 0.1 * t], -1)     # mavi, soluk
    img = np.clip(np.concatenate([sol[:, :80], sag[:, 80:]], 1) + rng.normal(0, 0.003, sol.shape), 0, 1)
    img = img.astype(np.float32)
    renk = good_region_mask(img)
    tam = good_region_mask(img, full=True)
    assert renk.any() and not (tam & ~renk).any()
    out = evaluate(img, None, img)
    assert out["renk_iyi_mae"] == 0.0
    assert "tam_iyi_mae" in out


def test_ayni_sonucu_veren_ablasyon_isaretlenir():
    mod = _deney_modulu()
    base = {"group": "hepsi", "psnr": 20.0, "ssim": 0.85, "uciqe": 0.36, "yeni_kirpilma": 1.0}
    summary = [dict(base, method="bizim"), dict(base, method="son_sinirsiz", psnr=20.004),
               dict(base, method="clahesiz", psnr=21.0), dict(base, method="global", psnr=20.0)]
    notes = mod.near_same(summary)
    assert "son_sinirsiz" in notes and "clahesiz" not in notes and "global" not in notes


# ---------- 7. Kaybolmuş kanal koruması (yeşil su) ----------

def yesil_su(seed=0):
    """Göl / yosunlu su: mavi neredeyse tamamen 0, her yer yeşil ve sisli."""
    t = desen(seed=seed)
    return np.clip(np.stack([0.15 + 0.2 * t, 0.40 + 0.3 * t, 0.0 * t], -1), 0, 1).astype(np.float32)


def test_kayip_kanal_yesil_suda_tetiklenir_mavi_suda_tetiklenmez():
    from uwenhance.dehaze import lost_channel_share
    assert lost_channel_share(yesil_su()) == pytest.approx(1.0)
    assert lost_channel_share(puslu_mavi()) == 0.0      # kırmızının kaybolması normal durum


def test_yesil_suda_sonuc_sariya_kaymaz():
    """Mavi 0 iken kırmızı + yeşil = sarı. Koruma açıkken renk farkı (R-B, G-B) belirgin azalır."""
    img = yesil_su()
    acik = enhance(img, P).output.reshape(-1, 3).mean(0)
    kapali = enhance(img, P.with_(use_lost_guard=False)).output.reshape(-1, 3).mean(0)
    assert (acik[1] - acik[2]) < 0.5 * (kapali[1] - kapali[2])
    assert enhance(img, P).lost == pytest.approx(1.0)


def test_yesil_suda_pus_bos_kanala_takilmaz():
    img = yesil_su()
    _, h, _ = haze_strength(img, 0.1, 0.8, 0.1, 0.5, 0.03, 0.1, source="gb")
    assert h > 0.3


# ---------- 8. Açık su koruması ve yarı su üstü fotoğraf ----------

def test_gorsel_modda_acik_su_korumasi_acik_deneyde_kapali():
    assert Params.visual().clahe_water_cut > 0 and Params.visual().denoise_water > 0
    assert P.clahe_water_cut == 0 and P.denoise_water == 0
    assert "gorsel_su_korumasiz" in _deney_modulu().make_methods(P)


def test_acik_su_korumasi_duz_suda_kareleri_azaltir():
    """Düz mavi su + 8 px'lik hafif sıkıştırma kareleri: koruma açıkken kare kenarları daha zayıf."""
    rng = np.random.default_rng(1)
    blok = np.kron(rng.normal(0, 0.006, (15, 20)), np.ones((8, 8))).astype(np.float32)
    img = np.clip(np.stack([0.05 + 0 * blok, 0.45 + blok, 0.55 + blok], -1), 0, 1).astype(np.float32)

    def kenar(x):
        g = x @ np.array([0.299, 0.587, 0.114], np.float32)
        d = np.abs(np.diff(g, axis=1)).mean(0)
        return d[7::8].mean() - np.median(d)

    v = Params.visual()
    acik = enhance(img, v).output
    kapali = enhance(img, v.with_(clahe_water_cut=0.0, denoise_water=0.0)).output
    assert kenar(acik) < kenar(kapali)


def test_yari_su_ustu_fotografta_ust_kisim_aynen_kalir():
    from uwenhance import enhance_split
    t = desen(seed=4)
    gok = np.stack([0.55 + 0.1 * t, 0.65 + 0.1 * t, 0.85 + 0.05 * t], -1)[:60]      # gökyüzü
    su = np.stack([0.02 + 0.03 * t, 0.35 + 0.3 * t, 0.45 + 0.3 * t], -1)[60:]       # mavi su altı
    img = np.clip(np.concatenate([gok, su], 0), 0, 1).astype(np.float32)
    res = enhance_split(img, Params.visual(), 0.5, soft=0.05)
    assert res.output.shape == img.shape
    assert np.abs(res.output[:50] - img[:50]).max() < 1e-6          # çizginin üstü dokunulmadı
    assert np.abs(res.output[80:] - img[80:]).mean() > 0.02          # altı düzeltildi
    assert res.top == 54


def yari_su_ustu(egri=0.0, seed=6):
    """Üstte gökyüzü + kahverengi dağ, altta yeşil-mavi su; yüzey hafif eğri olabilir (egri)."""
    h, w = 160, 240
    t = desen(h, w, seed=seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yuzey = 0.4 * h + egri * h * ((xx / w - 0.5) ** 2) * 4
    gok = np.stack([0.55 + 0.1 * t, 0.68 + 0.1 * t, 0.88 + 0.05 * t], -1)
    dag = np.stack([0.45 + 0.2 * t, 0.38 + 0.2 * t, 0.28 + 0.15 * t], -1)
    su = np.stack([0.03 + 0.04 * t, 0.42 + 0.25 * t, 0.40 + 0.25 * t], -1)
    ust = np.where((yy < 0.25 * h)[..., None], gok, dag)
    img = np.where((yy < yuzey)[..., None], ust, su)
    return np.clip(img, 0, 1).astype(np.float32), float(yuzey[0, 0] / h), float(yuzey[0, w // 2] / h)


def test_su_yuzeyi_kendiliginden_bulunur_duz_ve_egri():
    from uwenhance.waterline import detect_waterline
    for egri in (0.0, 0.15):
        img, kenar, orta = yari_su_ustu(egri)
        line, info = detect_waterline(img)
        assert line is not None, info
        assert abs(line[0] - kenar) < 0.04 and abs(line[len(line) // 2] - orta) < 0.04


def test_tamamen_su_alti_fotografta_yuzey_bulunmaz():
    from uwenhance.waterline import detect_waterline
    assert detect_waterline(puslu_mavi())[0] is None
    t = desen(seed=9)                       # üstü açık, altı koyu mavi (derinlik), sınır yok
    yy = np.linspace(0, 1, t.shape[0])[:, None]
    img = np.stack([0.05 + 0.05 * t, 0.5 - 0.2 * yy + 0.1 * t, 0.7 - 0.2 * yy + 0.1 * t], -1)
    assert detect_waterline(np.clip(img, 0, 1).astype(np.float32))[0] is None


def test_otomatik_modda_gokyuzu_ve_dag_aynen_kalir():
    from uwenhance import enhance_auto
    img, kenar, _ = yari_su_ustu()
    res, found = enhance_auto(img, Params.visual())
    assert found == pytest.approx(kenar, abs=0.04)
    ust = int((kenar - 0.06) * img.shape[0])
    assert np.abs(res.output[:ust] - img[:ust]).max() < 1e-6
    alt = int((kenar + 0.08) * img.shape[0])
    assert np.abs(res.output[alt:] - img[alt:]).mean() > 0.02
