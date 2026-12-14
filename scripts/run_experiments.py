"""Deney betiği: subset.txt'deki fotoğrafları birkaç yöntemle çalıştırır ve puan tablosu çıkarır.

Kullanım (repo klasöründe, sanal ortam açıkken):
    python scripts/run_experiments.py                  # 40 fotoğraf, bütün yöntemler
    python scripts/run_experiments.py --limit 3        # hızlı deneme: ilk 3 fotoğraf
    python scripts/run_experiments.py --save-images    # sonuç görüntülerini de kaydet
    python scripts/run_experiments.py --no-tune        # ayar seçimini atla, config.py'dekini kullan
    python scripts/run_experiments.py --olcut psnr     # ayar seçiminde yalnızca PSNR'a bak (eski yol)

Ayar seçimi (YALNIZCA 6 ayar fotoğrafıyla, sırayla; her aşama bir öncekinin seçimini kullanır):
    1. harmanlama eşikleri (blend_s0, blend_s1)
    2. dinamik kırmızı sınırı ("sabit" de bir aday)
    3. doğal renk koruma eşikleri ("kapalı" da bir aday)
    4. adaptif CLAHE (CLAHE şiddeti, en büyük miktar a_max)
    5. iyi bölge koruma maskesi ("kapalı" da bir aday)
    6. gamma yolu (her kanala ayrı / parlaklık üzerinden)
Seçim ölçütü (varsayılan "birlesik"): adaylar her ölçüt için 0-1 arasına yerleştirilir
(en kötü aday 0, en iyi aday 1), sonra ağırlıklı toplanır:
    PSNR %30 + SSIM %30 + UCIQE %15 + bölgesel tutarlılık %10 + yeni kırpılma %15
Tutarlılık ve yeni kırpılmada KÜÇÜK değer iyidir. Eşitlikte PSNR'ı yüksek olan seçilir.
Yalnızca PSNR'a bakmak, referansa sayıca yakın ama soluk sonuçları seçtirebiliyordu.
Anlamsız küçük farklar büyütülmesin diye her ölçütün "anlamlı en küçük farkı" vardır (MIN_SPAN):
örneğin iki adayın PSNR'ı 18,5000 ve 18,5001 ise fark 0,20 dB'nin çok altında kaldığı için
ikisi de neredeyse aynı puanı alır (eskiden biri 0, öbürü 1 alıyordu).
Seçilen ayarlar results/secilen_ayarlar.json dosyasına da yazılır; web sitesi ve enhance_one.py
bu dosyayı okuyarak AYNI ayarlarla çalışır.

Yöntemler (iki aile):
  Karşılaştırma: renk düzeltmesi × CLAHE türü, her şey eşit koşulda
      girdi              hiç işlem yok
      global             global renk  + her yere aynı CLAHE (klasik gri dünya)
      global_adaptif     global renk  + adaptif CLAHE
      bolgesel_sabit     bölgesel renk (harmanlamasız) + her yere aynı CLAHE
      bolgesel_adaptif   bölgesel renk (harmanlamasız) + adaptif CLAHE
      bizim              tam yöntem: harmanlanmış renk + adaptif CLAHE + koruma maskesi + ...
      gorsel_mod         web sitesinde gösterilen yöntem (bizim + sis giderme + kırmızı freni)
  Ablasyon: "bizim"den tek bir parça çıkarılır (o parçanın katkısı = bizim - ablasyon)
      harmansiz, agirliksiz, yumusatmasiz, clahesiz (YALNIZCA CLAHE kapalı), sabit_clahe,
      sabit_kirmizi, son_sinirsiz, korumasiz, maskesiz, sabit_keskin, diger_gamma
  Görsel mod ablasyonu: "gorsel_mod"dan tek parça çıkarılır
      gorsel_sissiz (sis giderme yok), gorsel_sabit_sis (her fotoğrafa 0,4), gorsel_eski_pus
      (pus tahmini eski yoldan: kırmızı dahil), gorsel_fren_yok (kırmızı taşma freni yok),
      gorsel_maskesiz (koruma maskesi yok), gorsel_su_korumasiz (açık suda CLAHE azaltma ve
      yumuşatma yok), gorsel_telafisiz (kırmızı kanal telafisi yok), gorsel_keskin_025 (eski
      keskinleştirme 0,25)
  Ayar seçimi bir özelliği zaten kapattıysa (ör. maske "kapalı" seçildi) o özelliğin ablasyonu
  ana yöntemle AYNI ayara düşer. Bu satırlar özet tablosunda "not" sütununda işaretlenir:
  aradaki farkın sıfır çıkması özelliğin işe yaramadığını göstermez, özellik zaten kullanılmıyordur.
  Ayarı farklı olduğu hâlde puanları ana yöntemle neredeyse aynı çıkan ablasyonlar da işaretlenir
  (ör. β ≈ 0 iken son_sinirsiz): özellik bu fotoğraflarda etkisiz kalmıştır.

Çıktılar (results/ klasörü):
    scores_per_image.csv   her fotoğraf × her yöntem: PSNR, SSIM, UCIQE, tutarlılık, kırpılma,
                           yeni kırpılma, iyi bölge değişimi, β (yalnızca β'sı olan yöntemlerde)
    summary.csv            yöntem × grup (A, B, C, hepsi) ortalamaları; n_renk_iyi / n_tam_iyi = iyi bölge
                           ölçütünün kaç fotoğraftan hesaplandığı (iyi bölgesi olmayan fotoğraf sayılmaz)
    secilen_ayarlar.json   seçilen ayarların tamamı (web sitesi bunu okur)
    secilen_ayarlar.txt    seçilen ayarlar ve her aşamadaki aday puanları
    images/<yöntem>/...    --save-images verilirse sonuç görüntüleri

Ayar fotoğrafları ("tune:" ile başlayanlar) özet tabloya katılmaz; yalnızca ayrıntılı
tabloda "tune" sütunu 1 olarak görünür. Böylece ayar yaptığımız fotoğraflarla
kendimizi sınamamış oluruz.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from uwenhance import Params, enhance, read_image, save_image, save_params  # noqa: E402
from uwenhance.baselines import global_gray_world  # noqa: E402
from uwenhance.metrics import evaluate  # noqa: E402

P = Params()

# Denenecek adaylar. Seçim YALNIZCA ayar ("tune:") fotoğraflarıyla yapılır; test fotoğraflarına hiç bakılmaz.
BLEND_CANDIDATES = [(0.05, 0.20), (0.10, 0.25), (0.15, 0.30), (0.20, 0.35), (0.25, 0.40), (0.30, 0.50)]
RED_CANDIDATES = [None, (1.2, 1.8), (1.4, 1.8), (1.4, 2.0), (1.6, 2.0), (1.4, 2.2)]   # None = sabit 1,8
PROTECT_CANDIDATES = [None, (0.04, 0.12), (0.06, 0.18), (0.10, 0.25)]                 # None = kapalı
CLAHE_CANDIDATES = [(1.0, 0.4), (1.0, 0.6), (1.0, 0.8), (1.0, 1.0), (1.5, 0.8), (2.0, 0.6), (2.0, 0.8)]  # (clip, a_max)
KEEP_CANDIDATES = [None, 0.10, 0.25, 0.40, 0.60, 0.80]                                 # None = maske kapalı
GAMMA_CANDIDATES = ["kanal", "parlaklik"]

# Birleşik seçim ölçütünün ağırlıkları. Eksi işaret: küçük değer iyidir.
WEIGHTS = {"psnr": 0.30, "ssim": 0.30, "uciqe": 0.15, "tutarlilik": -0.10, "yeni_kirpilma": -0.15}
# Her ölçütün "anlamlı en küçük farkı": adaylar arasındaki fark bundan küçükse puan farkı da küçük kalır.
MIN_SPAN = {"psnr": 0.20, "ssim": 0.005, "uciqe": 0.005, "tutarlilik": 0.005, "yeni_kirpilma": 0.50}
METRIC_KEYS = ["psnr", "ssim", "uciqe", "tutarlilik", "kirpilma", "yeni_kirpilma", "renk_iyi_mae", "tam_iyi_mae"]


def ours(p: Params):
    """Bizim yöntemin bir ayarı: (sonuç, β) döndüren fonksiyon. Ayarlar fonksiyona iliştirilir
    (run.params), böylece aynı ayara düşen yöntemler sonradan bulunabilir."""
    def run(img):
        res = enhance(img, p)
        return res.output, res.beta
    run.params = p
    return run


def no_beta(fn):
    """β kavramı olmayan yöntemler: (sonuç, None)."""
    return lambda img: (fn(img), None)


def make_methods(p: Params) -> dict:
    """Her yöntem: ad → (açıklama, görüntüyü alıp (sonuç, β) döndüren fonksiyon)."""
    fair = dict(use_keep_mask=False, use_adaptive_sharpen=False)   # karşılaştırmada yalnızca renk × CLAHE değişsin
    other_gamma = "parlaklik" if p.gamma_mode == "kanal" else "kanal"
    v = p.to_visual()
    return {
        # --- karşılaştırma (renk düzeltmesi × CLAHE türü) ---
        "girdi":            ("Hiç işlem yok (ham fotoğraf)",                 no_beta(lambda img: img)),
        "global":           ("Global renk + her yere aynı CLAHE (klasik)",   no_beta(lambda img: global_gray_world(img, p))),
        "global_adaptif":   ("Global renk + adaptif CLAHE",                  ours(p.with_(force_global=True, **fair))),
        "bolgesel_sabit":   ("Bölgesel renk + her yere aynı CLAHE",
                             ours(p.with_(use_global_blend=False, use_adaptive_clahe=False, **fair))),
        "bolgesel_adaptif": ("Bölgesel renk + adaptif CLAHE",                ours(p.with_(use_global_blend=False, **fair))),
        "bizim":            ("Tam yöntem (seçilen ayarlarla)",              ours(p)),
        "gorsel_mod":       ("Web sitesindeki görsel mod",                   ours(v)),
        # --- ablasyon: bizim yöntemden tek parça çıkarılır ---
        "harmansiz":     ("Global harmanlama yok",                 ours(p.with_(use_global_blend=False))),
        "agirliksiz":    ("İyi bölgeleri de düzeltir (w = 1)",     ours(p.with_(use_weight=False))),
        "yumusatmasiz":  ("Kareler arası yumuşatma yok",           ours(p.with_(use_smoothing=False))),
        "clahesiz":      ("Yalnızca CLAHE yok (keskinleştirme var)", ours(p.with_(use_clahe=False))),
        "sabit_clahe":   ("Her yere aynı CLAHE",                   ours(p.with_(use_adaptive_clahe=False))),
        "sabit_kirmizi": ("Kırmızıya sabit sınır",                 ours(p.with_(use_dynamic_red=False))),
        "son_sinirsiz":  ("Kırmızı sınırı haritada yeniden uygulanmaz", ours(p.with_(use_final_red_cap=False))),
        "korumasiz":     ("Doğal renk koruma yok",                 ours(p.with_(use_color_protect=False))),
        "maskesiz":      ("İyi bölge koruma maskesi yok",          ours(p.with_(use_keep_mask=False))),
        "sabit_keskin":  ("Her yere aynı keskinleştirme",          ours(p.with_(use_adaptive_sharpen=False))),
        "diger_gamma":   (f"Gamma '{other_gamma}' yolundan",       ours(p.with_(gamma_mode=other_gamma))),
        # --- görsel mod ablasyonu: gorsel_mod'dan tek parça çıkarılır ---
        "gorsel_sissiz":    ("Görsel mod, sis giderme yok",
                             ours(v.with_(dehaze_adaptive=False, dehaze_strength=0.0, dehaze_need_link=0.0))),
        "gorsel_sabit_sis": ("Görsel mod, her fotoğrafa sabit 0,4 sis giderme",
                             ours(v.with_(dehaze_adaptive=False, dehaze_strength=0.4, dehaze_need_link=0.0))),
        "gorsel_eski_pus":  ("Görsel mod, pus tahmini eski yoldan (kırmızı dahil)",
                             ours(v.with_(haze_source="rgb", haze_contrast_cut=0.0, dehaze_need_link=0.0))),
        "gorsel_fren_yok":  ("Görsel mod, kırmızı taşma freni yok", ours(v.with_(use_red_guard=False))),
        "gorsel_maskesiz":  ("Görsel mod, koruma maskesi yok",     ours(v.with_(use_keep_mask=False))),
        "gorsel_su_korumasiz": ("Görsel mod, açık su koruması yok (CLAHE + yumuşatma)",
                                ours(v.with_(clahe_water_cut=0.0, denoise_water=0.0))),
        "gorsel_telafisiz": ("Görsel mod, kırmızı kanal telafisi yok", ours(v.with_(use_red_comp=False))),
        "gorsel_keskin_025": ("Görsel mod, eski keskinlik 0,25",      ours(v.with_(sharpen_amount=0.25))),
    }


def same_as(methods: dict) -> dict[str, str]:
    """Ana yöntemle (bizim / gorsel_mod) birebir aynı ayara düşen ablasyonlar: yöntem → not."""
    params = {m: getattr(fn, "params", None) for m, (_, fn) in methods.items()}
    notes = {}
    for m, prm in params.items():
        if prm is None or m in ("bizim", "gorsel_mod"):
            continue
        for main in ("bizim", "gorsel_mod"):
            if prm == params.get(main):
                notes[m] = f"{main} ile aynı ayar (özellik zaten kapalı seçildi)"
    return notes


METHODS = make_methods(P)


def read_subset(path: Path) -> list[dict]:
    """subset.txt'yi okur. Her satır → {'name', 'tune', 'group'}.

    Satır biçimi:  [tune:]dosya_adi.png   # A: açıklama
    Grup harfi, '#' işaretinden sonraki ilk harftir (A, B veya C); yoksa '?'.
    """
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, _, note = line.partition("#")
        name = name.strip()
        tune = name.startswith("tune:")
        if tune:
            name = name[len("tune:"):]
        note = note.strip()
        group = note[0].upper() if note[:1].upper() in {"A", "B", "C"} else "?"
        items.append({"name": name, "tune": tune, "group": group})
    return items


def load_pair(raw_dir: Path, ref_dir: Path, name: str) -> tuple[np.ndarray, np.ndarray | None]:
    """Ham fotoğrafı ve (varsa) referansını aynı boyutta okur."""
    img = read_image(raw_dir / name, P.max_side)
    ref_path = ref_dir / name
    if not ref_path.exists():
        return img, None
    ref = read_image(ref_path, P.max_side)
    if ref.shape != img.shape:  # boyut tutmazsa referansı girdinin boyutuna getir
        ref = cv2.resize(ref, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
    return img, ref


def mean_of(rows: list[dict], key: str):
    vals = [r[key] for r in rows if r.get(key, "") != "" and np.isfinite(r[key])]
    return round(float(np.mean(vals)), 4) if vals else ""


def summarize(rows: list[dict]) -> list[dict]:
    """Yöntem × grup ortalamaları (ayar fotoğrafları hariç)."""
    test = [r for r in rows if not r["tune"]]
    notes = same_as(METHODS)
    out = []
    for method in METHODS:
        for group in ["A", "B", "C", "hepsi"]:
            sel = [r for r in test if r["method"] == method and (group == "hepsi" or r["group"] == group)]
            if not sel:
                continue
            row = {"method": method, "group": group, "n": len(sel)}
            for key in METRIC_KEYS + ["beta"]:
                row[key] = mean_of(sel, key)
            row["n_renk_iyi"] = sum(1 for r in sel if r["renk_iyi_mae"] != "")
            row["n_tam_iyi"] = sum(1 for r in sel if r["tam_iyi_mae"] != "")
            row["not"] = notes.get(method, "")
            out.append(row)
    for method, note in near_same(out).items():
        for row in out:
            if row["method"] == method and not row["not"]:
                row["not"] = note
    return out


NOT_ABLATION = {"girdi", "global", "global_adaptif", "bolgesel_sabit", "bolgesel_adaptif", "bizim", "gorsel_mod"}
NEAR_TOL = {"psnr": 0.01, "ssim": 0.0005, "uciqe": 0.0005, "yeni_kirpilma": 0.01}


def near_same(summary: list[dict]) -> dict[str, str]:
    """Ayarı farklı olsa da sonuçları ana yöntemle neredeyse aynı çıkan ablasyonlar: yöntem → not.

    Örnek: β ≈ 0 olan fotoğraflarda "son_sinirsiz" (kırmızı sınırı haritada tekrar uygulanmaz)
    bizim ile aynı sonucu verir, çünkü sınırın etkisi zaten globale harmanlanmıştır.
    Bu bir hata değildir; raporda "bu fotoğraflarda etkisiz kaldı" diye yazılmalıdır.
    """
    hepsi = {r["method"]: r for r in summary if r["group"] == "hepsi"}
    notes = {}
    for m, r in hepsi.items():
        if m in NOT_ABLATION:
            continue
        main = "gorsel_mod" if m.startswith("gorsel_") else "bizim"
        ref = hepsi.get(main)
        if ref is None:
            continue
        diffs = [abs(r[k] - ref[k]) <= tol for k, tol in NEAR_TOL.items() if r[k] != "" and ref[k] != ""]
        if diffs and all(diffs):
            notes[m] = f"sonuçlar {main} ile neredeyse aynı (bu fotoğraflarda özellik etkisiz kaldı)"
    return notes


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _fmt(v, d: int) -> str:
    return f"{v:.{d}f}" if v != "" else "-"


def print_table(summary: list[dict]) -> None:
    """Konsola: önce bütün yöntemlerin 'hepsi' satırı, sonra ana yöntemlerin grup grup sonuçları."""
    head = (f"{'yöntem':<17}{'grup':<6}{'n':>3}{'PSNR':>8}{'SSIM':>7}{'UCIQE':>7}{'tutarl':>8}{'yeniKrp':>8}"
            f"{'renkİyi(n)':>12}{'tamİyi(n)':>12}{'β':>6}")
    def _iyi(r, key, nkey):
        return f"{_fmt(r[key], 2)}({r[nkey]})"

    def line(r):
        return (f"{r['method']:<17}{r['group']:<6}{r['n']:>3}{_fmt(r['psnr'], 2):>8}{_fmt(r['ssim'], 3):>7}"
                f"{_fmt(r['uciqe'], 3):>7}{_fmt(r['tutarlilik'], 3):>8}{_fmt(r['yeni_kirpilma'], 2):>8}"
                f"{_iyi(r, 'renk_iyi_mae', 'n_renk_iyi'):>12}{_iyi(r, 'tam_iyi_mae', 'n_tam_iyi'):>12}"
                f"{_fmt(r['beta'], 2):>6}" + ("  *" if r["not"] else ""))

    print("\nBÜTÜN YÖNTEMLER (test fotoğraflarının hepsi)\n" + head + "\n" + "-" * len(head))
    for r in summary:
        if r["group"] == "hepsi":
            print(line(r))
    print("\nANA YÖNTEMLER, GRUP GRUP\n" + head + "\n" + "-" * len(head))
    for r in summary:
        if r["method"] in {"girdi", "global", "bizim", "gorsel_mod"} and r["group"] != "hepsi":
            print(line(r))
    flagged = sorted({(r["method"], r["not"]) for r in summary if r["not"]})
    if flagged:
        print("\n* Ana yöntemle aynı ayara düşen ya da aynı sonucu veren ablasyonlar:")
        for m, note in flagged:
            print(f"  {m}: {note}")


def load_tune_pairs(items: list[dict], raw_dir: Path, ref_dir: Path) -> list[tuple]:
    """Yalnızca ayar ("tune:") fotoğraflarını ve referanslarını okur."""
    pairs = []
    for it in items:
        if it["tune"] and (raw_dir / it["name"]).exists():
            img, ref = load_pair(raw_dir, ref_dir, it["name"])
            if ref is not None:
                pairs.append((img, ref))
    return pairs


def combined(table: list[dict]) -> list[float]:
    """Adayların birleşik puanı (0-1). Her ölçüt adaylar arasında 0-1'e yerleştirilir, sonra ağırlıklı toplanır.

    Örnek: 3 adayın PSNR'ı 18, 19, 20 ise PSNR payları 0, 0,5, 1 olur. Fark MIN_SPAN'dan küçükse
    (ör. 18,50 ve 18,55; PSNR için 0,20) paylar 0 ve 0,25 olur: küçük fark küçük etki yapar.
    """
    total = np.zeros(len(table))
    for key, weight in WEIGHTS.items():
        vals = np.array([t[key] for t in table], dtype=float)
        span = max(vals.max() - vals.min(), MIN_SPAN[key])   # anlamsız küçük fark büyütülmez
        norm = (vals - vals.min()) / span
        total += abs(weight) * (norm if weight > 0 else 1.0 - norm)
    return list(total)


def tune_stage(title: str, candidates: list[tuple[str, Params]], pairs: list[tuple],
               log: list[str], criterion: str) -> Params:
    """Adaylardan ayar fotoğraflarında en iyisini seçer (birleşik ölçüt ya da yalnızca PSNR)."""
    table = []
    for label, cand in candidates:
        scores = [evaluate(enhance(img, cand).output, ref, img) for img, ref in pairs]
        table.append({k: float(np.mean([s[k] for s in scores])) for k in WEIGHTS})
    totals = combined(table)
    if criterion == "psnr":
        keys = [(round(t["psnr"], 4), round(t["ssim"], 4)) for t in table]
    else:
        keys = [(round(c, 4), round(t["psnr"], 4)) for c, t in zip(totals, table)]
    best = max(range(len(keys)), key=lambda i: keys[i])
    log.append(f"\n{title}")
    for i, ((label, _), t, c) in enumerate(zip(candidates, table, totals)):
        mark = " ←" if i == best else ""
        log.append(f"  {label:<36} PSNR {t['psnr']:.2f}  SSIM {t['ssim']:.3f}  UCIQE {t['uciqe']:.3f}  "
                   f"tutarl {t['tutarlilik']:.3f}  yeniKrp {t['yeni_kirpilma']:.2f}  birleşik {c:.3f}{mark}")
    log.append(f"  → seçilen: {candidates[best][0]}")
    print("\n".join(log[-(len(candidates) + 2):]))
    return candidates[best][1]


def tune_all(items: list[dict], raw_dir: Path, ref_dir: Path, p: Params, log: list[str],
             criterion: str) -> Params:
    """Altı aşamalı ayar seçimi; YALNIZCA ayar fotoğraflarıyla (test fotoğraflarına bakmadan)."""
    pairs = load_tune_pairs(items, raw_dir, ref_dir)
    if not pairs:
        log.append("Ayar fotoğraflarının referansı yok; config.py'deki ayarlar kullanılıyor.")
        print(log[-1])
        return p
    log.append(f"Ayarlar {len(pairs)} ayar fotoğrafıyla seçiliyor (test fotoğrafları kullanılmıyor). "
               f"Ölçüt: {'yalnızca PSNR' if criterion == 'psnr' else 'birleşik'}.")
    print(log[-1])

    p = tune_stage("1) Harmanlama eşikleri", [
        (f"s0={s0:.2f} s1={s1:.2f}", p.with_(blend_s0=s0, blend_s1=s1)) for s0, s1 in BLEND_CANDIDATES
    ], pairs, log, criterion)

    p = tune_stage("2) Kırmızı kazanç sınırı", [
        ("sabit (1,8)" if c is None else f"dinamik: karanlık {c[0]} / aydınlık {c[1]}",
         p.with_(use_dynamic_red=False) if c is None
         else p.with_(use_dynamic_red=True, red_cap_dark=c[0], red_cap_bright=c[1]))
        for c in RED_CANDIDATES
    ], pairs, log, criterion)

    p = tune_stage("3) Doğal renk koruma", [
        ("kapalı" if c is None else f"açık: d0={c[0]} d1={c[1]}",
         p.with_(use_color_protect=False) if c is None
         else p.with_(use_color_protect=True, protect_d0=c[0], protect_d1=c[1]))
        for c in PROTECT_CANDIDATES
    ], pairs, log, criterion)

    p = tune_stage("4) Adaptif CLAHE", [
        (f"CLAHE şiddeti {clip} / en büyük miktar {amax}", p.with_(clahe_clip=clip, clahe_amount_max=amax))
        for clip, amax in CLAHE_CANDIDATES
    ], pairs, log, criterion)

    p = tune_stage("5) İyi bölge koruma maskesi", [
        ("kapalı" if c is None else f"açık: keep_t1={c}",
         p.with_(use_keep_mask=False) if c is None else p.with_(use_keep_mask=True, keep_t1=c))
        for c in KEEP_CANDIDATES
    ], pairs, log, criterion)

    p = tune_stage("6) Gamma yolu", [
        ("her kanala ayrı" if g == "kanal" else "parlaklık üzerinden", p.with_(gamma_mode=g))
        for g in GAMMA_CANDIDATES
    ], pairs, log, criterion)
    return p


def describe(p: Params) -> list[str]:
    """Seçilen ayarların okunur özeti (rapora da girer)."""
    return [
        f"blend_s0={p.blend_s0}, blend_s1={p.blend_s1}",
        "kırmızı sınırı: " + (f"dinamik (karanlık {p.red_cap_dark}, aydınlık {p.red_cap_bright})"
                              if p.use_dynamic_red else f"sabit ({p.red_gain_range[1]})"),
        "doğal renk koruma: " + (f"açık (d0={p.protect_d0}, d1={p.protect_d1})"
                                 if p.use_color_protect else "kapalı"),
        f"CLAHE: şiddet {p.clahe_clip}, " + (f"adaptif, en büyük miktar {p.clahe_amount_max}"
                                            if p.use_adaptive_clahe else "her yere aynı"),
        "iyi bölge koruma maskesi: " + (f"açık (keep_t1={p.keep_t1})" if p.use_keep_mask else "kapalı"),
        "gamma: " + ("her kanala ayrı" if p.gamma_mode == "kanal" else "parlaklık üzerinden"),
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description="Deneyleri çalıştırıp puan tablosu çıkarır.")
    ap.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--ref", type=Path, default=ROOT / "data" / "reference")
    ap.add_argument("--subset", type=Path, default=ROOT / "data" / "subset.txt")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--limit", type=int, default=0, help="Yalnızca ilk N fotoğraf (hızlı deneme)")
    ap.add_argument("--save-images", action="store_true", help="Sonuç görüntülerini de kaydet")
    ap.add_argument("--no-tune", action="store_true", help="Ayar seçimi yapma, config.py'dekini kullan")
    ap.add_argument("--olcut", choices=["birlesik", "psnr"], default="birlesik",
                    help="Ayar seçim ölçütü: birlesik (varsayılan) ya da yalnızca psnr")
    args = ap.parse_args()

    items = read_subset(args.subset)
    if args.limit:
        items = items[:args.limit]
    global METHODS
    log: list[str] = []
    p = P if args.no_tune else tune_all(read_subset(args.subset), args.raw, args.ref, P, log, args.olcut)
    METHODS = make_methods(p)
    print(f"{len(items)} fotoğraf, {len(METHODS)} yöntem.")

    rows, missing = [], []
    start = time.time()
    for k, it in enumerate(items, 1):
        if not (args.raw / it["name"]).exists():
            missing.append(it["name"])
            continue
        img, ref = load_pair(args.raw, args.ref, it["name"])
        print(f"[{k}/{len(items)}] {it['name']} (grup {it['group']}{', ayar' if it['tune'] else ''})")
        for method, (_, fn) in METHODS.items():
            out, beta = fn(img)                                   # her yöntem KENDİ β'sını verir
            s = evaluate(out, ref, img)
            row = {"image": it["name"], "group": it["group"], "tune": int(it["tune"]), "method": method,
                   "beta": "" if beta is None else round(beta, 3)}
            for key in METRIC_KEYS:
                row[key] = round(s[key], 4) if key in s and np.isfinite(s[key]) else ""
            rows.append(row)
            if args.save_images:
                save_image(out, args.out / "images" / method / it["name"])

    if missing:
        print(f"\nUYARI: {len(missing)} fotoğraf bulunamadı: {', '.join(missing)}")
    if not rows:
        print("Hiç fotoğraf işlenmedi; --raw klasörünü kontrol edin.")
        return

    write_csv(args.out / "scores_per_image.csv", rows)
    summary = summarize(rows)
    if summary:
        write_csv(args.out / "summary.csv", summary)
        print_table(summary)
    save_params(p, args.out / "secilen_ayarlar.json")
    chosen = describe(p)
    print("\nKullanılan ayarlar:")
    for line in chosen:
        print("  " + line)
    (args.out / "secilen_ayarlar.txt").write_text(
        "Seçilen ayarlar\n" + "\n".join("  " + c for c in chosen) + "\n\nAyar seçimi ayrıntısı\n"
        + "\n".join(log) + "\n", encoding="utf-8")
    print(f"Bitti ({time.time() - start:.0f} sn). Tablolar: {args.out}")
    print(f"Seçilen ayarlar web sitesi için kaydedildi: {args.out / 'secilen_ayarlar.json'}")
    print("Yöntemler:")
    for m, (desc, _) in METHODS.items():
        print(f"  {m:<17}{desc}")


if __name__ == "__main__":
    main()
