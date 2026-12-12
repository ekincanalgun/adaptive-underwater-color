"""Deney betiği: subset.txt'deki fotoğrafları birkaç yöntemle çalıştırır ve puan tablosu çıkarır.

Kullanım (repo klasöründe, sanal ortam açıkken):
    python scripts/run_experiments.py                  # 40 fotoğraf, bütün yöntemler
    python scripts/run_experiments.py --limit 3        # hızlı deneme: ilk 3 fotoğraf
    python scripts/run_experiments.py --save-images    # sonuç görüntülerini de kaydet
    python scripts/run_experiments.py --no-tune        # ayar seçimini atla, config.py'dekini kullan

Ayar seçimi (YALNIZCA 6 ayar fotoğrafıyla, sırayla, her aşamada en iyi PSNR):
    1. harmanlama eşikleri (blend_s0, blend_s1)
    2. dinamik kırmızı sınırı (karanlık / aydınlık bölge sınırı; "sabit" de bir aday)
    3. doğal renk koruma eşikleri ("kapalı" da bir aday)
    4. adaptif CLAHE (CLAHE şiddeti, en büyük miktar a_max)
Her aşama bir öncekinin seçimini kullanır (merdiven gibi, basamak basamak).
Sonra bütün fotoğraflar seçilen ayarlarla çalıştırılır; seçimler results/secilen_ayarlar.txt'ye yazılır.

Çıktılar (results/ klasörü):
    scores_per_image.csv   her fotoğraf × her yöntem için PSNR, SSIM, UCIQE
    summary.csv            yöntem × grup (A, B, C, hepsi) ortalamaları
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

from uwenhance import Params, enhance, read_image, save_image  # noqa: E402
from uwenhance.baselines import global_gray_world  # noqa: E402
from uwenhance.metrics import evaluate  # noqa: E402

P = Params()

# Denenecek adaylar. Seçim YALNIZCA ayar ("tune:") fotoğraflarının PSNR ortalamasına göre
# yapılır (eşitlikte SSIM). Test fotoğraflarına hiç bakılmaz.
BLEND_CANDIDATES = [(0.05, 0.20), (0.10, 0.25), (0.15, 0.30), (0.20, 0.35), (0.25, 0.40), (0.30, 0.50)]
RED_CANDIDATES = [None, (1.2, 1.8), (1.4, 1.8), (1.4, 2.0), (1.6, 2.0), (1.4, 2.2)]   # None = sabit 1,8
PROTECT_CANDIDATES = [None, (0.04, 0.12), (0.06, 0.18), (0.10, 0.25)]                 # None = kapalı
CLAHE_CANDIDATES = [(1.0, 0.4), (1.0, 0.6), (1.0, 0.8), (1.0, 1.0), (1.5, 0.8), (2.0, 0.6), (2.0, 0.8)]  # (clip, a_max)


def make_methods(p: Params) -> dict:
    """Her yöntem: ad → (açıklama, görüntüyü alıp sonucu döndüren fonksiyon)."""
    return {
        "girdi":        ("Hiç işlem yok (ham fotoğraf)",              lambda img: img),
        "global":       ("Tüm fotoğrafa tek ayar (gri dünya+CLAHE)",  lambda img: global_gray_world(img, p)),
        "bizim":        ("Bizim yöntem, her şey açık",                lambda img: enhance(img, p).output),
        "harmansiz":    ("Bizim yöntem, global harmanlama yok",       lambda img: enhance(img, p.with_(use_global_blend=False)).output),
        "agirliksiz":   ("Bizim yöntem, iyi bölgeleri de düzeltir",   lambda img: enhance(img, p.with_(use_weight=False)).output),
        "yumusatmasiz": ("Bizim yöntem, kareler arası yumuşatma yok", lambda img: enhance(img, p.with_(use_smoothing=False)).output),
        "clahesiz":     ("Bizim yöntem, son rötuş (CLAHE) yok",       lambda img: enhance(img, p.with_(use_postprocess=False)).output),
        "sabit_kirmizi": ("Bizim yöntem, kırmızıya sabit sınır",      lambda img: enhance(img, p.with_(use_dynamic_red=False)).output),
        "korumasiz":    ("Bizim yöntem, doğal renk koruma yok",       lambda img: enhance(img, p.with_(use_color_protect=False)).output),
        "sabit_clahe":  ("Bizim yöntem, her yere aynı CLAHE",         lambda img: enhance(img, p.with_(use_adaptive_clahe=False)).output),
    }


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


def summarize(rows: list[dict]) -> list[dict]:
    """Yöntem × grup ortalamaları (ayar fotoğrafları hariç)."""
    test = [r for r in rows if not r["tune"]]
    out = []
    for method in METHODS:
        for group in ["A", "B", "C", "hepsi"]:
            sel = [r for r in test if r["method"] == method and (group == "hepsi" or r["group"] == group)]
            if not sel:
                continue
            row = {"method": method, "group": group, "n": len(sel)}
            for key in ["psnr", "ssim", "uciqe"]:
                vals = [r[key] for r in sel if r[key] != "" and np.isfinite(r[key])]
                row[key] = round(float(np.mean(vals)), 4) if vals else ""
            out.append(row)
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def print_table(summary: list[dict]) -> None:
    print(f"\n{'yöntem':<15}{'grup':<7}{'n':>3}{'PSNR':>9}{'SSIM':>8}{'UCIQE':>8}")
    print("-" * 50)
    for r in summary:
        fmt = lambda v, d: f"{v:.{d}f}" if v != "" else "-"
        print(f"{r['method']:<15}{r['group']:<7}{r['n']:>3}{fmt(r['psnr'], 2):>9}"
              f"{fmt(r['ssim'], 3):>8}{fmt(r['uciqe'], 3):>8}")


def load_tune_pairs(items: list[dict], raw_dir: Path, ref_dir: Path) -> list[tuple]:
    """Yalnızca ayar ("tune:") fotoğraflarını ve referanslarını okur."""
    pairs = []
    for it in items:
        if it["tune"] and (raw_dir / it["name"]).exists():
            img, ref = load_pair(raw_dir, ref_dir, it["name"])
            if ref is not None:
                pairs.append((img, ref))
    return pairs


def tune_stage(title: str, candidates: list[tuple[str, Params]], pairs: list[tuple],
               log: list[str]) -> Params:
    """Adaylardan ayar fotoğraflarında en iyi PSNR'ı (eşitlikte SSIM) vereni seçer."""
    log.append(f"\n{title}")
    best, best_key, best_label = None, None, ""
    for label, cand in candidates:
        scores = [evaluate(enhance(img, cand).output, ref) for img, ref in pairs]
        key = (round(float(np.mean([s["psnr"] for s in scores])), 4),
               round(float(np.mean([s["ssim"] for s in scores])), 4))
        log.append(f"  {label:<34} PSNR {key[0]:.2f}  SSIM {key[1]:.3f}")
        if best_key is None or key > best_key:
            best, best_key, best_label = cand, key, label
    log.append(f"  → seçilen: {best_label}")
    print("\n".join(log[-(len(candidates) + 2):]))
    return best


def tune_all(items: list[dict], raw_dir: Path, ref_dir: Path, p: Params, log: list[str]) -> Params:
    """Dört aşamalı ayar seçimi; YALNIZCA ayar fotoğraflarıyla (test fotoğraflarına bakmadan)."""
    pairs = load_tune_pairs(items, raw_dir, ref_dir)
    if not pairs:
        log.append("Ayar fotoğraflarının referansı yok; config.py'deki ayarlar kullanılıyor.")
        print(log[-1])
        return p
    log.append(f"Ayarlar {len(pairs)} ayar fotoğrafıyla seçiliyor (test fotoğrafları kullanılmıyor).")
    print(log[-1])

    p = tune_stage("1) Harmanlama eşikleri", [
        (f"s0={s0:.2f} s1={s1:.2f}", p.with_(blend_s0=s0, blend_s1=s1)) for s0, s1 in BLEND_CANDIDATES
    ], pairs, log)

    p = tune_stage("2) Kırmızı kazanç sınırı", [
        ("sabit (1,8)" if c is None else f"dinamik: karanlık {c[0]} / aydınlık {c[1]}",
         p.with_(use_dynamic_red=False) if c is None
         else p.with_(use_dynamic_red=True, red_cap_dark=c[0], red_cap_bright=c[1]))
        for c in RED_CANDIDATES
    ], pairs, log)

    p = tune_stage("3) Doğal renk koruma", [
        ("kapalı" if c is None else f"açık: d0={c[0]} d1={c[1]}",
         p.with_(use_color_protect=False) if c is None
         else p.with_(use_color_protect=True, protect_d0=c[0], protect_d1=c[1]))
        for c in PROTECT_CANDIDATES
    ], pairs, log)

    p = tune_stage("4) Adaptif CLAHE", [
        (f"CLAHE şiddeti {clip} / en büyük miktar {amax}", p.with_(clahe_clip=clip, clahe_amount_max=amax))
        for clip, amax in CLAHE_CANDIDATES
    ], pairs, log)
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
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description="Deneyleri çalıştırıp puan tablosu çıkarır.")
    ap.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--ref", type=Path, default=ROOT / "data" / "reference")
    ap.add_argument("--subset", type=Path, default=ROOT / "data" / "subset.txt")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--limit", type=int, default=0, help="Yalnızca ilk N fotoğraf (hızlı deneme)")
    ap.add_argument("--save-images", action="store_true", help="Sonuç görüntülerini de kaydet")
    ap.add_argument("--no-tune", action="store_true", help="Eşik seçimi yapma, config.py'dekini kullan")
    args = ap.parse_args()

    items = read_subset(args.subset)
    if args.limit:
        items = items[:args.limit]
    global METHODS
    log: list[str] = []
    p = P if args.no_tune else tune_all(read_subset(args.subset), args.raw, args.ref, P, log)
    METHODS = make_methods(p)
    print(f"{len(items)} fotoğraf, {len(METHODS)} yöntem.")

    rows, missing = [], []
    start = time.time()
    for k, it in enumerate(items, 1):
        if not (args.raw / it["name"]).exists():
            missing.append(it["name"])
            continue
        img, ref = load_pair(args.raw, args.ref, it["name"])
        beta = enhance(img, p).beta
        print(f"[{k}/{len(items)}] {it['name']} (grup {it['group']}{', ayar' if it['tune'] else ''})  β={beta:.2f}")
        for method, (_, fn) in METHODS.items():
            out = fn(img)
            s = evaluate(out, ref)
            rows.append({"image": it["name"], "group": it["group"], "tune": int(it["tune"]),
                         "method": method, "beta": round(beta, 3),
                         "psnr": round(s["psnr"], 4) if "psnr" in s else "",
                         "ssim": round(s["ssim"], 4) if "ssim" in s else "",
                         "uciqe": round(s["uciqe"], 4)})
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
    chosen = describe(p)
    print("\nKullanılan ayarlar:")
    for line in chosen:
        print("  " + line)
    (args.out / "secilen_ayarlar.txt").write_text(
        "Seçilen ayarlar\n" + "\n".join("  " + c for c in chosen) + "\n\nAyar seçimi ayrıntısı\n"
        + "\n".join(log) + "\n", encoding="utf-8")
    print(f"Bitti ({time.time() - start:.0f} sn). Tablolar: {args.out}")
    print("Yöntemler:")
    for m, (desc, _) in METHODS.items():
        print(f"  {m:<15}{desc}")


if __name__ == "__main__":
    main()
