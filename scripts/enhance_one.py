"""Tek bir fotoğrafı iyileştirir.

Kullanım:
    python scripts/enhance_one.py data/raw/10_img_.png
    python scripts/enhance_one.py data/raw/10_img_.png -o outputs/sonuc.tiff --report
    python scripts/enhance_one.py foto.jpg --gorsel        # web sitesindeki görsel mod
    python scripts/enhance_one.py foto.jpg --ayarlar baska_ayarlar.json
    python scripts/enhance_one.py foto.jpg --yuzey yok     # su yüzeyi arama (tamamen su altı)
    python scripts/enhance_one.py foto.jpg --yuzey 35      # su yüzeyi elle: üstten %35

results/secilen_ayarlar.json varsa (run_experiments.py yazar) o ayarlar kullanılır; yoksa config.py.

Sonuç fotoğrafın kendi boyutundadır (uzun kenar en fazla 3000 px); analiz 640 px'te yapılır.
"""
import argparse
from dataclasses import replace
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from uwenhance import Params, enhance, enhance_auto, enhance_split, load_params, read_image, save_image  # noqa: E402

SETTINGS_FILE = ROOT / "results" / "secilen_ayarlar.json"


def main() -> None:
    ap = argparse.ArgumentParser(description="Su altı fotoğrafını iyileştirir.")
    ap.add_argument("input", type=Path)
    ap.add_argument("-o", "--output", type=Path, help="Çıkış dosyası (.jpg/.png/.tiff). "
                    "Varsayılan: outputs/<ad>_enhanced.png")
    ap.add_argument("--report", action="store_true", help="Isı haritalı rapor görseli de kaydet")
    ap.add_argument("--gorsel", action="store_true", help="Görsel mod (sis giderme, kırmızı freni)")
    ap.add_argument("--yuzey", default="otomatik",
                    help="Su yüzeyi: otomatik (varsayılan, bulursa yalnızca altını düzeltir), "
                         "yok (tamamen su altı) ya da üstten yüzde (ör. 35)")
    ap.add_argument("--ayarlar", type=Path, default=None,
                    help="Ayar dosyası (JSON). Varsayılan: results/secilen_ayarlar.json varsa o")
    args = ap.parse_args()

    out = args.output or ROOT / "outputs" / f"{args.input.stem}_enhanced.png"
    settings = args.ayarlar or (SETTINGS_FILE if SETTINGS_FILE.exists() else None)
    if settings is not None:
        p = load_params(settings)
        print(f"Ayarlar: {settings}")
    else:
        p = Params()
        print("Ayarlar: config.py varsayılanları (results/secilen_ayarlar.json yok)")
    if args.gorsel:
        p = p.to_visual()
    original = read_image(args.input, p.output_max_side)
    if args.yuzey == "otomatik":
        res, found = enhance_auto(original, p)
        if found is not None:
            print(f"Su yüzeyi bulundu: üstten yaklaşık %{found * 100:.0f}; yalnızca altı düzeltildi.")
    elif args.yuzey == "yok":
        res = enhance(original, p)
    else:
        res = enhance_split(original, p, float(args.yuzey) / 100.0)
    save_image(res.output, out)
    print(f"Kaydedildi: {out}")

    c = res.correction
    print(f"Bozulma skoru  ort {c.score.mean():.2f}  min {c.score.min():.2f}  max {c.score.max():.2f}")
    print(f"Dokunulmayan bölge (w=0): {(c.weight == 0).sum()} / {c.weight.size}")
    if res.keep is not None:
        print(f"Düşük düzeltmeli bölge (işlem maskesi < 0,5): {(res.keep < 0.5).sum()} / {res.keep.size}")
    print(f"Harmanlama β: {res.beta:.2f}")
    if res.dehaze is not None:
        print(f"Sis giderme şiddeti: {res.dehaze:.2f} (pus oranı {res.haze:.2f})")

    if args.report:
        from uwenhance.viz import report_figure
        rp = out.with_name(out.stem + "_report.png")
        # yarı su üstü fotoğrafta haritalar yalnızca su altı parçasına aittir
        top = res.top if res.top < original.shape[0] else 0
        report_figure(original[top:], replace(res, output=res.output[top:]), rp)
        print(f"Rapor: {rp}")


if __name__ == "__main__":
    main()
