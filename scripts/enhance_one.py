"""Tek bir fotoğrafı iyileştirir.

Kullanım:
    python scripts/enhance_one.py data/raw/10_img_.png
    python scripts/enhance_one.py data/raw/10_img_.png -o outputs/sonuc.tiff --report
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from uwenhance import Params, enhance_file, save_image  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Su altı fotoğrafını iyileştirir.")
    ap.add_argument("input", type=Path)
    ap.add_argument("-o", "--output", type=Path, help="Çıkış dosyası (.jpg/.png/.tiff). "
                    "Varsayılan: outputs/<ad>_enhanced.png")
    ap.add_argument("--report", action="store_true", help="Isı haritalı rapor görseli de kaydet")
    args = ap.parse_args()

    out = args.output or ROOT / "outputs" / f"{args.input.stem}_enhanced.png"
    original, res = enhance_file(args.input, Params())
    save_image(res.output, out)
    print(f"Kaydedildi: {out}")

    c = res.correction
    print(f"Bozulma skoru  ort {c.score.mean():.2f}  min {c.score.min():.2f}  max {c.score.max():.2f}")
    print(f"Dokunulmayan bölge (w=0): {(c.weight == 0).sum()} / {c.weight.size}")

    if args.report:
        from uwenhance.viz import report_figure
        rp = out.with_name(out.stem + "_report.png")
        report_figure(original, res, rp)
        print(f"Rapor: {rp}")


if __name__ == "__main__":
    main()
