"""UIEB veri setini resmî Google Drive linklerinden indirir ve data/ altına yerleştirir.

Kullanım:
    python scripts/download_data.py                      # raw + reference + challenging
    python scripts/download_data.py --sets raw challenging

Kaynak: https://li-chongyi.github.io/proj_benchmark.html
Veri seti yalnızca akademik, ticari olmayan kullanım içindir ve yeniden dağıtılamaz.
Bu yüzden görüntüler repoya eklenmez; herkes kendi kopyasını bu betikle indirir.
"""

import argparse
import shutil
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

# Resmî sayfadaki Google Drive dosya kimlikleri
SETS = {
    "raw":         {"id": "12W_kkblc2Vryb9zHQ6BfGQ_NKUfXYk13", "expected": 890},
    "reference":   {"id": "1cA-8CzajnVEL4feBRKdBxjEe6hwql6Z7", "expected": 890},
    "challenging": {"id": "1Ew_r83nXzVk0hlkfuomWqsAIxuq6kaN4", "expected": 60},
}

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def count_images(folder: Path) -> int:
    if not folder.exists():
        return 0
    return sum(1 for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def extract(archive: Path, dest: Path) -> None:
    """Arşivi açar. zip ve tar desteklenir; diğer biçimler için kullanıcıyı yönlendirir."""
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(dest)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as tf:
            try:
                tf.extractall(dest, filter="data")
            except TypeError:  # eski Python sürümlerinde filter parametresi yok
                tf.extractall(dest)
    else:
        raise RuntimeError(
            f"{archive.name} zip/tar değil. Arşivi elle açıp görüntüleri ilgili data/ klasörüne koyun."
        )


def collect_images(src: Path, target: Path) -> int:
    """Açılan arşivdeki tüm görüntüleri (alt klasörler dahil) hedef klasöre taşır."""
    target.mkdir(parents=True, exist_ok=True)
    moved = 0
    for p in sorted(src.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith("._"):
            shutil.move(str(p), target / p.name)
            moved += 1
    return moved


def download_set(name: str, force: bool) -> bool:
    info = SETS[name]
    target = DATA_DIR / name

    existing = count_images(target)
    if existing >= info["expected"] and not force:
        print(f"[{name}] zaten mevcut ({existing} görüntü), atlanıyor. Yeniden indirmek için --force.")
        return True

    try:
        import gdown
    except ImportError:
        print("gdown kurulu değil. Önce: pip install -r requirements.txt")
        sys.exit(1)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        print(f"[{name}] indiriliyor...")
        try:
            out = gdown.download(id=info["id"], output=str(tmp) + "/", quiet=False)
        except Exception as exc:  # ağ hatası, kota vb.
            print(f"[{name}] hata: {exc}")
            out = None
        if out is None:
            print(f"[{name}] indirilemedi. Google Drive kotası dolmuş olabilir; "
                  f"README'deki 'Elle indirme' adımlarını izleyin.")
            return False

        print(f"[{name}] arşiv açılıyor...")
        extracted = tmp / "extracted"
        extract(Path(out), extracted)

        if force and target.exists():
            shutil.rmtree(target)
        moved = collect_images(extracted, target)

    total = count_images(target)
    status = "tamam" if total >= info["expected"] else f"UYARI: {info['expected']} bekleniyordu"
    print(f"[{name}] {moved} görüntü taşındı, klasörde {total} görüntü var ({status}).")
    return total >= info["expected"]


def main() -> None:
    parser = argparse.ArgumentParser(description="UIEB veri setini indirir.")
    parser.add_argument("--sets", nargs="+", choices=SETS.keys(), default=list(SETS.keys()),
                        help="İndirilecek alt kümeler (varsayılan: hepsi)")
    parser.add_argument("--force", action="store_true", help="Var olan klasörü silip yeniden indir")
    args = parser.parse_args()

    results = {name: download_set(name, args.force) for name in args.sets}

    print("\nÖzet:")
    for name, ok in results.items():
        print(f"  {name:12s} {'✓' if ok else '✗'}  -> data/{name}/")
    if not all(results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
