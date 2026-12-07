"""UIEB veri setini resmî Google Drive linklerinden indirir ve data/ altına yerleştirir.

Kullanım:
    python scripts/download_data.py                      # raw + reference + challenging
    python scripts/download_data.py --sets raw challenging

İndirilen arşivler data/_downloads/ klasöründe tutulur. Açma adımı başarısız olursa
betiği tekrar çalıştırdığınızda arşiv yeniden indirilmez, doğrudan açılmaya çalışılır.
Açma başarılı olunca arşiv silinir (saklamak için --keep-archive).

UIEB arşivleri ŞİFRELİ .rar dosyalarıdır (şifreler resmî sayfada, aşağıda SETS içinde).
Windows'un kendi arşiv aracı şifreli RAR açamaz; 7-Zip gerekir:
    winget install 7zip.7zip      (ya da https://www.7-zip.org)
Sırayla 7-Zip, unrar ve tar denenir.

Kaynak: https://li-chongyi.github.io/proj_benchmark.html
Veri seti yalnızca akademik, ticari olmayan kullanım içindir ve yeniden dağıtılamaz.
Bu yüzden görüntüler repoya eklenmez; herkes kendi kopyasını bu betikle indirir.
"""

import argparse
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DOWNLOAD_DIR = DATA_DIR / "_downloads"

# Resmî sayfadaki Google Drive dosya kimlikleri
SETS = {
    "raw":         {"id": "12W_kkblc2Vryb9zHQ6BfGQ_NKUfXYk13", "expected": 890, "password": "1234567"},
    "reference":   {"id": "1cA-8CzajnVEL4feBRKdBxjEe6hwql6Z7", "expected": 890, "password": "8901234"},
    "challenging": {"id": "1Ew_r83nXzVk0hlkfuomWqsAIxuq6kaN4", "expected": 60,  "password": "5678901"},
}

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def count_images(folder: Path) -> int:
    if not folder.exists():
        return 0
    return sum(1 for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def find_archive(folder: Path) -> Path | None:
    """Önceki bir çalıştırmadan kalmış, tamamlanmış arşivi bulur."""
    if not folder.exists():
        return None
    files = [p for p in folder.iterdir() if p.is_file() and not p.name.endswith(".part")]
    return max(files, key=lambda p: p.stat().st_size) if files else None


def find_7zip() -> str | None:
    for exe in ("7z", "7za", r"C:\Program Files\7-Zip\7z.exe", r"C:\Program Files (x86)\7-Zip\7z.exe"):
        if shutil.which(exe) or Path(exe).exists():
            return exe
    return None


def extract_with_tool(archive: Path, dest: Path, password: str | None) -> bool:
    """RAR ve diğer biçimler için harici araçları sırayla dener."""
    dest.mkdir(parents=True, exist_ok=True)
    pw = password or ""
    candidates = []
    seven = find_7zip()
    if seven:
        candidates.append([seven, "x", "-y", f"-p{pw}", f"-o{dest}", str(archive)])
    if shutil.which("unrar"):
        candidates.append(["unrar", "x", "-o+", f"-p{pw}" if pw else "-p-", str(archive), str(dest) + "/"])
    if shutil.which("tar"):  # şifresiz arşivler için (Windows 10/11 tar = bsdtar)
        candidates.append(["tar", "-xf", str(archive), "-C", str(dest)])

    if not seven:
        print("  7-Zip bulunamadı. Şifreli RAR için gerekli: winget install 7zip.7zip")

    for cmd in candidates:
        print(f"  deneniyor: {Path(cmd[0]).name} ...")
        result = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        if result.returncode == 0 and any(dest.rglob("*")):
            return True
        msg = (result.stderr or result.stdout).strip().splitlines()
        if msg:
            print(f"    hata: {msg[-1]}")
        # Başarısız denemenin yarım bıraktıklarını temizle
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True, exist_ok=True)
    return False


def extract(archive: Path, dest: Path, password: str | None = None) -> bool:
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(dest)
        return True
    if tarfile.is_tarfile(archive):
        with tarfile.open(archive) as tf:
            try:
                tf.extractall(dest, filter="data")
            except TypeError:  # eski Python sürümlerinde filter parametresi yok
                tf.extractall(dest)
        return True
    return extract_with_tool(archive, dest, password)


def collect_images(src: Path, target: Path) -> int:
    """Açılan arşivdeki tüm görüntüleri (alt klasörler dahil) hedef klasöre taşır."""
    target.mkdir(parents=True, exist_ok=True)
    moved = 0
    for p in sorted(src.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith("._"):
            shutil.move(str(p), target / p.name)
            moved += 1
    return moved


def download_set(name: str, force: bool, keep_archive: bool) -> bool:
    info = SETS[name]
    target = DATA_DIR / name
    dl_dir = DOWNLOAD_DIR / name

    existing = count_images(target)
    if existing >= info["expected"] and not force:
        print(f"[{name}] zaten mevcut ({existing} görüntü), atlanıyor. Yeniden indirmek için --force.")
        return True

    # 1. İndirme (daha önce inmiş arşiv varsa atlanır)
    archive = None if force else find_archive(dl_dir)
    if archive:
        print(f"[{name}] daha önce indirilmiş arşiv kullanılıyor: {archive.name}")
    else:
        try:
            import gdown
        except ImportError:
            print("gdown kurulu değil. Önce: pip install -r requirements.txt")
            sys.exit(1)

        shutil.rmtree(dl_dir, ignore_errors=True)
        dl_dir.mkdir(parents=True, exist_ok=True)
        print(f"[{name}] indiriliyor...")
        try:
            out = gdown.download(id=info["id"], output=str(dl_dir) + "/", quiet=False)
        except Exception as exc:  # ağ hatası, kota vb.
            print(f"[{name}] hata: {exc}")
            out = None
        if out is None:
            print(f"[{name}] indirilemedi. Google Drive kotası dolmuş olabilir; "
                  f"README'deki 'Elle indirme' adımlarını izleyin.")
            return False
        archive = Path(out)

    # 2. Açma
    print(f"[{name}] arşiv açılıyor...")
    extracted = dl_dir / "_extracted"
    shutil.rmtree(extracted, ignore_errors=True)
    if not extract(archive, extracted, info.get("password")):
        shutil.rmtree(extracted, ignore_errors=True)
        print(f"[{name}] arşiv açılamadı. İndirilen dosya silinmedi: {archive}\n"
              f"  Arşiv şifreli; şifre: {info.get('password')}\n"
              f"  7-Zip kurup betiği tekrar çalıştırın (arşiv yeniden indirilmez): winget install 7zip.7zip\n"
              f"  ya da 7-Zip/WinRAR ile elle açıp görüntüleri {target} klasörüne koyun.")
        return False

    # 3. Görüntüleri yerine taşıma
    if force and target.exists():
        shutil.rmtree(target)
    moved = collect_images(extracted, target)
    shutil.rmtree(extracted, ignore_errors=True)

    total = count_images(target)
    ok = total >= info["expected"]
    status = "tamam" if ok else f"UYARI: {info['expected']} bekleniyordu"
    print(f"[{name}] {moved} görüntü taşındı, klasörde {total} görüntü var ({status}).")

    if ok and not keep_archive:
        shutil.rmtree(dl_dir, ignore_errors=True)
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description="UIEB veri setini indirir.")
    parser.add_argument("--sets", nargs="+", choices=SETS.keys(), default=list(SETS.keys()),
                        help="İndirilecek alt kümeler (varsayılan: hepsi)")
    parser.add_argument("--force", action="store_true", help="Var olan klasörü silip yeniden indir")
    parser.add_argument("--keep-archive", action="store_true", help="Açtıktan sonra arşivi silme")
    args = parser.parse_args()

    results = {name: download_set(name, args.force, args.keep_archive) for name in args.sets}

    print("\nÖzet:")
    for name, ok in results.items():
        print(f"  {name:12s} {'✓' if ok else '✗'}  -> data/{name}/")
    if not all(results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
