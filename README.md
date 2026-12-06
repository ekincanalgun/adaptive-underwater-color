# adaptive-underwater-color
Su altı görüntüleri için bölgesel adaptif renk düzeltme. Her bölgeyi kendi bozulma düzeyine göre düzeltir, zaten iyi olan bölgelere dokunmaz.

Sayısal Görüntü İşleme dersi dönem projesi. Kullanıcı yalnızca fotoğrafı yükler; sistem görüntüyü analiz edip düzeltme miktarına kendisi karar verir (manuel ayar yoktur).

## İşlem akışı

```
1. Okuma ve küçültme                 image_io.py
2. Bölgelere ayırma                  regions.py
3. Bölgesel renk/parlaklık analizi   regions.py
4. Düzeltme kuralı                   rule.py        ← projenin özgün kısmı
5. Komşu bölgeler arası yumuşatma    smoothing.py
6. Düzeltmenin uygulanması           correction.py
7. Destekleyici iyileştirme          postprocess.py (CLAHE, gürültü, keskinleştirme)
```

Tüm adımlar `pipeline.py` içinde birleştirilir, parametreler `config.py` içindeki `Params` sınıfındadır.

## Kurulum

Python 3.10 veya üzeri gerekir.

```bash
git clone https://github.com/ekincanalgun/adaptive-underwater-color.git
cd adaptive-underwater-color

python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# Windows (CMD):        .venv\Scripts\activate.bat
# macOS/Linux:          source .venv/bin/activate

pip install -r requirements.txt
```

## Veri seti: UIEB

Projede **UIEB (Underwater Image Enhancement Benchmark)** veri seti kullanılır.

| Alt küme | İçerik | Boyut | Klasör |
|---|---|---|---|
| `raw` | 890 gerçek su altı görüntüsü | ~630 MB | `data/raw/` |
| `reference` | 890 görüntünün iyileştirilmiş referansları | ~786 MB | `data/reference/` |
| `challenging` | Referansı olmayan 60 zor görüntü | — | `data/challenging/` |

> Referans görüntüler kusursuz, gerçek su altı görüntüleri değildir; insan değerlendirmesiyle seçilmiş iyileştirilmiş görüntülerdir.

### Otomatik indirme

```bash
python scripts/download_data.py                        # üç alt kümenin hepsi
python scripts/download_data.py --sets raw challenging # yalnızca seçilenler
```

Zaten indirilmiş bir alt küme atlanır; yeniden indirmek için `--force` kullanın.

### Elle indirme

Google Drive indirme kotası dolduğunda otomatik indirme başarısız olabilir. Bu durumda:

1. Resmî sayfaya gidin: <https://li-chongyi.github.io/proj_benchmark.html>
2. İstediğiniz alt kümeyi Google Drive (veya Baidu Cloud) linkinden indirin.
3. Arşivi açıp görüntüleri yukarıdaki tablodaki klasöre koyun.

### Kullanım koşulları

UIEB yalnızca **akademik ve ticari olmayan** kullanım içindir ve **yeniden dağıtılamaz**. Bu yüzden görüntüler repoya eklenmez (`.gitignore`); her ekip üyesi veri setini kendisi indirir. Projede kullanılan görüntü listesi `data/subset.txt` dosyasındadır.

## Klasör yapısı

```
.
├── app/            Streamlit arayüzü
├── data/           veri seti (görüntüler git'e eklenmez) + subset.txt
├── docs/           mimari dokümanı
├── scripts/        indirme ve çalıştırma betikleri
├── src/uwenhance/  algoritma kütüphanesi
└── tests/          birim testleri
```

## Kaynakça

C. Li, C. Guo, W. Ren, R. Cong, J. Hou, S. Kwong ve D. Tao, "An Underwater Image Enhancement Benchmark Dataset and Beyond," *IEEE Transactions on Image Processing*, cilt 29, ss. 4376–4389, 2019.

```bibtex
@article{li2019underwater,
  title   = {An Underwater Image Enhancement Benchmark Dataset and Beyond},
  author  = {Li, Chongyi and Guo, Chunle and Ren, Wenqi and Cong, Runmin and Hou, Junhui and Kwong, Sam and Tao, Dacheng},
  journal = {IEEE Transactions on Image Processing},
  volume  = {29},
  pages   = {4376--4389},
  year    = {2019}
}
```
