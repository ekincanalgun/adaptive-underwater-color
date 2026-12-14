# Mimari

Bu belge, bir su altı fotoğrafının sistemin içinde hangi adımlardan geçtiğini, her adımın hangi
dosyada olduğunu ve deneylerin nasıl kurulduğunu anlatır.

## Temel fikir

Su altında kırmızı ışık ilk birkaç metrede emilir; fotoğraflar mavi ya da yeşil görünür. Ama bu
bozulma fotoğrafın her yerinde aynı değildir: yakındaki mercan neredeyse doğal renkteyken uzaktaki
açık su tamamen mavi olabilir. Klasik yöntemler bütün fotoğrafa **tek bir ayar** uygular. Bu
projede fotoğraf 8 × 8 = 64 bölgeye ayrılır, her bölge kendi bozulmasına göre düzeltilir ve
düzeltmeye az ihtiyacı olan bölgelere az dokunulur.

Benzetme: bütün sınıfa aynı numara gözlük vermek yerine her öğrencinin gözünü ayrı ayrı ölçmek.

## Adımlar

| Adım | Ne yapar | Dosya |
|---|---|---|
| 1 | Fotoğrafı okur, uzun kenarı 640 px olan bir **analiz kopyası** çıkarır. Kararlar küçük kopyada verilir, düzeltme orijinal boyutta (en fazla 3000 px) uygulanır. | `image_io.py`, `pipeline.py` |
| 2-3 | 64 bölgeye ayırır; her bölgenin uç değerleri atılmış (%1) renk ortalamasını ve parlaklığını hesaplar. | `regions.py` |
| 4 | **Kural.** Doğal renk koruma ρ (bölge çevresinden farklı renkte bir nesne mi?), bozulma skoru s, ağırlık w, kanal kazançları (kırmızı üst sınırı bölgenin parlaklığına göre değişir), gamma. | `rule.py` |
| 4b | **Global harmanlama β.** Bozulma bütün fotoğrafta benzerse (s'nin yayılımı küçük) bölgesel düzeltme globale yaklaştırılır. β = 0 tamamen global, β = 1 tamamen bölgesel. | `global_blend.py` |
| 5 | Komşu bölgelerin katsayıları yumuşatılır ve piksel haritasına büyütülür (bölge sınırında ek yeri görünmesin). | `smoothing.py` |
| 5b | Kırmızı sınırı piksel haritasında yeniden uygulanır (yumuşatma sınırı aşmasın). | `pipeline.py` |
| 6 | Kazanç ve gamma uygulanır. Gamma iki yoldan biriyle: her kanala ayrı ("kanal") ya da yalnızca parlaklığa ("parlaklik"). | `correction.py` |
| 6a-6b | Görsel mod: parlak yerlerin pembeleşmesini ve kırmızının taşmasını frenler (açık su haritası ile). | `dehaze.py` |
| 8 | **İşlem maskesi m.** Renk, parlaklık ve kontrast açısından az düzeltme isteyen bölgelerde m küçüktür: sonuç = (1 − m)·orijinal + m·düzeltilmiş. Karar orijinal fotoğraftan verilir. | `pipeline.py` |
| 6c | Görsel mod: **uyarlanır sis giderme.** Pus, yeşil ve mavinin en karanlık değerinden ölçülür (kırmızı su altında zaten ≈ 0 olduğu için kullanılmaz); dokular keskinse pus tahmini azaltılır; fotoğrafın çoğu iyiyse şiddet ayrıca hafifletilir. Fotoğrafın tamamına aynı şiddette, maskeden sonra uygulanır (yama görüntüsü olmasın). | `dehaze.py` |
| 6d | **Kaybolmuş kanal koruması** (her modda). Göl ya da yosunlu yeşil suda mavi neredeyse hiç kaydedilmez (ortanca ≈ 0). Kaybolan renk geri getirilemez; kırmızı + yeşil sarı-zeytin görünür. Bu durumda renkler parlaklığa doğru kısılır (renk payı 0,35). UIEB'deki 491 fotoğrafın hiçbirinde tetiklenmez. | `dehaze.py` |
| 6e | Görsel mod: **bölgesel kırmızı kanal telafisi.** Kırmızısı neredeyse hiç kaydedilmemiş bölgelerde (bölgenin R̄/Ḡ oranı 0,25'in altında) kırmızı, yeşil kanaldan tamamlanır: R' = R + t·(Ḡ − R̄)·(1 − R)·G (Ancuti ve ark., IEEE TIP 2018). t ve eksik (Ḡ − R̄) bölge başına hesaplanır, komşularla yumuşatılır; kırmızımsı bölgeler (mercan, balık) telafi almaz. Telafili sonuç %25 su rengi kalacak şekilde telafisiz sonuçla karıştırılır, parlaklığı orijinale çekilir. Hiçbir bölge çok yeşil değilse sonuç birebir aynıdır. | `redcomp.py`, `pipeline.py` |
| 7 | **Uyarlanır CLAHE** (yerel kontrast artırma): miktar bölgenin kontrast ihtiyacına, karanlığına ve gürültüsüne göre; maske ile çarpılır. **Uyarlanır keskinleştirme:** açık suda ve gürültülü yerde az. | `contrast.py`, `postprocess.py` |

**Görsel modda açık su koruması (7. adıma ek):** düz, dokusuz su bölgelerinde (su haritası) CLAHE
miktarı en fazla %70 azaltılır ve kenar koruyucu bir yumuşatma (bilateral filtre, OpenCV destek
olarak) uygulanır. Sebep: sıkıştırılmış (JPEG, video karesi) fotoğraflarda düz suda 8 × 8 piksellik
kareler vardır; kontrast artırımı bunları görünür yapıyordu.

**Yarı su üstü fotoğraflar** (`waterline.py`, `enhance_auto`, `enhance_split`): su yüzeyi otomatik
aranır. Her pikselin "kırmızı kaybı" d = 1 − R / ((G + B) / 2) su üstünde küçük, su altında büyüktür;
su yüzeyinde yukarıdan aşağıya her sütunda birden artar. Her sütunda bu sıçramanın yeri bulunur,
sütunlara bir eğri (parabol) oturtulur, dört güven koşulu sağlanırsa (sıçrama büyük, baştan başa,
üst taraf su altı gibi değil, sütunlar dağınık değil) yüzey kabul edilir. Analiz ve düzeltme
yalnızca çizginin altındaki parçada yapılır; gökyüzü ve dağlar olduğu gibi kalır; çizgi çevresinde
yumuşak geçiş vardır. Web sitesinde "Tamamen su altı" ve "Elle seç" (kaydırma çubuğu) seçenekleri de
var. UIEB'deki 491 su altı fotoğrafının hiçbirinde yanlışlıkla yüzey bulunmadı.

Not: 8. adımın kararı 6. adımdan önce verilir, uygulaması 6'dan sonradır; numaralar ilk
tasarımdaki sırayı korur.

## Ayarlar ve iki mod

`config.py` içindeki `Params` bütün eşikleri tutar.

- **Sade mod** `Params()`: deneylerde PSNR/SSIM ile ölçülen ayarlar. Sis giderme ve kırmızı freni kapalı.
- **Görsel mod** `p.to_visual()`: aynı ayarlar + sis giderme, kırmızı freni, kırmızı kanal telafisi;
  CLAHE şiddeti 1,5 ve keskinleştirme 0,10 olarak değiştirilir (0,25 yeni kırpılmayı iki katına çıkarıyordu). Web sitesinde varsayılan budur.

Ayar akışı:

```
run_experiments.py ── 6 tune fotoğrafıyla ayar seçer ──► results/secilen_ayarlar.json
                                                              │
                  enhance_one.py  ◄───────────────────────────┤  (dosya varsa okunur,
                  app/streamlit_app.py  ◄─────────────────────┘   yoksa config.py varsayılanı)
```

`save_params` / `load_params` (config.py) JSON'u yazar ve okur.

## Ölçütler (metrics.py)

Hepsi NumPy ile elle yazıldı (scikit-image ile karşılaştırılarak doğrulandı).

| Ölçüt | Ne ölçer | İyi yön |
|---|---|---|
| PSNR, SSIM | Referans fotoğrafa benzerlik | büyük |
| UCIQE | Referanssız su altı kalite puanı (renk canlılığı, kontrast) | büyük |
| tutarlılık | 64 bölgenin renk kaymalarının (c) standart sapması: bölgeler birbirinden ne kadar farklı | küçük |
| yeni kırpılma | İşlem sonrasında en az bir kanalı 0 ya da 255 sınırına ulaşan ve başlangıçta bu sınırda olmayan piksellerin oranı (%) | küçük |
| renk_iyi_mae | Orijinalde **rengi** iyi olan bölgelerde ortalama değişim (0-255) | küçük |
| tam_iyi_mae | Orijinalde **renk + parlaklık + kontrast** açısından iyi olan bölgelerde ortalama değişim | küçük |

İyi bölge ölçütleri her fotoğrafta hesaplanamaz (iyi bölge yoksa boş kalır); özet tablosu kaç
fotoğraf üzerinden hesaplandığını `n_renk_iyi` ve `n_tam_iyi` sütunlarında gösterir.

## Deney düzeni (scripts/run_experiments.py)

1. `data/subset.txt` 40 fotoğraf: A (bozulma bölgeden bölgeye değişiyor), B (her yer aynı şekilde
   mavi/yeşil), C (zaten iyi görünüyor); 6'sı yalnızca ayar için ("tune").
2. **Ayar:** 6 aşama (harmanlama, kırmızı sınırı, doğal renk koruma, CLAHE, maske eşiği keep_t1,
   gamma yolu), yalnızca tune fotoğraflarıyla. Ölçüt birleşik puandır: PSNR %30, SSIM %30,
   UCIQE %15, tutarlılık %10, yeni kırpılma %15. Her ölçüt adaylar arasında 0-1'e yerleştirilir;
   fark `MIN_SPAN`'dan küçükse (ör. PSNR için 0,20 dB) küçük fark küçük puan farkı olarak kalır.
   İyi bölge ölçütleri birleşik puana katılmaz: hiç dokunmayan yöntemi ödüllendirirler; raporda
   ayrı gösterilirler.
3. **Test:** geri kalan fotoğraflarda bütün yöntemler ve ablasyonlar.
   - Karşılaştırma: girdi, global, global_adaptif, bolgesel_sabit, bolgesel_adaptif, bizim, gorsel_mod
   - Ablasyon (bir parça çıkarılır): harmansiz, agirliksiz, yumusatmasiz, clahesiz, sabit_clahe,
     sabit_kirmizi, son_sinirsiz, korumasiz, maskesiz, sabit_keskin, diger_gamma
   - Görsel mod ablasyonu: gorsel_sissiz, gorsel_sabit_sis, gorsel_eski_pus, gorsel_fren_yok,
     gorsel_maskesiz, gorsel_su_korumasiz, gorsel_telafisiz, gorsel_keskin_025
4. Ana yöntemle aynı ayara düşen ya da aynı sonucu veren ablasyonlar tabloda `*` ile işaretlenir.

## Testler

`pytest` ile çalışır. Testler gereksinim belgesindeki sayısal örneklerden ve sentetik
fotoğraflardan (mavi su, sisli sahne, iyi sahne) oluşur; her yeni adımın davranışını ayrı denetler.
