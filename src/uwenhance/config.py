"""Tüm ayarlanabilir parametreler tek yerde.

Deney betiği seçtiği ayarları results/secilen_ayarlar.json dosyasına yazar (save_params).
Web sitesi ve tek fotoğraf betiği bu dosya varsa onu okur (load_params); böylece deneyde
ölçülen yöntem ile kullanıcıya gösterilen yöntem aynı ayarlarla çalışır.
"""
import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path


@dataclass(frozen=True)
class Params:
    # 1. Okuma ve küçültme
    max_side: int = 640                # ANALİZ bu boyutta yapılır (deneyler de bu boyutta ölçülür)
    output_max_side: int = 3000        # web sitesi/tek fotoğraf: düzeltme en fazla bu boyutta uygulanır

    # 2-3. Bölgelere ayırma ve analiz
    grid_rows: int = 8
    grid_cols: int = 8
    trim_percent: float = 1.0          # en parlak ve en karanlık %1 piksel ortalamaya katılmaz

    # 4. Düzeltme kuralı
    t0: float = 0.10                   # bu skorun altında bölgeye dokunulmaz (w = 0)
    t1: float = 0.50                   # bu skorun üstünde tam düzeltme (w = 1)
    red_gain_range: tuple[float, float] = (1.0, 1.8)   # sabit sınır (global yöntem ve "sabit_kirmizi")
    gb_gain_range: tuple[float, float] = (0.7, 1.2)
    target_luminance: float = 0.45
    gamma_range: tuple[float, float] = (0.6, 1.4)
    lum_t0: float = 0.05               # |L - hedef| bunun altındaysa gamma uygulanmaz
    lum_t1: float = 0.25               # |L - hedef| bunun üstündeyse tam gamma

    # 4. Dinamik kırmızı sınırı: karanlık bölgede düşük (gürültü büyümesin), aydınlıkta yüksek
    red_cap_dark: float = 1.4          # bölge parlaklığı red_cap_l0'ın altındaysa
    red_cap_bright: float = 2.0        # bölge parlaklığı red_cap_l1'in üstündeyse
    red_cap_l0: float = 0.15
    red_cap_l1: float = 0.50

    # 4. Doğal renk koruma: çevresinden çok farklı renkteki bölge (mercan, balık) nesne sayılır
    protect_size: int = 5              # "çevre" = 5x5 bölge
    protect_d0: float = 0.06           # ton farkı bunun altında: koruma yok (ρ = 0)
    protect_d1: float = 0.18           # ton farkı bunun üstünde: tam koruma (ρ = 1)

    # 5. Yumuşatma
    smooth_kernel: int = 3             # komşu ortalaması penceresi (bölge cinsinden, tek sayı)

    # 6b. Kırmızı taşmasını önleme (web sitesi için; deneylerde kapalı)
    red_q_dark: float = 1.4            # koyu/orta, dokulu yerlerde R, (G+B)/2'yi en fazla 1,4 kat geçebilir
    red_q_bright: float = 0.85         # parlak yerlerde ve açık suda R, min(G,B)'nin 0,85'ini geçemez

    # 6c. Sis perdesini kaldırma (web sitesi için; deneylerde varsayılan kapalı)
    dehaze_lo: float = 1.0             # her kanalın en karanlık %1'i "perde" sayılır
    dehaze_hi: float = 99.5            # en parlak %0,5 beyaza yayılır
    dehaze_strength: float = 1.0       # 1 = tam etki, 0 = hiç (uyarlanır modda: EN BÜYÜK şiddet)
    dehaze_color_boost: float = 1.3    # sis giderme rengi en fazla 1,3 kat canlandırır

    # 6c. Uyarlanır sis giderme: şiddet fotoğrafın ne kadar puslu olduğuna göre seçilir
    #   pus oranı h = perde / en parlak düzey (p99)     (0 = hiç perde yok, 1 = her yer perde)
    #   şiddet = dehaze_min + (dehaze_strength - dehaze_min) · smoothstep(haze_h0, haze_h1, h)
    #   Parlaklık aralığı (p99 - p1) çok darsa (düz gri, tek renk) güvenilir siyah/beyaz noktası
    #   bulunamaz; şiddet range_r0 → range_r1 arasında sıfıra iner.
    dehaze_adaptive: bool = True
    dehaze_min: float = 0.10           # zaten net bir fotoğrafa uygulanacak en küçük şiddet
    haze_h0: float = 0.10              # pus oranı bunun altında: "net"
    haze_h1: float = 0.50              # bunun üstünde: "yoğun puslu" (en büyük şiddet)
    range_r0: float = 0.03             # parlaklık aralığı bunun altında: sis giderme hiç yok
    range_r1: float = 0.10             # bunun üstünde: aralık güvenilir
    haze_source: str = "gb"            # perde tahmini: "gb" (yeşil-mavi, kırmızıdan bağımsız) / "rgb" (eski)
    haze_contrast_lo: float = 0.06     # yerel kontrast (bölge std ortancası) bunun altında: pus tahmini aynen
    haze_contrast_hi: float = 0.12     # bunun üstünde: dokular net, pus tahmini haze_contrast_cut oranında azalır
    haze_contrast_cut: float = 0.5
    # Sis şiddeti fotoğrafın genel düzeltme ihtiyacına da bağlanır (iyi bölge maskesinin ortalaması):
    #   şiddet = şiddet · [(1 - dehaze_need_link) + dehaze_need_link · ort(maske)]
    # Fotoğrafın çoğu zaten iyiyse sis giderme hafifler; yine de tüm fotoğrafa tek şiddet uygulanır.
    dehaze_need_link: float = 0.7      # 0 = bağlantı yok
    # 6d. Kaybolmuş kanal koruması (her modda açık; UIEB'de hiç tetiklenmez, deney sonuçları aynı kalır)
    #   kayıp payı = 1 - smoothstep(lost_c0, lost_c1, en küçük(ortanca G, ortanca B))
    #   renk payı  = 1 - (1 - lost_color_keep) · kayıp payı ;  sonuç = L + renk payı · (renk - L)
    use_lost_guard: bool = True
    # Açık su koruması (görsel modda açık): düz su bölgelerinde sıkıştırma (JPEG) kareleri CLAHE ile
    # büyüyordu. CLAHE miktarı × (1 - clahe_water_cut · su); ayrıca su bölgesinde kenar koruyucu
    # yumuşatma (bilateral, cv2 destek olarak), payı = denoise_water · su. 0 = kapalı.
    clahe_water_cut: float = 0.0
    denoise_water: float = 0.0
    lost_c0: float = 0.02
    lost_c1: float = 0.06
    lost_color_keep: float = 0.35
    # 6e. Kırmızı kanal telafisi (yalnızca görsel mod; ayrıntı redcomp.py). Kırmızısı neredeyse hiç
    #   olmayan yeşil/turkuaz fotoğraflarda kırmızı yeşilden tamamlanır (Ancuti ve ark. 2018).
    #   R̄/Ḡ ≥ red_comp_r1 → dokunma, ≤ red_comp_r0 → tam telafi.
    use_red_comp: bool = False
    red_comp_r0: float = 0.10
    red_comp_r1: float = 0.25
    red_comp_tint: float = 0.25        # sonuçta kalan su rengi payı (0 = tamamen gri, 1 = telafisiz)
    red_comp_sat: float = 1.25         # telafi sonrası renk canlılığı çarpanı
    red_comp_bright: float = 1.08      # ortalama parlaklık hedefi = orijinal × bu

    # 7. Destekleyici iyileştirme
    clahe_clip: float = 1.0
    clahe_tile: int = 8

    # 7. Adaptif CLAHE: her bölge için "ne kadar CLAHE" kararını bizim kural verir
    #   L_son = (1 - a) · L + a · L_CLAHE,   a = a_max · ihtiyaç · karanlık_freni · gürültü_freni
    clahe_amount_max: float = 0.8      # a'nın en büyük değeri (çok soluk ve aydınlık bölge)
    contrast_lo: float = 0.04          # bölge kontrastı (parlaklık std) bunun altında: tam ihtiyaç
    contrast_hi: float = 0.14          # bunun üstünde: ihtiyaç yok (zaten net)
    dark_lo: float = 0.06              # bölge bundan karanlıksa CLAHE çok kısılır
    dark_hi: float = 0.25              # bundan aydınlıksa karanlık freni yok
    noise_lo: float = 0.35             # gürültü / kontrast oranı bunun üstündeyse fren başlar
    noise_hi: float = 0.80             # bunun üstünde en güçlü fren
    denoise: bool = False
    sharpen_amount: float = 0.2        # uyarlanır modda: EN BÜYÜK keskinleştirme (dokulu, temiz yer)
    sharpen_sigma: float = 1.0

    # 8. İyi bölgeleri koruma (son aşama): her bölgenin "işlem ihtiyacı" ORİJİNAL fotoğraftan ölçülür
    #   ihtiyaç = max(renk ağırlığı w, parlaklık ihtiyacı, kontrast ihtiyacı (keep_contrast_lo/hi))
    #   maske   = smoothstep(0, keep_t1, ihtiyaç)      (0 = orijinali koru, 1 = sonucu kullan)
    #   son     = (1 - maske) · orijinal + maske · sonuç
    # keep_t1 küçük tutulur: yalnızca ihtiyacı neredeyse SIFIR olan bölgeler korunur;
    # böylece w zaten kazançta kullanıldığı için iki kez sayılmaz.
    keep_t1: float = 0.25
    # Maskedeki kontrast ihtiyacı CLAHE'ninkinden daha "sabırlı": yalnızca gerçekten düz/soluk bölge
    # (std(L) < 0,03 tam ihtiyaç, > 0,08 ihtiyaç yok) işlem ister. Doğal bir bölgenin std'si ≈ 0,10'dur.
    keep_contrast_lo: float = 0.03
    keep_contrast_hi: float = 0.08

    # 4b. Global harmanlama (2. ayar turu)
    # Bozulma skoru s kareler arasında az değişiyorsa (her yer aynı bozuk ya da her yer iyi)
    # bölgesel katsayılar tüm-fotoğraf (global) katsayılarına doğru çekilir.
    #   yayılım = std(s)  →  β = smoothstep(blend_s0, blend_s1, yayılım)
    #   β = 0: tamamen global,  β = 1: tamamen bölgesel
    blend_s0: float = 0.15
    blend_s1: float = 0.30

    # Ablasyon anahtarları (deneylerde kapatılıp açılır)
    use_weight: bool = True            # False → her bölgede w = 1 ("gereksiz işlem yapmama" kapalı)
    use_smoothing: bool = True
    use_postprocess: bool = True
    use_global_blend: bool = True      # False → harmanlama yok (1. turdaki sürüm)
    use_dehaze: bool = False           # True → 6a ve 6c açık (web sitesindeki "görsel mod")
    use_red_guard: bool = False        # True → 6b açık
    use_dynamic_red: bool = True       # False → kırmızıya sabit sınır (ablasyon: "sabit_kirmizi")
    use_color_protect: bool = True     # False → doğal renk koruma yok (ablasyon: "korumasiz")
    use_adaptive_clahe: bool = True    # False → her yere aynı CLAHE (ablasyon: "sabit_clahe")
    use_clahe: bool = True             # False → YALNIZCA CLAHE kapalı (keskinleştirme açık; "clahesiz")
    use_adaptive_sharpen: bool = True  # False → her yere aynı keskinleştirme ("sabit_keskin")
    use_final_red_cap: bool = True     # False → kırmızı sınırı yalnızca bölgede ("son_sinirsiz")
    use_keep_mask: bool = True         # False → iyi bölge koruma maskesi yok ("maskesiz")
    gamma_mode: str = "kanal"          # "kanal": her kanala ayrı γ (eski) / "parlaklik": renk oranı korunur
    force_global: bool = False         # True → β = 0'a zorlanır (karşılaştırma: "global_adaptif")

    def to_visual(self) -> "Params":
        """Bu ayarların 'görsel mod' hâli: kırmızı freni + su haritası, sis giderme, hafif kontrast,
        açık su koruması (düz suda daha az CLAHE + yumuşatma).

        Deneyde seçilen ayarların üstüne yalnızca görsel mod anahtarları eklenir; böylece web
        sitesinde gösterilen yöntem ile deneyde ölçülen "gorsel_mod" sütunu aynı yöntemdir.
        """
        # sharpen_amount 0.25 → 0.10: 60 fotoğrafta yeni kırpılma %0,71 → %0,34, kırmızının sıfıra
        # kırpıldığı pikseller yarıya indi; renk canlılığı (UCIQE) yalnızca 0,337 → 0,335.
        return self.with_(use_dehaze=True, use_red_guard=True, dehaze_strength=0.8, dehaze_hi=99.8,
                          clahe_clip=1.5, sharpen_amount=0.10, clahe_water_cut=0.7, denoise_water=0.5,
                          use_red_comp=True)

    @classmethod
    def visual(cls) -> "Params":
        """Varsayılan ayarların görsel mod hâli (web sitesi)."""
        return cls().to_visual()

    def with_(self, **changes) -> "Params":
        """Bazı alanları değiştirilmiş yeni bir kopya döndürür."""
        return replace(self, **changes)


def save_params(p: Params, path: str | Path) -> Path:
    """Ayarları okunur bir JSON dosyasına yazar."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(p), indent=4, ensure_ascii=False), encoding="utf-8")
    return path


def load_params(path: str | Path) -> Params:
    """JSON dosyasından ayarları okur.

    JSON'da demet (tuple) olmadığı için listeler demete geri çevrilir. Dosyada artık var olmayan
    bir ayar adı geçerse atlanır; dosyada olmayan ayarlar varsayılan değerinde kalır.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    known = {f.name for f in fields(Params)}
    clean = {k: tuple(v) if isinstance(v, list) else v for k, v in data.items() if k in known}
    return Params(**clean)
