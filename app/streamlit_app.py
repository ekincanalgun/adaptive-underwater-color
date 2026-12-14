"""Web arayüzü: herkes kendi su altı fotoğrafını yükleyip iyileştirebilir.

Yerelde çalıştırma (repo klasöründe, sanal ortam açıkken):
    streamlit run app/streamlit_app.py

Sayfanın bölümleri:
    - Başlık (sade "bilimsel dergi" görünümü, derinlik-renk şeridi) ve yan panel (ayarlar)
    - 1 Fotoğraf: birden fazla fotoğraf yüklenebilir; hiç fotoğraf yoksa örnek fotoğraflar denenebilir
    - 2 Sonuç: önce/sonra yan yana (en büyük alan) + puan kartları
    - 3 İndirme: seçilen fotoğraf tam boyutta; birden fazla fotoğraf varsa hepsi tek ZIP içinde
    - 4 Ayrıntılar: sekmeler (bölge haritası, renk dağılımı, nasıl çalışır)

Yüklenen fotoğraflar diske kaydedilmez; yalnızca bellekte işlenir ve sayfa kapanınca kaybolur.
"""
import io
from html import escape as html_escape
import sys
import time
import zipfile
from dataclasses import replace
from pathlib import Path

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from uwenhance import Params, decode_image, encode_image, enhance, enhance_auto, enhance_split, load_params  # noqa: E402
from uwenhance.image_io import resize_max_side  # noqa: E402
from uwenhance.metrics import new_clipping_ratio, uciqe  # noqa: E402
from uwenhance.viz import report_figure  # noqa: E402

# Deney betiği (scripts/run_experiments.py) ayarladığı değerleri results/secilen_ayarlar.json'a yazar.
# Dosya varsa site o ayarları kullanır; yoksa config.py'deki varsayılanlar kullanılır.
# Böylece raporda ölçülen ayarlarla sitede görülen sonuç aynı olur.
SETTINGS_FILE = ROOT / "results" / "secilen_ayarlar.json"


def load_settings() -> tuple[Params, str, str]:
    """(sade ayarlar, kaynak açıklaması, önbellek anahtarı)."""
    if SETTINGS_FILE.exists():
        try:
            return (load_params(SETTINGS_FILE), "deneyde seçilen ayarlar (results/secilen_ayarlar.json)",
                    str(SETTINGS_FILE.stat().st_mtime))
        except (ValueError, TypeError) as err:   # bozuk dosya: siteyi çökertme, varsayılana dön
            return Params(), f"varsayılan ayarlar (ayar dosyası okunamadı: {err})", "bozuk"
    return Params(), "varsayılan ayarlar (config.py; henüz deney çalıştırılmadı)", "varsayilan"


P_PLAIN, SETTINGS_SOURCE, SETTINGS_KEY = load_settings()   # deneylerde ölçülen sade ayarlar
P_VISUAL = P_PLAIN.to_visual()   # aynı ayarlar + sis giderme + kırmızı freni (CLAHE 1,5, keskinlik 0,25)
FORMATS = {"PNG (kayıpsız)": "png", "JPEG (küçük dosya)": "jpeg", "TIFF (kayıpsız)": "tiff"}
MIME = {"png": "image/png", "jpeg": "image/jpeg", "tiff": "image/tiff"}
EXT = {"png": "png", "jpeg": "jpg", "tiff": "tiff"}
PREVIEW_SIDE = 1280   # ekranda gösterilen boyut (indirilen dosya tam boyuttadır)
ZIP_LIMIT = 12        # "hepsini indir" en fazla bu kadar fotoğrafı işler
EXAMPLE_DIR = Path(__file__).resolve().parent / "ornekler"
EXAMPLES = {           # dosya adı → ekranda görünen ad
    "mercan.jpg": "Yeşil sudaki mercanlar",
    "dalgic.jpg": "Dalgıç ve amfora",
    "sisli-resif.jpg": "Sisli resif",
    "bulanik-dip.jpg": "Bulanık deniz dibi",
}


# ---------------------------------------------------------------------------
# Görünüm (CSS): sade, "bilimsel dergi" görünümü. Renkler .streamlit/config.toml'daki temayla uyumlu.
#
# Benzetme: Streamlit bize hazır mobilyalı bir oda veriyor (düğmeler, kutular, sekmeler).
# Bu CSS o odanın boyası: mobilyaların yerini değiştirmiyor, sadece rengini ve çizgilerini.
# Bu yüzden CSS bozulsa bile site çalışmaya devam eder.
#
# Tasarım kuralları (bilerek az şey kullanıyoruz):
#   - kâğıt rengi zemin, siyaha yakın yazı, başlıklar tırnaklı (serif) yazı tipiyle
#   - tek vurgu rengi: koyu deniz yeşili (#0f5c6e); "sonra" etiketi için kiremit kırmızısı (#b5482f),
#     çünkü yöntemin geri getirdiği renk kırmızı
#   - renk geçişi (gradient), parlama, gölge, emoji yok; ayırıcı olarak ince çizgiler
#   - sayılar eşit genişlikli (mono) yazı tipiyle, tablo gibi okunsun
# ---------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root {
    --paper: #f6f4ef; --paper-2: #ebe7de; --ink: #1c1c1c; --ink-2: #555049; --rule: #d6d0c4;
    --accent: #0f5c6e; --accent-soft: #e2eeee; --sea: #2b6f9e; --brick: #b5482f; --brick-soft: #f6e4dc;
    --serif: 'Source Serif 4', Georgia, serif; --sans: 'IBM Plex Sans', system-ui, sans-serif;
    --mono: 'IBM Plex Mono', ui-monospace, monospace;
}
.stApp {font-family: var(--sans); color: var(--ink);}
.block-container {padding-top: 2.6rem; padding-bottom: 3rem; max-width: 1120px;}
h1, h2, h3, h4, .masthead h1, .sec h3, .step-card h4 {font-family: var(--serif) !important; font-weight: 600 !important; color: var(--ink); letter-spacing: 0 !important;}
header[data-testid="stHeader"] {background: transparent;}
[data-testid="stAppDeployButton"], [data-testid="stDecoration"] {display: none;}

/* ---- Yan panel ---- */
section[data-testid="stSidebar"] {background: #e4ecea; border-right: 1px solid #c9d8d6;}
.brand {font-family: var(--serif); font-size: 1.15rem; font-weight: 600; color: var(--ink); margin: 0 0 4px 0;}
.brand-sub {font-size: 0.8rem; color: var(--ink-2); margin: 0 0 14px 0; padding-bottom: 14px; border-bottom: 1px solid var(--rule);}
.side-title {
    font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
    color: var(--accent); margin: 18px 0 6px 0;
}

/* ---- Sayfa başı (makale başlığı gibi) ---- */
.masthead {border-top: 4px solid var(--accent); padding-top: 14px; margin-bottom: 2rem;}
.masthead .meta {
    display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px;
    font-size: 0.78rem; letter-spacing: 0.06em; text-transform: uppercase; color: var(--ink-2);
}
.masthead h1 {font-size: 2.55rem; line-height: 1.15; margin: 18px 0 14px 0; padding: 0; max-width: 860px;}
.masthead .lede {font-size: 1.08rem; line-height: 1.65; color: #34302b; max-width: 760px; margin: 0;}
.figure {margin: 26px 0 0 0; max-width: 640px;}
.figure .bar {display: flex; height: 14px; border: 1px solid var(--ink);}
.figure .bar span {flex: 1;}
.figure .ticks {display: flex; justify-content: space-between; font-family: var(--mono); font-size: 0.72rem; color: var(--ink-2); margin-top: 4px;}
.figure .cap {font-size: 0.85rem; color: var(--ink-2); margin-top: 8px; line-height: 1.5;}
.figure .cap b, .cap b {color: var(--ink); font-weight: 600;}

/* ---- Bölüm başlıkları: "1. Fotoğraf" gibi, altında ince çizgi ---- */
.sec {display: flex; align-items: baseline; gap: 12px; margin: 2.4rem 0 1rem 0;}
.sec .n {font-family: var(--mono); font-size: 0.85rem; color: #fff; background: var(--accent); padding: 2px 8px; border-radius: 3px; align-self: center;}
.sec h3 {margin: 0; padding: 0; font-size: 1.5rem;}
.sec small {color: var(--ink-2); font-size: 0.9rem; margin-left: auto; text-align: right;}
.note {color: var(--ink-2); font-size: 0.92rem; margin: 1.2rem 0 0.6rem 0;}

/* ---- Yükleme alanı ---- */
[data-testid="stFileUploaderDropzone"] {background: var(--accent-soft); border: 1px dashed var(--accent); border-radius: 4px; padding: 22px;}
[data-testid="stFileUploaderDropzone"]:hover {border-color: var(--accent);}

/* ---- Fotoğraflar ve alt yazıları ---- */
div[data-testid="stImage"] img {border-radius: 2px;}
.ex-label {font-size: 0.88rem; color: var(--ink); margin: 2px 0 8px 0;}
.ex-label span {font-family: var(--mono); color: var(--ink-2); margin-right: 6px;}
.pair-tag {
    font-size: 0.75rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
    color: var(--sea); margin-bottom: 6px; padding-left: 8px; border-left: 3px solid var(--sea);
}
.pair-tag.after {color: var(--brick); border-left-color: var(--brick);}

/* ---- Sonuç başlığı ---- */
.result-head {font-size: 0.88rem; color: var(--ink-2); margin: 0 0 14px 0;}
.result-head .file {font-family: var(--mono); color: var(--ink); font-weight: 500; margin-right: 10px;}
.result-head .sep {margin: 0 8px; color: var(--rule);}
.mode-badge {
    border-left: 3px solid var(--accent); background: var(--accent-soft); padding: 10px 14px; margin: 18px 0 18px 0;
    font-family: var(--serif); font-size: 1.05rem; color: var(--ink);
}

/* ---- Puanlar: kart değil, tablo satırı gibi ---- */
div[data-testid="stMetric"] {background: #fbfaf7; border: 1px solid var(--rule); border-top: 3px solid var(--accent); border-radius: 0 0 4px 4px; padding: 10px 14px 6px 14px;}
div[data-testid="stMetricLabel"] p {font-size: 0.8rem; color: var(--ink-2);}
div[data-testid="stMetricValue"] {font-family: var(--mono); font-weight: 500; font-size: 1.7rem; color: var(--ink);}

/* ---- Sekmeler: altı çizili düz yazı. Eski ve yeni Streamlit sürümlerinin ikisinde de çalışır ---- */
div[role="tablist"] {gap: 6px; border: none !important; box-shadow: none !important;}
div[role="tablist"] [role="tab"] {padding: 6px 0; background: transparent; border: none !important; border-radius: 0; margin: 0;}
div[role="tablist"] [role="tab"] p {color: var(--ink-2); font-size: 0.95rem;}
div[role="tablist"] [role="tab"] {padding: 6px 12px !important; border-radius: 3px !important;}
div[role="tablist"] [role="tab"][aria-selected="true"] {background: var(--accent) !important;}
div[role="tablist"] [role="tab"][aria-selected="true"] p {color: #fff; font-weight: 600;}
div[role="tablist"]::before, div[role="tablist"]::after, [role="tab"]::before, [role="tab"]::after,
.react-aria-SelectionIndicator, div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] {display: none !important;}
/* Sekmeler farklı yükseklikte; kısa sekmeye geçince sayfa kısalıp yukarı zıplıyordu.
   Her sekmeye en az bir ekran boyu yer ayırınca sayfa boyu sabit kalır. */
div[role="tabpanel"] {padding-top: 16px; min-height: max(720px, 80vh);}
[data-testid="stHeaderActionElements"], .sec a {display: none !important;}

/* ---- Açılır kutular, bilgi kutuları, düğmeler ---- */
div[data-testid="stExpander"] details {background: transparent; border: 1px solid var(--rule); border-radius: 4px;}
div[data-testid="stAlert"] {border-radius: 4px;}
.stButton button, .stDownloadButton button {border-radius: 4px; font-weight: 500; box-shadow: none;}
.stButton button[kind="secondary"], .stDownloadButton button[kind="secondary"] {background: transparent; border: 1px solid #a9a191; color: var(--ink);}
.stButton button[kind="secondary"]:hover {border-color: var(--ink); color: var(--ink);}
.stButton button[kind="primary"], .stDownloadButton button[kind="primary"] {background: var(--accent); border: 1px solid var(--accent); color: #fff;}
.stButton button[kind="primary"]:hover, .stDownloadButton button[kind="primary"]:hover {background: #0b4756; border-color: #0b4756; color: #fff;}
.download-box {font-size: 0.92rem; color: var(--ink-2); margin-bottom: 12px;}
.download-box b {color: var(--ink); font-weight: 600;}

/* ---- "Nasıl çalışır?" adımları: numaralı liste gibi ---- */
.step-card {border-top: 4px solid var(--accent); background: #fbfaf7; padding: 12px 14px; height: 100%;}
.step-card.c1 {border-top-color: #c8553d;} .step-card.c2 {border-top-color: #d9a23b;}
.step-card.c3 {border-top-color: #4f9a86;} .step-card.c4 {border-top-color: #2b5d8f;}
.step-card .num {font-family: var(--mono); color: var(--accent); font-size: 0.9rem; margin-bottom: 4px;}
.step-card h4 {margin: 0 0 6px 0; padding: 0; font-size: 1.08rem;}
.step-card p {margin: 0; color: #45403a; font-size: 0.92rem; line-height: 1.55;}


@media (max-width: 760px) {.masthead h1 {font-size: 1.9rem;} .sec small {display: none;}}
</style>
"""

# Şekil 1: suyun hangi rengi hangi derinlikte yuttuğunu gösteren düz renk şeridi (geçiş değil, basamak).
# Değerler yaklaşık; amaç "önce kırmızı kaybolur" fikrini tek bakışta göstermek.
_DEPTH_STEPS = ["#c8553d", "#d9823b", "#d8b84a", "#8fae5a", "#4f9a86", "#3c7fa3", "#2b5d8f", "#1e3e6b"]
_DEPTH_BAR = "".join(f'<span style="background:{c}"></span>' for c in _DEPTH_STEPS)

HERO = f"""
<div class="masthead">
  <h1>Su altı fotoğraflarında bölgesel renk düzeltme</h1>
  <p class="lede">Fotoğraf 64 bölgeye ayrılır; yalnızca bozuk bölgeler, bozulduğu kadar düzeltilir.</p>
  <div class="figure">
    <div class="bar">{_DEPTH_BAR}</div>
    <div class="ticks"><span>0 m</span><span>5 m</span><span>10 m</span><span>20 m</span><span>30 m+</span></div>
    <div class="cap">Derine inildikçe önce kırmızı kaybolur.</div>
  </div>
</div>
"""


def section(num: int | str, title: str, sub: str = "") -> None:
    """Numaralı bölüm başlığı (1. Fotoğraf, 2. Sonuç, ...). Sayfayı makale gibi adım adım okunur kılar."""
    small = f"<small>{sub}</small>" if sub else ""
    st.markdown(f'<div class="sec"><span class="n">{num}.</span><h3>{title}</h3>{small}</div>',
                unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Hesaplama (önbellekli: aynı fotoğraf ikinci kez hesaplanmaz)
# ---------------------------------------------------------------------------
def channel_histograms(img: np.ndarray, bins: int = 64) -> pd.DataFrame:
    """Her renk kanalı için parlaklık dağılımı (yüzde olarak). Grafik için uzun tablo döndürür."""
    edges = np.linspace(0.0, 1.0, bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    rows = []
    for i, kanal in enumerate(["Kırmızı", "Yeşil", "Mavi"]):
        counts, _ = np.histogram(np.clip(img[..., i], 0, 1), bins=edges)
        share = counts / max(counts.sum(), 1) * 100
        rows.append(pd.DataFrame({"parlaklik": centers * 255, "oran": share, "kanal": kanal}))
    return pd.concat(rows, ignore_index=True)


@st.cache_data(show_spinner=False, max_entries=8)
def process(data: bytes, visual: bool, waterline: float | str | None = "otomatik",
            settings_key: str = SETTINGS_KEY) -> dict:
    """Fotoğrafı okur, iyileştirir, karşılaştırma ve puanları hazırlar.

    Analiz 640 px'lik kopyada yapılır, düzeltme orijinal boyutta (en fazla output_max_side) uygulanır.
    Ekranda küçültülmüş önizleme gösterilir; indirme butonu tam boyutlu sonucu verir.
    waterline: "otomatik" = su yüzeyini kendisi arar; None = tamamen su altı;
               sayı = elle seçilen su yüzeyi (üstten oran).
    settings_key yalnızca önbellek içindir: ayar dosyası değişince eski sonuçlar kullanılmaz.
    """
    P = P_VISUAL if visual else P_PLAIN
    img = decode_image(data, P.output_max_side)
    t0 = time.perf_counter()
    found = None
    if waterline == "otomatik":
        res, found = enhance_auto(img, P)
    elif waterline is None:
        res = enhance(img, P)
    else:
        res = enhance_split(img, P, waterline)
    seconds = time.perf_counter() - t0
    small_in = resize_max_side(img, P.max_side)
    small_out = resize_max_side(res.output, P.max_side)
    preview_in = resize_max_side(img, PREVIEW_SIDE)
    preview_out = resize_max_side(res.output, PREVIEW_SIDE)
    # Önbellekte büyük haritaları tutmamak için sonucun hafif bir kopyası (rapor görseli için yeterli)
    slim = replace(res, output=preview_out, corrected=preview_out,
                   gain_map=np.empty(0, np.float32), gamma_map=np.empty(0, np.float32))
    return {
        "original": preview_in,
        "output": preview_out,
        # Tam boyutlu sonuç 0-255 tamsayı olarak tutulur (ondalıklı sayıya göre 4 kat az bellek)
        "full_output": np.clip(res.output * 255.0 + 0.5, 0, 255).astype(np.uint8),
        "size": f"{img.shape[1]} × {img.shape[0]}",
        "beta": res.beta,
        # β ≈ 0 ise bütün fotoğrafa tek ayar uygulanır; "dokunulmayan bölge" anlamını yitirir
        # İşlem maskesi < 0,5: düzeltmeye az ihtiyaç duyduğu için düşük düzeltme uygulanan bölgeler
        "kept": None if res.keep is None else int((res.keep < 0.5).sum()),
        "dehaze": res.dehaze,
        "haze": res.haze,
        "lost": res.lost,
        "red_comp": res.red_comp,             # kırmızı telafisi alan bölge payı (görsel mod)
        "top_frac": res.top / img.shape[0],   # bölge haritası yalnızca su altı parçası için
        "found": found,                       # otomatik bulunan su yüzeyi (üstten oran) ya da None
        "new_clip": new_clipping_ratio(small_in, small_out),
        "regions": int(res.correction.weight.size),
        "uciqe_before": uciqe(small_in),
        "uciqe_after": uciqe(small_out),
        "hist_before": channel_histograms(small_in),
        "hist_after": channel_histograms(small_out),
        "seconds": seconds,
        "result": slim,
    }


@st.cache_data(show_spinner=False, max_entries=8)
def encoded(data: bytes, visual: bool, fmt: str, waterline: float | str | None = "otomatik") -> bytes:
    """Tam boyutlu sonucu seçilen dosya biçimine çevirir (önbellekli; her tıklamada yeniden yapılmaz)."""
    full = process(data, visual, waterline)["full_output"]
    return encode_image(full.astype(np.float32) / 255.0, fmt)


@st.cache_data(show_spinner=False)
def thumbnail(path: str, width: int = 480, height: int = 320) -> np.ndarray:
    """Örnek fotoğrafın ortasından 3:2 oranında bir parça keser; böylece kartlar aynı boyda olur."""
    img = decode_image(Path(path).read_bytes())
    h, w = img.shape[:2]
    target = width / height
    if w / h > target:            # fazla geniş: yanlardan kes
        new_w = int(h * target)
        x0 = (w - new_w) // 2
        img = img[:, x0:x0 + new_w]
    else:                         # fazla uzun: üstten ve alttan kes
        new_h = int(w / target)
        y0 = (h - new_h) // 2
        img = img[y0:y0 + new_h]
    return resize_max_side(img, width)


def mode_text(beta: float) -> str:
    """β değerini kullanıcıya anlaşılır bir cümleyle anlatır."""
    if beta < 0.05:
        return "Fotoğrafın her yeri benzer şekilde bozuk; tüm fotoğrafa tek bir ayar uygulandı."
    if beta > 0.95:
        return "Bozulma bölgeden bölgeye değişiyor; her bölge kendi durumuna göre ayrı düzeltildi."
    return f"Karışık durum: düzeltmenin %{beta * 100:.0f} kadarı bölgesel, kalanı tek ayar."


# ---------------------------------------------------------------------------
# Görsel parçalar
# ---------------------------------------------------------------------------
def side_by_side(left: np.ndarray, right: np.ndarray,
                 left_label: str = "Önce", right_label: str = "Sonra") -> None:
    """İki fotoğrafı tam hâlleriyle (kırpmadan, aynı boyutta) yan yana gösterir.

    Her fotoğrafın üzerine gelince sağ üstte çıkan düğmeyle tam ekranda da açılabilir.
    """
    c1, c2 = st.columns(2, gap="small")
    with c1:
        st.markdown(f'<div class="pair-tag">{left_label}</div>', unsafe_allow_html=True)
        st.image(left, clamp=True, width="stretch")
    with c2:
        st.markdown(f'<div class="pair-tag after">{right_label}</div>', unsafe_allow_html=True)
        st.image(right, clamp=True, width="stretch")


def histogram_chart(df: pd.DataFrame, title: str, y_max: float) -> alt.Chart:
    """Tek bir fotoğrafın kırmızı/yeşil/mavi dağılım çizgileri (iki grafik aynı y ölçeğini kullanır)."""
    colors = alt.Scale(domain=["Kırmızı", "Yeşil", "Mavi"], range=["#b5482f", "#4f7d3a", "#2f5d8a"])
    return (
        alt.Chart(df, title=title)
        .mark_line(strokeWidth=2, interpolate="monotone")
        .encode(
            x=alt.X("parlaklik:Q", title="Parlaklık (0 = siyah, 255 = en parlak)",
                    scale=alt.Scale(domain=[0, 255]), axis=alt.Axis(grid=False)),
            y=alt.Y("oran:Q", title="Piksellerin yüzdesi", scale=alt.Scale(domain=[0, y_max]),
                    axis=alt.Axis(gridOpacity=0.35)),
            color=alt.Color("kanal:N", scale=colors, title=None, legend=alt.Legend(orient="top", direction="horizontal")),
            tooltip=[alt.Tooltip("kanal:N", title="Kanal"),
                     alt.Tooltip("parlaklik:Q", title="Parlaklık", format=".0f"),
                     alt.Tooltip("oran:Q", title="Yüzde", format=".2f")],
        )
        .properties(height=280, background="transparent")
        .configure_axis(labelColor="#555049", titleColor="#555049", gridColor="#e2ddd2", domainColor="#1c1c1c",
                        tickColor="#1c1c1c", labelFont="IBM Plex Mono", titleFont="IBM Plex Sans")
        .configure_title(color="#1c1c1c", fontSize=13, anchor="start")
        .configure_legend(labelColor="#1c1c1c", labelFont="IBM Plex Sans")
        .configure_view(stroke=None)
    )


def step_cards(steps: list[tuple[str, str]]) -> None:
    """Numaralı küçük kartlar (ör. 'Nasıl çalışır?' adımları)."""
    cols = st.columns(len(steps))
    for i, (col, (head, body)) in enumerate(zip(cols, steps), start=1):
        col.markdown(f'<div class="step-card c{i}"><div class="num">{i}</div><h4>{head}</h4><p>{body}</p></div>',
                     unsafe_allow_html=True)


# Bölge haritası (matplotlib) normalde bembeyaz zeminlidir; sayfanın kâğıt rengiyle uyumlu olsun diye
# grafiği çizerken geçici olarak aynı zemin rengi kullanılır. Benzetme: resmi duvarla aynı renk paspartuya koymak.
PAPER_PLOT = {"figure.facecolor": "#f6f4ef", "axes.facecolor": "#f6f4ef", "savefig.facecolor": "#f6f4ef",
              "text.color": "#1c1c1c"}


HOW_STEPS = [
    ("Bölgelere ayır", "Fotoğraf 8 × 8 = 64 kareye bölünür. Her karenin renk ortalaması ölçülür."),
    ("Bozulmayı ölç", "Kare ne kadar maviye ya da yeşile kaymış? Çevresinden farklı renkte bir nesne mi? "
                      "Buna göre 0 ile 1 arasında bir puan alır."),
    ("Gerektiği kadar düzelt", "Bozuk karelerde kırmızı geri getirilir, iyi karelere dokunulmaz. "
                               "Kare sınırları yumuşatılır ki ek yeri görünmesin."),
    ("Son rötuş", "Kırmızısı neredeyse hiç kalmamış bölgelerde kırmızı, yeşil kanaldan tamamlanır. "
                  "Soluk yerlere bölgeye göre kontrast eklenir, sis perdesi pusa göre kaldırılır. "
                  "Az düzeltme isteyen bölgelere düşük düzeltme uygulanır."),
]


# ---------------------------------------------------------------------------
# Sayfa
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Su Altı Renk Düzeltme", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(HERO, unsafe_allow_html=True)

with st.sidebar:
    st.markdown('<div class="brand">Su altı renk düzeltme</div>'
                '<div class="brand-sub">Bölgesel yöntem</div>', unsafe_allow_html=True)
    st.markdown('<div class="side-title">Ayarlar</div>', unsafe_allow_html=True)
    visual = st.toggle("Görsel mod (önerilir)", value=True,
                       help="Açıkken sis perdesi kaldırılır, kırmızının pembeye taşması frenlenir, kırmızısı "
                            "neredeyse hiç olmayan yeşil/turkuaz bölgelerde kırmızı yeşilden tamamlanır. "
                            "Kapalıyken deneylerde ölçtüğümüz sade ayarlar kullanılır.")
    st.caption("Görsel mod göze en güzel sonucu verir. Sade mod, rapordaki PSNR/SSIM "
               "sonuçlarını üreten ayarlardır.")
    st.caption(f"Kullanılan ayarlar: **{SETTINGS_SOURCE}**")
    fmt_label = st.radio("İndirme biçimi", list(FORMATS), index=0)
    fmt = FORMATS[fmt_label]
    st.markdown('<div class="side-title">Gizlilik</div>', unsafe_allow_html=True)
    st.caption("Yüklediğiniz fotoğraflar hiçbir yere kaydedilmez; yalnızca bu sayfa açıkken bellekte işlenir.")
    st.markdown('<div class="side-title">Boyut</div>', unsafe_allow_html=True)
    st.caption("Analiz 640 piksellik küçük bir kopyada yapılır, düzeltme fotoğrafın kendi boyutunda "
               "uygulanır (uzun kenar en fazla 3000 piksel).")

section(1, "Fotoğraf")
uploads = st.file_uploader(
    "Su altı fotoğraflarınızı yükleyin (birden fazla seçebilirsiniz)", label_visibility="collapsed",
    type=["jpg", "jpeg", "png", "tif", "tiff", "bmp"],
    accept_multiple_files=True,
    help="Fotoğraflar yalnızca bu oturumda, bellekte işlenir; hiçbir yere kaydedilmez.",
)

# Kaynak listesi: (ad, bayt). Yükleme varsa o, yoksa seçilen örnek fotoğraf kullanılır.
items: list[tuple[str, bytes]] = [(u.name, u.getvalue()) for u in uploads or []]
available_examples = [(f, label) for f, label in EXAMPLES.items() if (EXAMPLE_DIR / f).exists()]

if not items:
    if available_examples:
        st.markdown('<p class="note">Ya da bir örnek seçin:</p>', unsafe_allow_html=True)
        cols = st.columns(len(available_examples))
        for k, (col, (fname, label)) in enumerate(zip(cols, available_examples), start=1):
            col.image(thumbnail(str(EXAMPLE_DIR / fname)))
            col.markdown(f'<div class="ex-label"><span>({chr(96 + k)})</span>{label}</div>', unsafe_allow_html=True)
            # on_click: düğmeye basılınca sayfa yeniden çizilmeden ÖNCE seçimi kaydeder,
            # böylece seçilen örneğin düğmesi hemen mavi görünür
            col.button("Bu örneği kullan", key=f"ornek_{fname}", width="stretch",
                       type="primary" if st.session_state.get("ornek") == fname else "secondary",
                       on_click=st.session_state.__setitem__, args=("ornek", fname))
    chosen = st.session_state.get("ornek")
    if chosen and (EXAMPLE_DIR / chosen).exists():
        items = [(chosen, (EXAMPLE_DIR / chosen).read_bytes())]
    else:
        st.stop()   # henüz fotoğraf yok: sayfa sade kalsın (yöntem anlatımı "Ayrıntılar" sekmesinde)

# Birden fazla fotoğraf varsa hangisinin gösterileceği seçilir
# Her yüklenen dosyanın kimliği (aynı adlı iki dosya karışmasın diye ad yerine kimlik kullanılır)
names = [n for n, _ in items]
ids = [getattr(u, "file_id", f"{u.name}-{u.size}") for u in uploads or []] or ["ornek"]
pick = 0
if len(items) > 1:
    # En son yüklenen fotoğraf otomatik seçilir. Benzetme: masaya yeni bir fotoğraf konunca
    # ona bakarız. Bunun için bir önceki çalışmadaki dosya listesi hatırlanır; listede yeni
    # bir dosya belirirse seçim ona geçer. Yeni dosya yoksa (ör. biri silindiyse) mevcut seçim
    # duruyorsa korunur, silinen fotoğraf seçiliyse en sondakine geçilir.
    previous = st.session_state.get("onceki_dosyalar", [])
    new_ids = [fid for fid in ids if fid not in previous]
    if new_ids:
        st.session_state["secim"] = new_ids[-1]
    elif st.session_state.get("secim") not in ids:
        st.session_state["secim"] = ids[-1]
    st.session_state["onceki_dosyalar"] = ids
    position = {fid: i for i, fid in enumerate(ids)}
    chosen_id = st.selectbox(f"{len(items)} fotoğraf yüklendi. Göstermek istediğiniz:", ids, key="secim",
                             format_func=lambda fid: f"{position[fid] + 1}. {names[position[fid]]}")
    pick = position[chosen_id]
else:
    st.session_state["onceki_dosyalar"] = ids
name, data = items[pick]

SURFACE_MODES = ["Otomatik bul", "Tamamen su altı", "Elle seç"]


def waterline_of(photo_name: str) -> float | str | None:
    """Bu fotoğraf için su yüzeyi ayarı: "otomatik", None (tamamen su altı) ya da elle seçilen oran."""
    mode = st.session_state.get(f"yuzey_{photo_name}", SURFACE_MODES[0])
    if mode == SURFACE_MODES[1]:
        return None
    if mode == SURFACE_MODES[2]:
        return st.session_state.get(f"line_{photo_name}", 40) / 100.0
    return "otomatik"


with st.expander("Su yüzeyi (yarı su üstü, yarı su altı fotoğraflar için)",
                 expanded=st.session_state.get(f"yuzey_{name}", SURFACE_MODES[0]) != SURFACE_MODES[0]):
    st.radio("Su yüzeyi", SURFACE_MODES, key=f"yuzey_{name}", horizontal=True, label_visibility="collapsed",
             help="Otomatik: fotoğrafta soldan sağa uzanan bir su yüzeyi çizgisi varsa kendisi bulur; "
                  "çizginin üstü (gökyüzü, dağ) olduğu gibi kalır, yalnızca altı düzeltilir.")
    if st.session_state.get(f"yuzey_{name}") == SURFACE_MODES[2]:
        st.slider("Su yüzeyi fotoğrafın üstünden yüzde kaç aşağıda?", 5, 90, 40, step=1, key=f"line_{name}",
                  help="Çizginin üstü olduğu gibi kalır, altı düzeltilir. Geçiş birkaç piksel boyunca "
                       "yumuşaktır, ek yeri görünmez.")
        st.caption("İpucu: \"Önce / Sonra\" sekmesinde çizginin yerini kontrol edin; dalgalı yüzeyde "
                   "çizgiyi dalgaların biraz altına koyun.")
waterline = waterline_of(name)

try:
    with st.spinner("Fotoğraf inceleniyor ve düzeltiliyor..."):
        r = process(data, visual, waterline)
except ValueError:
    st.error(f"'{name}' okunamadı. Lütfen geçerli bir JPG, PNG veya TIFF fotoğrafı yükleyin.")
    st.stop()

section(2, "Sonuç")
dehaze_pill = "sis giderme kapalı" if r["dehaze"] is None else f"sis giderme %{r['dehaze'] * 100:.0f}"
if r.get("red_comp", 0) > 0.005:
    dehaze_pill += f", kırmızı telafisi %{r['red_comp'] * 100:.0f}"
st.markdown(f'<div class="result-head"><span class="file">{html_escape(name)}</span>'
            f'{r["size"]} piksel<span class="sep">/</span>{r["seconds"]:.1f} saniyede düzeltildi'
            f'<span class="sep">/</span>{"görsel mod" if visual else "sade mod"}, {dehaze_pill}</div>',
            unsafe_allow_html=True)
side_by_side(r["original"], r["output"], "Orijinal", "Düzeltilmiş")
st.write("")
if r["found"] is not None:
    st.info(f"Su yüzeyi bulundu (fotoğrafın üstünden yaklaşık %{r['found'] * 100:.0f} aşağıda). "
            "Çizginin üstü olduğu gibi bırakıldı, yalnızca su altı düzeltildi. Yanlışsa yukarıdaki "
            "\"Su yüzeyi\" bölümünden \"Tamamen su altı\" ya da \"Elle seç\" deneyin.")
st.markdown(f'<div class="mode-badge">{mode_text(r["beta"])}</div>', unsafe_allow_html=True)
if r.get("lost", 0) > 0.5:
    st.info("Bu fotoğrafta mavi (ya da yeşil) renk neredeyse hiç kaydedilmemiş; göl ya da yosunlu yeşil "
            "suda böyle olur. Kaybolan rengi geri getirmek mümkün olmadığı için uydurma bir renk yerine "
            "renkler kısılarak doğala yakın, soluk bir sonuç verildi.")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Renk canlılığı (UCIQE)", f"{r['uciqe_after']:.3f}",
          f"{r['uciqe_after'] - r['uciqe_before']:+.3f}",
          help="Referans gerektirmeyen su altı kalite puanı; büyük = daha canlı ve kontrastlı. "
               "Küçük ok, fotoğrafın önceki hâline göre farkı gösterir.")
m2.metric("Düşük düzeltmeli bölge", "-" if r["kept"] is None else f"{r['kept']} / {r['regions']}",
          help="Renk, parlaklık ve kontrast açısından daha az düzeltmeye ihtiyaç duyduğu belirlenen "
               "bölgelerin sayısı. Bu bölgelerde renk düzeltmesi, CLAHE ve keskinleştirme hafif uygulanır.")
m3.metric("Bölgesellik (β)", f"{r['beta']:.2f}",
          help="0 = tüm fotoğrafa tek ayar, 1 = her bölge ayrı ayrı düzeltildi.")
if r["dehaze"] is None:
    m4.metric("Sis giderme", "kapalı", help="Görsel mod kapalıyken sis giderilmez (deneylerdeki sade ayarlar).")
else:
    m4.metric("Sis giderme", f"%{r['dehaze'] * 100:.0f}",
              help=f"Sis giderme şiddeti fotoğrafın ne kadar puslu olduğuna göre seçildi "
                   f"(ölçülen pus oranı {r['haze']:.2f}). Net fotoğrafa az, puslu fotoğrafa çok uygulanır.")

section(3, "İndirme")
st.markdown(f'<div class="download-box">Tam boyutta (<b>{r["size"]} piksel</b>) iner. '
            'Dosya biçimini sol paneldeki "İndirme biçimi"nden değiştirebilirsiniz.</div>', unsafe_allow_html=True)
d1, d2 = st.columns(2)
out_name = Path(name).stem + "_duzeltilmis." + EXT[fmt]
d1.download_button(f"Bu fotoğrafı indir ({r['size']} piksel, {fmt_label.split()[0]})",
                   data=encoded(data, visual, fmt, waterline), file_name=out_name, mime=MIME[fmt],
                   type="primary", width="stretch")

if len(items) > 1:
    # ZIP, hangi fotoğraflar ve ayarlarla hazırlandığını bir "anahtar" ile hatırlar;
    # fotoğraflar ya da ayarlar değişirse eski paket gösterilmez.
    todo = items[:ZIP_LIMIT]
    zip_key = (tuple(names[:ZIP_LIMIT]), tuple(len(b) for _, b in todo), visual, fmt,
               tuple(waterline_of(n) for n, _ in todo))
    if d2.button(f"{len(todo)} fotoğrafın hepsini tek pakette hazırla (ZIP)", width="stretch"):
        buf = io.BytesIO()
        bar = st.progress(0.0, text="Fotoğraflar düzeltiliyor...")
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
            for k, (n, b) in enumerate(todo, start=1):
                try:
                    zf.writestr(f"{k:02d}_{Path(n).stem}_duzeltilmis.{EXT[fmt]}", encoded(b, visual, fmt, waterline_of(n)))
                except ValueError:
                    st.warning(f"'{n}' okunamadı, atlandı.")
                bar.progress(k / len(todo), text=f"{k} / {len(todo)} fotoğraf hazır")
        st.session_state["zip"] = (zip_key, buf.getvalue())
    if len(items) > ZIP_LIMIT:
        st.caption(f"Bilgisayarı yormamak için pakete ilk {ZIP_LIMIT} fotoğraf konur.")
    saved = st.session_state.get("zip")
    if saved and saved[0] == zip_key:
        d2.download_button("ZIP dosyasını indir", data=saved[1],
                           file_name="duzeltilmis_fotograflar.zip", mime="application/zip", width="stretch")

section(4, "Ayrıntılar")
tabs = st.tabs(["Bölge haritası", "Renk dağılımı", "Nasıl çalışır?"])

with tabs[0]:
    st.write(
        "Her karenin içindeki sayı o bölgenin değeridir. **Bozulma skoru** yüksekse bölge çok bozuktur; "
        "**ağırlık** 0 ise bölgeye dokunulmamıştır; **kırmızı kazancı** kırmızının kaç katına çıkarıldığını gösterir. "
        "**Doğal renk koruma ρ** 1'e yakınsa bölge çevresinden farklı renkte bir nesne (mercan, balık) sayılmıştır; "
        "**CLAHE miktarı a** bölgeye ne kadar kontrast eklendiğini, **kırmızı üst sınırı** da bölgenin "
        "parlaklığına göre kırmızının en fazla kaç katına çıkabileceğini gösterir. **İşlem maskesi** 0'a yakın olan "
        "bölgelere düşük düzeltme uygulanmıştır; **keskinleştirme** açık suda ve gürültülü yerlerde azdır."
    )
    if r["top_frac"] > 0:
        st.caption("Yarı su üstü fotoğraf: harita yalnızca su yüzeyinin altındaki parçayı gösterir.")
    top_px = int(round(r["top_frac"] * r["original"].shape[0]))
    sub = replace(r["result"], output=r["result"].output[top_px:])
    with plt.rc_context(PAPER_PLOT):
        st.pyplot(report_figure(r["original"][top_px:], sub))

with tabs[1]:
    st.write(
        "Bu grafikler her renk kanalındaki piksellerin ne kadar parlak olduğunu gösterir. "
        "Su altında **kırmızı çizgi sola (karanlığa) yığılır**, çünkü kırmızı ışık suda emilir. "
        "Düzeltmeden sonra üç çizginin birbirine yaklaşması, renklerin yeniden dengelendiği anlamına gelir. "
        "Sisli fotoğraflarda çizgilerin biraz sola kayması da normaldir: sis perdesi kalkınca fotoğraf koyulaşır."
    )
    y_max = float(max(r["hist_before"]["oran"].max(), r["hist_after"]["oran"].max()) * 1.05)
    c1, c2 = st.columns(2)
    c1.altair_chart(histogram_chart(r["hist_before"], "Önce", y_max), width="stretch")
    c2.altair_chart(histogram_chart(r["hist_after"], "Sonra", y_max), width="stretch")
    st.caption(f"Yeni kırpılma %{r['new_clip']:.1f} (işlem sonrasında en az bir renk kanalı 0 veya 255 sınırına "
               f"ulaşan ve başlangıçta bu sınırda olmayan piksellerin oranı)")
    with st.expander("Tablo olarak göster"):
        table = (pd.concat([r["hist_before"].assign(durum="Önce"), r["hist_after"].assign(durum="Sonra")])
                 .pivot_table(index="parlaklik", columns=["durum", "kanal"], values="oran").round(2))
        st.dataframe(table, width="stretch")

with tabs[2]:
    step_cards(HOW_STEPS)
    st.write("")
    st.info("**Benzetme:** Klasik yöntem bütün odayı aynı boyayla boyayan bir boyacı gibidir. "
            "Bizim yöntem ise önce duvarları tek tek inceler; sadece solmuş yerleri, solduğu kadar boyar "
            "ve renkli tabloları (mercan, balık) boyamadan bırakır.")
