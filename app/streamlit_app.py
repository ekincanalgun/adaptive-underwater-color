"""Web arayüzü: herkes kendi su altı fotoğrafını yükleyip iyileştirebilir.

Yerelde çalıştırma (repo klasöründe, sanal ortam açıkken):
    streamlit run app/streamlit_app.py

Sayfanın bölümleri:
    - Başlık alanı (deniz renginde bant) ve yan panel (ayarlar + kısa açıklama)
    - Yükleme alanı: birden fazla fotoğraf yüklenebilir; hiç fotoğraf yoksa örnek fotoğraflar denenebilir
    - Sonuç: puan kartları + sekmeler (kaydırmalı önce/sonra, yan yana, klasik yöntemle kıyas,
      bölge haritası, renk dağılımı, nasıl çalışır)
    - İndirme: seçilen fotoğraf tam boyutta; birden fazla fotoğraf varsa hepsi tek ZIP içinde

Yüklenen fotoğraflar diske kaydedilmez; yalnızca bellekte işlenir ve sayfa kapanınca kaybolur.
"""
import base64
import io
import sys
import time
import zipfile
from dataclasses import replace
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from uwenhance import Params, decode_image, encode_image, enhance, enhance_auto, enhance_split, load_params  # noqa: E402
from uwenhance.baselines import global_gray_world  # noqa: E402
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
SLIDER_HEIGHT = 560   # kaydırmalı karşılaştırmanın en büyük yüksekliği (piksel)
ZIP_LIMIT = 12        # "hepsini indir" en fazla bu kadar fotoğrafı işler
EXAMPLE_DIR = Path(__file__).resolve().parent / "ornekler"
EXAMPLES = {           # dosya adı → ekranda görünen ad
    "mercan.jpg": "Yeşil sudaki mercanlar",
    "dalgic.jpg": "Dalgıç ve amfora",
    "sisli-resif.jpg": "Sisli resif",
    "bulanik-dip.jpg": "Bulanık deniz dibi",
}


# ---------------------------------------------------------------------------
# Görünüm (CSS): renkler .streamlit/config.toml'daki temayla uyumlu
# ---------------------------------------------------------------------------
CSS = """
<style>
.block-container {padding-top: 3.4rem; max-width: 1250px;}
.hero {
    background: linear-gradient(120deg, #023e8a 0%, #0077b6 45%, #00b4d8 100%);
    border-radius: 18px; padding: 30px 34px 26px 34px; color: #ffffff; margin-bottom: 1.2rem;
    box-shadow: 0 8px 24px rgba(2, 62, 138, 0.18);
}
.hero h1 {color: #ffffff; font-size: 2.1rem; margin: 0 0 6px 0; padding: 0; line-height: 1.2;}
.hero p {color: #e6f6fb; font-size: 1.05rem; margin: 0; max-width: 820px;}
.hero .chips {margin-top: 14px;}
.hero .chip {
    display: inline-block; background: rgba(255,255,255,0.16); border: 1px solid rgba(255,255,255,0.35);
    border-radius: 999px; padding: 3px 12px; margin: 4px 6px 0 0; font-size: 0.88rem; color: #ffffff;
}
.step-card {
    background: #ffffff; border: 1px solid #d5e6ef; border-radius: 14px; padding: 16px 18px; height: 100%;
}
.step-card .num {
    display: inline-flex; width: 28px; height: 28px; border-radius: 50%; background: #0077b6; color: #fff;
    align-items: center; justify-content: center; font-weight: 700; margin-bottom: 8px;
}
.step-card h4 {margin: 0 0 4px 0; padding: 0; font-size: 1.02rem; color: #0b2537;}
.step-card p {margin: 0; color: #43606f; font-size: 0.93rem;}
.mode-badge {
    background: #e8f6ee; border: 1px solid #b7e1c7; color: #14532d; border-radius: 12px;
    padding: 10px 14px; margin: 4px 0 14px 0; font-size: 0.97rem;
}
div[data-testid="stMetric"] {
    background: #ffffff; border: 1px solid #d5e6ef; border-radius: 14px; padding: 12px 16px;
}
.footer {color: #6b8796; font-size: 0.85rem; text-align: center; margin-top: 8px;}
</style>
"""

HERO = """
<div class="hero">
  <h1>🌊 Su Altı Fotoğraflarında Bölgesel Renk Düzeltme</h1>
  <p>Su altında kırmızı ışık ilk birkaç metrede emilir, bu yüzden fotoğraflar mavi ya da yeşil görünür.
  Bu araç fotoğrafı 64 bölgeye ayırır, her bölgenin ne kadar bozulduğunu ölçer ve
  <b>yalnızca gereken yerleri, gerektiği kadar</b> düzeltir.</p>
  <div class="chips">
    <span class="chip">🎯 Bölge bölge düzeltme</span>
    <span class="chip">🪸 Doğal renkleri korur</span>
    <span class="chip">🌫️ Sis giderme</span>
    <span class="chip">🖼️ Tam boyutta indirme</span>
  </div>
</div>
"""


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
        "global": resize_max_side(global_gray_world(small_in, P), PREVIEW_SIDE),
        "beta": res.beta,
        # β ≈ 0 ise bütün fotoğrafa tek ayar uygulanır; "dokunulmayan bölge" anlamını yitirir
        # İşlem maskesi < 0,5: düzeltmeye az ihtiyaç duyduğu için düşük düzeltme uygulanan bölgeler
        "kept": None if res.keep is None else int((res.keep < 0.5).sum()),
        "dehaze": res.dehaze,
        "haze": res.haze,
        "lost": res.lost,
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
def to_data_url(img: np.ndarray, quality: int = 90) -> str:
    """Görüntüyü sayfaya gömülebilecek JPEG metnine (base64) çevirir."""
    raw = encode_image(img, "jpeg", quality)
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")


def compare_slider(before: np.ndarray, after: np.ndarray) -> None:
    """Önce/sonra fotoğraflarını üst üste koyar; ortadaki çizgi sürüklenerek karşılaştırılır.

    Benzetme: iki fotoğraf üst üste duran iki kâğıt gibi. Üstteki kâğıdın (Önce) ne kadarını
    göstereceğimizi çizgi belirler; çizginin solu eski hâl, sağı yeni hâl.
    """
    h, w = before.shape[:2]
    max_h = SLIDER_HEIGHT - 20
    html = f"""
    <style>
      body {{margin: 0; font-family: sans-serif;}}
      .wrap {{position: relative; margin: 4px auto; aspect-ratio: {w} / {h};
              width: min(100%, {max_h * w / h:.0f}px); border-radius: 14px; overflow: hidden;
              box-shadow: 0 6px 18px rgba(2,62,138,0.18); user-select: none; touch-action: none;
              cursor: ew-resize;}}
      .wrap img {{position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover;
                  pointer-events: none;}}
      #before {{clip-path: inset(0 50% 0 0);}}
      .line {{position: absolute; top: 0; bottom: 0; left: 50%; width: 3px; margin-left: -1.5px;
               background: #ffffff; box-shadow: 0 0 6px rgba(0,0,0,0.45); pointer-events: none;}}
      .knob {{position: absolute; top: 50%; left: 50%; width: 42px; height: 42px; margin: -21px 0 0 -21px;
               border-radius: 50%; background: #ffffff; color: #0077b6; font-weight: 700; font-size: 18px;
               display: flex; align-items: center; justify-content: center; pointer-events: none;
               box-shadow: 0 2px 8px rgba(0,0,0,0.35);}}
      .tag {{position: absolute; top: 12px; padding: 4px 12px; border-radius: 999px; font-size: 13px;
              color: #fff; background: rgba(0,0,0,0.55); pointer-events: none;}}
      .tag.l {{left: 12px;}}
      .tag.r {{right: 12px; background: rgba(0,119,182,0.85);}}
    </style>
    <div class="wrap" id="wrap">
      <img id="after" src="{to_data_url(after)}" alt="Sonra">
      <img id="before" src="{to_data_url(before)}" alt="Önce">
      <div class="line" id="line"></div>
      <div class="knob" id="knob">⇆</div>
      <span class="tag l">Önce</span><span class="tag r">Sonra</span>
    </div>
    <script>
      const wrap = document.getElementById('wrap');
      const set = (x) => {{
        const r = wrap.getBoundingClientRect();
        const p = Math.min(100, Math.max(0, (x - r.left) / r.width * 100));
        document.getElementById('before').style.clipPath = `inset(0 ${{100 - p}}% 0 0)`;
        document.getElementById('line').style.left = p + '%';
        document.getElementById('knob').style.left = p + '%';
      }};
      let down = false;
      wrap.addEventListener('pointerdown', e => {{ down = true; wrap.setPointerCapture(e.pointerId); set(e.clientX); }});
      wrap.addEventListener('pointermove', e => {{ if (down) set(e.clientX); }});
      wrap.addEventListener('pointerup', () => {{ down = false; }});
      wrap.addEventListener('pointercancel', () => {{ down = false; }});
    </script>
    """
    # Yeni Streamlit'te st.iframe var (components.html kaldırılıyor); eski sürümde eski yol kullanılır.
    # İçerik bizim ürettiğimiz sayfa (yalnızca fotoğrafların kendisi kullanıcıdan gelir), güvenli.
    if hasattr(st, "iframe"):
        st.iframe(html.strip(), height=SLIDER_HEIGHT)
    else:
        import streamlit.components.v1 as components
        components.html(html, height=SLIDER_HEIGHT)


def histogram_chart(df: pd.DataFrame, title: str, y_max: float) -> alt.Chart:
    """Tek bir fotoğrafın kırmızı/yeşil/mavi dağılım çizgileri (iki grafik aynı y ölçeğini kullanır)."""
    colors = alt.Scale(domain=["Kırmızı", "Yeşil", "Mavi"], range=["#d62828", "#2a9d4b", "#1d6fd1"])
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
        .properties(height=280)
    )


def step_cards(steps: list[tuple[str, str]]) -> None:
    """Numaralı küçük kartlar (ör. 'Nasıl çalışır?' adımları)."""
    cols = st.columns(len(steps))
    for i, (col, (head, body)) in enumerate(zip(cols, steps), start=1):
        col.markdown(f'<div class="step-card"><div class="num">{i}</div><h4>{head}</h4><p>{body}</p></div>',
                     unsafe_allow_html=True)


def footer() -> None:
    st.markdown('<p class="footer">Sayısal Görüntü İşleme dersi dönem projesi · '
                'Veri seti: UIEB (Li ve ark., 2019)</p>', unsafe_allow_html=True)


HOW_STEPS = [
    ("Bölgelere ayır", "Fotoğraf 8 × 8 = 64 kareye bölünür. Her karenin renk ortalaması ölçülür."),
    ("Bozulmayı ölç", "Kare ne kadar maviye ya da yeşile kaymış? Çevresinden farklı renkte bir nesne mi? "
                      "Buna göre 0 ile 1 arasında bir puan alır."),
    ("Gerektiği kadar düzelt", "Bozuk karelerde kırmızı geri getirilir, iyi karelere dokunulmaz. "
                               "Kare sınırları yumuşatılır ki ek yeri görünmesin."),
    ("Son rötuş", "Soluk yerlere bölgeye göre kontrast eklenir, sis perdesi pusa göre kaldırılır. "
                  "Az düzeltme isteyen bölgelere düşük düzeltme uygulanır."),
]


# ---------------------------------------------------------------------------
# Sayfa
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Su Altı Renk Düzeltme", page_icon="🌊", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(HERO, unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Ayarlar")
    visual = st.toggle("Görsel mod (önerilir)", value=True,
                       help="Açıkken sis perdesi kaldırılır, kırmızının pembeye taşması frenlenir. "
                            "Kapalıyken deneylerde ölçtüğümüz sade ayarlar kullanılır.")
    st.caption("Görsel mod göze en güzel sonucu verir. Sade mod, rapordaki PSNR/SSIM "
               "sonuçlarını üreten ayarlardır.")
    st.caption(f"Kullanılan ayarlar: **{SETTINGS_SOURCE}**")
    fmt_label = st.radio("İndirme biçimi", list(FORMATS), index=0)
    fmt = FORMATS[fmt_label]
    st.divider()
    st.subheader("🔒 Gizlilik")
    st.caption("Yüklediğiniz fotoğraflar hiçbir yere kaydedilmez; yalnızca bu sayfa açıkken bellekte işlenir.")
    st.subheader("📐 Boyut")
    st.caption("Analiz 640 piksellik küçük bir kopyada yapılır, düzeltme fotoğrafın kendi boyutunda "
               "uygulanır (uzun kenar en fazla 3000 piksel).")

uploads = st.file_uploader(
    "Su altı fotoğraflarınızı yükleyin (birden fazla seçebilirsiniz)",
    type=["jpg", "jpeg", "png", "tif", "tiff", "bmp"],
    accept_multiple_files=True,
    help="Fotoğraflar yalnızca bu oturumda, bellekte işlenir; hiçbir yere kaydedilmez.",
)

# Kaynak listesi: (ad, bayt). Yükleme varsa o, yoksa seçilen örnek fotoğraf kullanılır.
items: list[tuple[str, bytes]] = [(u.name, u.getvalue()) for u in uploads or []]
available_examples = [(f, label) for f, label in EXAMPLES.items() if (EXAMPLE_DIR / f).exists()]

if not items:
    if available_examples:
        st.markdown("##### Fotoğrafınız yok mu? Bir örnekle deneyin")
        cols = st.columns(len(available_examples))
        for col, (fname, label) in zip(cols, available_examples):
            col.image(thumbnail(str(EXAMPLE_DIR / fname)), caption=label)
            # on_click: düğmeye basılınca sayfa yeniden çizilmeden ÖNCE seçimi kaydeder,
            # böylece seçilen örneğin düğmesi hemen mavi görünür
            col.button("Bunu dene", key=f"ornek_{fname}", width="stretch",
                       type="primary" if st.session_state.get("ornek") == fname else "secondary",
                       on_click=st.session_state.__setitem__, args=("ornek", fname))
    chosen = st.session_state.get("ornek")
    if chosen and (EXAMPLE_DIR / chosen).exists():
        items = [(chosen, (EXAMPLE_DIR / chosen).read_bytes())]
    else:
        st.markdown("##### Nasıl çalışır?")
        step_cards(HOW_STEPS)
        footer()
        st.stop()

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

SURFACE_MODES = ["🤖 Otomatik bul", "🌊 Tamamen su altı", "✋ Elle seç"]


def waterline_of(photo_name: str) -> float | str | None:
    """Bu fotoğraf için su yüzeyi ayarı: "otomatik", None (tamamen su altı) ya da elle seçilen oran."""
    mode = st.session_state.get(f"yuzey_{photo_name}", SURFACE_MODES[0])
    if mode == SURFACE_MODES[1]:
        return None
    if mode == SURFACE_MODES[2]:
        return st.session_state.get(f"line_{photo_name}", 40) / 100.0
    return "otomatik"


with st.expander("🌅 Su yüzeyi (yarı su üstü, yarı su altı fotoğraflar için)",
                 expanded=st.session_state.get(f"yuzey_{name}", SURFACE_MODES[0]) != SURFACE_MODES[0]):
    st.radio("Su yüzeyi", SURFACE_MODES, key=f"yuzey_{name}", horizontal=True, label_visibility="collapsed",
             help="Otomatik: fotoğrafta soldan sağa uzanan bir su yüzeyi çizgisi varsa kendisi bulur; "
                  "çizginin üstü (gökyüzü, dağ) olduğu gibi kalır, yalnızca altı düzeltilir.")
    if st.session_state.get(f"yuzey_{name}") == SURFACE_MODES[2]:
        st.slider("Su yüzeyi fotoğrafın üstünden yüzde kaç aşağıda?", 5, 90, 40, step=1, key=f"line_{name}",
                  help="Çizginin üstü olduğu gibi kalır, altı düzeltilir. Geçiş birkaç piksel boyunca "
                       "yumuşaktır, ek yeri görünmez.")
        st.caption("İpucu: kaydırmalı karşılaştırmada çizginin yerini kontrol edin; dalgalı yüzeyde "
                   "çizgiyi dalgaların biraz altına koyun.")
waterline = waterline_of(name)

try:
    with st.spinner("Fotoğraf inceleniyor ve düzeltiliyor..."):
        r = process(data, visual, waterline)
except ValueError:
    st.error(f"'{name}' okunamadı. Lütfen geçerli bir JPG, PNG veya TIFF fotoğrafı yükleyin.")
    st.stop()

st.markdown(f"### 📷 {name}")
if r["found"] is not None:
    st.info(f"🌅 Su yüzeyi bulundu (fotoğrafın üstünden yaklaşık %{r['found'] * 100:.0f} aşağıda). "
            "Çizginin üstü olduğu gibi bırakıldı, yalnızca su altı düzeltildi. Yanlışsa yukarıdaki "
            "\"Su yüzeyi\" bölümünden \"Tamamen su altı\" ya da \"Elle seç\" deneyin.")
st.markdown(f'<div class="mode-badge">✅ {mode_text(r["beta"])}</div>', unsafe_allow_html=True)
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
st.caption(f"Boyut {r['size']} piksel · düzeltme {r['seconds']:.1f} saniye sürdü · "
           f"yeni kırpılma %{r['new_clip']:.1f} (işlem sonrasında en az bir renk kanalı 0 veya 255 sınırına "
           f"ulaşan ve başlangıçta bu sınırda olmayan piksellerin oranı)")

tabs = st.tabs(["🔍 Kaydırarak karşılaştır", "🖼️ Yan yana", "⚖️ Klasik yöntemle",
                "🗺️ Bölge haritası", "📊 Renk dağılımı", "❓ Nasıl çalışır?"])

with tabs[0]:
    st.caption("Fotoğrafın üzerine tıklayıp sağa sola sürükleyin: çizginin solu eski hâli, sağı yeni hâli.")
    compare_slider(r["original"], r["output"])

with tabs[1]:
    c1, c2 = st.columns(2)
    c1.image(r["original"], caption="Önce", clamp=True)
    c2.image(r["output"], caption="Sonra", clamp=True)

with tabs[2]:
    st.write("Soldaki, bütün fotoğrafa **tek bir ayar** uygulayan klasik yöntem (gri dünya + CLAHE). "
             "Sağdaki bizim yöntem. Fark en çok, fotoğrafın bir kısmı iyi bir kısmı bozuk olduğunda görünür.")
    c1, c2 = st.columns(2)
    c1.image(r["global"], caption="Klasik: tek ayar", clamp=True)
    c2.image(r["output"], caption="Bizim yöntem: bölge bölge", clamp=True)

with tabs[3]:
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
    st.pyplot(report_figure(r["original"][top_px:], sub))

with tabs[4]:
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
    with st.expander("Tablo olarak göster"):
        table = (pd.concat([r["hist_before"].assign(durum="Önce"), r["hist_after"].assign(durum="Sonra")])
                 .pivot_table(index="parlaklik", columns=["durum", "kanal"], values="oran").round(2))
        st.dataframe(table, width="stretch")

with tabs[5]:
    step_cards(HOW_STEPS)
    st.write("")
    st.info("**Benzetme:** Klasik yöntem bütün odayı aynı boyayla boyayan bir boyacı gibidir. "
            "Bizim yöntem ise önce duvarları tek tek inceler; sadece solmuş yerleri, solduğu kadar boyar "
            "ve renkli tabloları (mercan, balık) boyamadan bırakır.")

st.divider()
d1, d2 = st.columns(2)
out_name = Path(name).stem + "_duzeltilmis." + EXT[fmt]
d1.download_button(f"⬇️ Bu fotoğrafı indir ({r['size']} piksel, {fmt_label.split()[0]})",
                   data=encoded(data, visual, fmt, waterline), file_name=out_name, mime=MIME[fmt],
                   type="primary", width="stretch")

if len(items) > 1:
    # ZIP, hangi fotoğraflar ve ayarlarla hazırlandığını bir "anahtar" ile hatırlar;
    # fotoğraflar ya da ayarlar değişirse eski paket gösterilmez.
    todo = items[:ZIP_LIMIT]
    zip_key = (tuple(names[:ZIP_LIMIT]), tuple(len(b) for _, b in todo), visual, fmt,
               tuple(waterline_of(n) for n, _ in todo))
    if d2.button(f"📦 {len(todo)} fotoğrafın hepsini tek pakette hazırla (ZIP)", width="stretch"):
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
        d2.download_button("⬇️ ZIP dosyasını indir", data=saved[1],
                           file_name="duzeltilmis_fotograflar.zip", mime="application/zip", width="stretch")

footer()
