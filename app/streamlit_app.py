"""Web arayüzü: herkes kendi su altı fotoğrafını yükleyip iyileştirebilir.

Yerelde çalıştırma (repo klasöründe, sanal ortam açıkken):
    streamlit run app/streamlit_app.py

Yüklenen fotoğraflar diske kaydedilmez; yalnızca bellekte işlenir ve sayfa kapanınca kaybolur.
"""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from uwenhance import Params, decode_image, encode_image, enhance  # noqa: E402
from uwenhance.baselines import global_gray_world  # noqa: E402
from uwenhance.image_io import resize_max_side  # noqa: E402
from uwenhance.metrics import uciqe  # noqa: E402
from uwenhance.viz import report_figure  # noqa: E402

P_VISUAL = Params.visual()   # sis giderme + kırmızı freni + su haritası açık
P_PLAIN = Params()          # deneylerde ölçülen sade ayarlar
FORMATS = {"PNG (kayıpsız)": "png", "JPEG (küçük dosya)": "jpeg", "TIFF (kayıpsız)": "tiff"}
MIME = {"png": "image/png", "jpeg": "image/jpeg", "tiff": "image/tiff"}
PREVIEW_SIDE = 1280   # ekranda gösterilen boyut (indirilen dosya tam boyuttadır)


@st.cache_data(show_spinner=False, max_entries=6)
def process(data: bytes, visual: bool) -> dict:
    """Fotoğrafı okur, iyileştirir, karşılaştırma ve puanları hazırlar.

    Analiz 640 px'lik kopyada yapılır, düzeltme orijinal boyutta (en fazla output_max_side) uygulanır.
    Ekranda küçültülmüş önizleme gösterilir; indirme butonu tam boyutlu sonucu verir.
    """
    P = P_VISUAL if visual else P_PLAIN
    img = decode_image(data, P.output_max_side)
    res = enhance(img, P)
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
        "full_output": res.output,
        "size": f"{img.shape[1]} × {img.shape[0]}",
        "global": resize_max_side(global_gray_world(small_in, P), PREVIEW_SIDE),
        "beta": res.beta,
        # β ≈ 0 ise bütün fotoğrafa tek ayar uygulanır; "dokunulmayan bölge" anlamını yitirir
        "untouched": int((res.correction.weight == 0).sum()) if res.beta > 0.95 else None,
        "regions": int(res.correction.weight.size),
        "uciqe_before": uciqe(small_in),
        "uciqe_after": uciqe(small_out),
        "result": slim,
    }


def mode_text(beta: float) -> str:
    """β değerini kullanıcıya anlaşılır bir cümleyle anlatır."""
    if beta < 0.05:
        return "Fotoğrafın her yeri benzer şekilde bozuk; tüm fotoğrafa tek bir ayar uygulandı."
    if beta > 0.95:
        return "Bozulma bölgeden bölgeye değişiyor; her bölge kendi durumuna göre ayrı düzeltildi."
    return f"Karışık durum: düzeltmenin %{beta * 100:.0f} kadarı bölgesel, kalanı tek ayar."


st.set_page_config(page_title="Su Altı Renk Düzeltme", page_icon="🌊", layout="wide")

st.title("Su Altı Fotoğraflarında Bölgesel Renk Düzeltme")
st.write(
    "Su altında kırmızı ışık ilk birkaç metrede emilir; bu yüzden fotoğraflar mavi ya da yeşil görünür. "
    "Bu araç fotoğrafı 64 bölgeye ayırır, her bölgenin ne kadar bozuk olduğunu ölçer ve "
    "**yalnızca gereken yerleri, gerektiği kadar** düzeltir. Hiçbir ayar yapmanız gerekmez."
)

uploaded = st.file_uploader(
    "Bir su altı fotoğrafı yükleyin",
    type=["jpg", "jpeg", "png", "tif", "tiff", "bmp"],
    help="Fotoğraf yalnızca bu oturumda, bellekte işlenir; hiçbir yere kaydedilmez.",
)
st.caption("Gizlilik: yüklediğiniz fotoğraflar sunucuda saklanmaz. Analiz 640 piksellik küçük bir kopyada yapılır, "
           "düzeltme ise fotoğrafın kendi boyutunda uygulanır (uzun kenar en fazla 3000 piksel).")

visual = st.toggle("Görsel mod: sis giderme ve renk koruma (önerilir)", value=True,
                   help="Açıkken sis perdesi kaldırılır, kırmızının pembeye taşması frenlenir. "
                        "Kapalıyken deneylerde ölçtüğümüz sade ayarlar kullanılır.")

if uploaded is None:
    st.info("Başlamak için yukarıdan bir fotoğraf seçin ya da sürükleyip bırakın.")
    st.stop()

try:
    with st.spinner("Fotoğraf inceleniyor ve düzeltiliyor..."):
        r = process(uploaded.getvalue(), visual)
except ValueError:
    st.error("Bu dosya okunamadı. Lütfen geçerli bir JPG, PNG veya TIFF fotoğrafı yükleyin.")
    st.stop()

col1, col2 = st.columns(2)
col1.image(r["original"], caption="Önce", clamp=True)
col2.image(r["output"], caption="Sonra", clamp=True)

st.success(mode_text(r["beta"]))

m1, m2, m3 = st.columns(3)
m1.metric("Renk canlılığı (UCIQE)", f"{r['uciqe_after']:.3f}",
          f"{r['uciqe_after'] - r['uciqe_before']:+.3f}",
          help="Referans gerektirmeyen su altı kalite puanı; büyük = daha canlı ve kontrastlı.")
m2.metric("Dokunulmayan bölge",
          f"{r['untouched']} / {r['regions']}" if r["untouched"] is not None else "tek ayar",
          help="Zaten iyi olduğu için hiç değiştirilmeyen bölge sayısı.")
m3.metric("Bölgesellik (β)", f"{r['beta']:.2f}",
          help="0 = tüm fotoğrafa tek ayar, 1 = her bölge ayrı ayrı düzeltildi.")

fmt_label = st.selectbox("İndirme biçimi", list(FORMATS))
fmt = FORMATS[fmt_label]
name = Path(uploaded.name).stem + "_duzeltilmis." + ("jpg" if fmt == "jpeg" else fmt)
st.download_button(f"Düzeltilmiş fotoğrafı indir ({r['size']} piksel)", data=encode_image(r["full_output"], fmt),
                   file_name=name, mime=MIME[fmt], type="primary")

with st.expander("Tek ayarlı yöntemle karşılaştır"):
    st.write("Soldaki, bütün fotoğrafa tek bir ayar uygulayan klasik yöntem; sağdaki bizim yöntem.")
    c1, c2 = st.columns(2)
    c1.image(r["global"], caption="Tek ayar (gri dünya + CLAHE)", clamp=True)
    c2.image(r["output"], caption="Bizim yöntem", clamp=True)

with st.expander("Bölge haritası: hangi bölge ne kadar bozuk, ne kadar düzeltildi?"):
    st.write(
        "Her karenin içindeki sayı o bölgenin değeridir. **Bozulma skoru** yüksekse bölge çok bozuktur; "
        "**ağırlık** 0 ise bölgeye dokunulmamıştır; **kırmızı kazancı** kırmızının kaç katına çıkarıldığını gösterir. "
        "**Doğal renk koruma ρ** 1'e yakınsa bölge çevresinden farklı renkte bir nesne (mercan, balık) sayılmıştır; "
        "**CLAHE miktarı a** bölgeye ne kadar kontrast eklendiğini, **kırmızı üst sınırı** da bölgenin "
        "parlaklığına göre kırmızının en fazla kaç katına çıkabileceğini gösterir."
    )
    fig = report_figure(r["original"], r["result"])
    st.pyplot(fig)

st.divider()
st.caption("Sayısal Görüntü İşleme dersi dönem projesi · Kaynak veri seti: UIEB (Li ve ark., 2019)")
