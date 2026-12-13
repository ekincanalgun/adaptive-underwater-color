"""Yarı su üstü, yarı su altı ("split shot") fotoğraflarda su yüzeyi çizgisini otomatik bulur.

Kendi kuralımız (NumPy); cv2 yalnızca küçültme, bulanıklaştırma ve ortanca süzgeci için.

Fikir: su altında kırmızı ışık emilir, su üstünde emilmez. Her piksel için "kırmızı kaybı"
    d = 1 - R / ((G + B) / 2)
hesaplanır: dağ, kum, bulut ≈ 0-0,2; gökyüzü ≈ 0,3; su altı ≈ 0,5-1. Su yüzeyinde bu değer
yukarıdan aşağıya doğru BİRDEN artar ve bu artış fotoğrafın HER sütununda, aynı yükseklikte
(hafif eğri bir çizgi boyunca) görülür. Tamamen su altı bir fotoğrafta böyle soldan sağa uzanan
bir sıçrama yoktur.

Adımlar (fotoğraf 160 px genişliğe küçültülür):
  1. Her sütunda, her y için: altındaki k satırın d ortalaması - üstündeki k satırın d ortalaması
     (sıçrama). k = yüksekliğin %4'ü.
  2. Her sütunda sıçramanın en büyük olduğu y bulunur; sütunlar arası ortanca süzgeci ile tek tük
     hatalar atılır, sonra 2. dereceden bir eğri (parabol) oturtulur: su yüzeyi hafif eğri olabilir.
  3. Güven kontrolü (hepsi sağlanmazsa "yüzey yok" denir):
       - eğri boyunca sıçramanın ortancası > 0,30 (gerçek bir sınır var),
       - sütunların %60'ından fazlasında sıçrama > 0,20 (sınır baştan başa uzanıyor),
       - çizginin üstünde d'nin ortancası < 0,35 (üst taraf gerçekten su altı gibi değil),
       - sütunların çizgiden sapması küçük (< yüksekliğin %3'ü; dağınık değil, bir çizgi).
Denendi: elimizdeki 2 yarı su üstü fotoğrafta çizgiyi buldu; UIEB'deki 491 su altı fotoğrafının
hiçbirinde yanlışlıkla yüzey bulmadı.
"""
import cv2
import numpy as np

WIDTH = 160          # analiz genişliği (piksel)
K_FRAC = 0.04        # sıçrama penceresi: yüksekliğin %4'ü
MIN_JUMP = 0.30
MIN_SPAN = 0.60
MAX_TOP_LOSS = 0.35
MAX_SCATTER = 0.03


def red_loss(img: np.ndarray) -> np.ndarray:
    """Kırmızı kaybı d = 1 - R / ((G + B) / 2), -0,5 ile 1 arasına sıkıştırılmış."""
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    return np.clip(1.0 - r / np.maximum((g + b) / 2.0, 0.03), -0.5, 1.0)


def detect_waterline(img: np.ndarray) -> tuple[np.ndarray | None, dict]:
    """(çizgi, bilgi). Çizgi: WIDTH uzunluğunda dizi, her sütunda yüzeyin yeri (üstten oran, 0-1).
    Yüzey bulunamazsa çizgi None olur. bilgi: güven ölçüleri (rapor ve arayüz için)."""
    h, w = img.shape[:2]
    n = max(32, int(round(WIDTH * h / w)))
    small = cv2.resize(img.astype(np.float32), (WIDTH, n), interpolation=cv2.INTER_AREA)
    d = red_loss(small)
    k = max(2, int(K_FRAC * n))
    ys = np.arange(max(k, int(0.10 * n)), min(n - k, int(0.80 * n)))
    if len(ys) < 3:
        return None, {"bulundu": False}
    cs = np.cumsum(np.vstack([np.zeros((1, WIDTH)), d]), axis=0)          # sütun sütun toplamlar
    jump = np.stack([(cs[y + k] - cs[y]) / k - (cs[y] - cs[y - k]) / k for y in ys]).astype(np.float32)
    jump = cv2.blur(jump, (9, 1))                                          # komşu sütunlarla yumuşat
    best = ys[np.argmax(jump, axis=0)].astype(np.float32)
    best = cv2.medianBlur(best.reshape(1, -1), 5).ravel()
    xs = np.arange(WIDTH)
    line = np.clip(np.polyval(np.polyfit(xs, best, 2), xs), ys[0], ys[-1])
    at = jump[np.clip(np.round(line).astype(int) - ys[0], 0, len(ys) - 1), xs]
    above = np.concatenate([d[:int(y), j] for j, y in enumerate(line) if int(y) > 0])
    info = {
        "sicrama": float(np.median(at)),
        "kapsama": float((at > 0.20).mean()),
        "ust_kayip": float(np.median(above)) if above.size else 1.0,
        "sapma": float(np.median(np.abs(best - line)) / n),
        "ortalama_yer": float(line.mean() / n),
    }
    ok = (info["sicrama"] > MIN_JUMP and info["kapsama"] > MIN_SPAN
          and info["ust_kayip"] < MAX_TOP_LOSS and info["sapma"] < MAX_SCATTER)
    info["bulundu"] = bool(ok)
    return (line / n if ok else None), info


def line_rows(line: np.ndarray | float, height: int, width: int) -> np.ndarray:
    """Çizgiyi (tek oran ya da sütun başına oranlar) fotoğrafın her sütunu için satır numarasına çevirir."""
    if np.isscalar(line):
        return np.full(width, float(line) * height, dtype=np.float32)
    line = np.asarray(line, dtype=np.float32)
    x = np.linspace(0, width - 1, len(line))
    return (np.interp(np.arange(width), x, line) * height).astype(np.float32)
