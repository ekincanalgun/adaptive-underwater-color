"""Görselleştirme: önce/sonra ve bölgesel ısı haritaları (bozulma, ağırlık, kazanç, ρ, CLAHE a,
işlem maskesi, keskinleştirme) (Matplotlib)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .pipeline import EnhanceResult  # noqa: E402


def _grid_overlay(ax, img: np.ndarray, values: np.ndarray, title: str, vmin=0.0, vmax=1.0, cmap="magma"):
    h, w = img.shape[:2]
    ax.imshow(np.clip(img, 0, 1))
    ax.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, alpha=0.55,
              extent=(0, w, h, 0), interpolation="nearest")
    rows, cols = values.shape
    for i in range(rows):
        for j in range(cols):
            ax.text((j + 0.5) * w / cols, (i + 0.5) * h / rows, f"{values[i, j]:.2f}",
                    ha="center", va="center", fontsize=6, color="white")
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def report_figure(original: np.ndarray, res: EnhanceResult, path=None):
    """Rapor görseli (2 satır):
    üst: orijinal | sonuç | bozulma skoru s | ağırlık w | işlem maskesi
    alt: kırmızı kazancı | doğal renk koruma ρ | CLAHE miktarı a | kırmızı üst sınırı | keskinleştirme
    """
    fig, axes = plt.subplots(2, 5, figsize=(25, 8))
    ax = axes.ravel()
    title = "Sonuç" + (f"  (sis giderme {res.dehaze:.2f}, pus {res.haze:.2f})" if res.dehaze is not None else "")
    ax[0].imshow(np.clip(original, 0, 1)); ax[0].set_title("Orijinal", fontsize=9); ax[0].axis("off")
    ax[1].imshow(np.clip(res.output, 0, 1)); ax[1].set_title(title, fontsize=9); ax[1].axis("off")
    c = res.correction
    _grid_overlay(ax[2], original, c.score, "Bozulma skoru s")
    _grid_overlay(ax[3], original, c.weight, "Ağırlık w")
    _grid_overlay(ax[5], original, c.gains[..., 0], "Kırmızı kazancı", vmin=1.0, vmax=2.5, cmap="Reds")
    panels = [(ax[4], res.keep, "İşlem maskesi (0 = orijinal korundu)", 0.0, 1.0, "Greens"),
              (ax[6], c.protect, "Doğal renk koruma ρ", 0.0, 1.0, "viridis"),
              (ax[7], res.clahe_amount, "CLAHE miktarı a", 0.0, 1.0, "Blues"),
              (ax[8], c.red_cap, "Kırmızı üst sınırı (dinamik)", 1.0, 2.5, "Oranges"),
              (ax[9], res.sharpen, "Keskinleştirme miktarı", 0.0, 0.3, "Purples")]
    for axis, values, title, vmin, vmax, cmap in panels:
        if values is None or np.ndim(values) != 2:
            axis.set_title(title + "\n(kapalı)", fontsize=9)
            axis.axis("off")
        else:
            _grid_overlay(axis, original, values, title, vmin=vmin, vmax=vmax, cmap=cmap)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=110)
        plt.close(fig)
    return fig
