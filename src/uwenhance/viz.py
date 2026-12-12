"""Görselleştirme: önce/sonra ve bölgesel bozulma/ağırlık ısı haritaları (Matplotlib)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .pipeline import EnhanceResult  # noqa: E402


def _grid_overlay(ax, img: np.ndarray, values: np.ndarray, title: str, vmin=0.0, vmax=1.0, cmap="magma"):
    h, w = img.shape[:2]
    ax.imshow(img)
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
    """Orijinal | sonuç | bozulma skoru s | ağırlık w | kırmızı kazancı."""
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    axes[0].imshow(original); axes[0].set_title("Orijinal", fontsize=9); axes[0].axis("off")
    axes[1].imshow(res.output); axes[1].set_title("Sonuç", fontsize=9); axes[1].axis("off")
    _grid_overlay(axes[2], original, res.correction.score, "Bozulma skoru s")
    _grid_overlay(axes[3], original, res.correction.weight, "Ağırlık w")
    _grid_overlay(axes[4], original, res.correction.gains[..., 0], "Kırmızı kazancı",
                  vmin=1.0, vmax=2.5, cmap="Reds")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=110)
        plt.close(fig)
    return fig
