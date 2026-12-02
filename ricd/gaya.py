"""Gaya diagram bersama (palet lolos validator dataviz, lihat docs/KONTRAK.md)."""
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402

from . import label_en  # noqa: E402

KATEGORI = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BIRU = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEKUENSIAL = LinearSegmentedColormap.from_list("ricd_biru", BIRU)
TINTA, TINTA2, SUMBU, GRID, LATAR = "#111111", "#3f3f3c", "#5c5b57", "#e4e3dd", "#ffffff"
NETRAL = "#c9ccd1"  # kategori "tidak"/pembanding: abu, supaya biru tetap satu-satunya penekanan

# Arial: huruf figur baku jurnal; DejaVu hanya cadangan di mesin tanpa Arial
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "figure.facecolor": LATAR, "axes.facecolor": LATAR, "savefig.facecolor": LATAR, "figure.dpi": 100,
    "font.size": 10, "text.color": TINTA, "axes.labelcolor": TINTA2, "axes.edgecolor": SUMBU, "axes.linewidth": 0.8,
    "xtick.color": SUMBU, "ytick.color": TINTA, "xtick.labelcolor": TINTA2, "ytick.labelcolor": TINTA,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 11,
    "axes.titlelocation": "left", "legend.frameon": False, "pdf.fonttype": 42,
})


def warna_urut(n):
    """n warna berurutan terang ke gelap untuk jawaban ordinal (bukan identitas, jadi bukan KATEGORI)."""
    return [SEKUENSIAL(x) for x in np.linspace(0.12, 1, n)]


def tinta_di_atas(warna):
    """Warna teks yang terbaca di atas warna isian."""
    r, g, b = to_rgb(warna)
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.55 else TINTA


def simpan(fig, path, catatan=None):
    """Simpan PNG 200 dpi; catatan (mis. penanda data contoh) ditulis kecil di kiri bawah."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if catatan:
        # di bawah elemen terbawah (label sumbu miring bisa keluar batas figur), supaya tidak menimpa
        fig.canvas.draw()
        bawah = fig.get_tightbbox(fig.canvas.get_renderer()).y0
        fig.text(0.01, (bawah - 0.06) / fig.get_figheight(), catatan, fontsize=8, color=SUMBU, ha="left", va="top")
    label_en.gambar(fig, path)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path
