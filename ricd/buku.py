"""Notebook analisis otomatis (output/id/analisis_mikro.ipynb): sel kode hanya memanggil modul yang ada, dan penjelasan
tiap grafik dihitung dari data oleh ricd/narasi_*.py, jadi ikut berubah setiap data baru.

Satu bagian di BAGIAN: {"judul", "pengantar", "isi": [(path PNG relatif output/id atau None, "modul.fungsi"), ...]}.
Fungsi narasi menerima D (lihat muat) dan mengembalikan Markdown.
"""
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import nbformat
import pandas as pd
from IPython.display import Image, Markdown, display
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
from PIL import Image as Gambar

from . import narasi_maju, narasi_regresi, narasi_stakeholder, narasi_survei, narasi_tematik, narasi_uji, qualitative
from .config import OUT, PROC, ROOT
from .form import baca_form

BAGIAN = (narasi_survei.BAGIAN[:2] + narasi_uji.BAGIAN + narasi_survei.BAGIAN[2:] + narasi_tematik.BAGIAN
          + narasi_stakeholder.BAGIAN + narasi_maju.BAGIAN + narasi_regresi.BAGIAN)
BUKU = "analisis_mikro.ipynb"
PEMBUKA = """# Analisis Mikro Kekeringan RICD, Makassar Raya

Hasil berasal dari sampel kuota. Persen gabungan antarlokasi dibobot menurut jumlah penduduk lokasi; angka per lokasi dan per desa
tidak terpengaruh. Uji (chi-kuadrat, regresi) tidak dibobot dan menggambarkan responden. Hasil menunjukkan asosiasi, bukan sebab akibat."""
MUAT = """from ricd import buku, narasi_maju, narasi_regresi, narasi_stakeholder, narasi_survei, narasi_tematik, narasi_uji
D = buku.muat()
buku.tulis(buku.ringkas(D))"""


def muat(folder=None):
    """Data yang dipakai notebook, tanpa data pribadi: rt, pergi, cek, segmen, form, dan folder output."""
    return SimpleNamespace(rt=pd.read_csv(PROC / "rumah_tangga_final.csv", low_memory=False),
                           pergi=pd.read_csv(PROC / "anggota_pergi_final.csv", low_memory=False),
                           cek=pd.read_csv(PROC / "status_responden.csv"), segmen=qualitative.baca_segmen(),
                           form=baca_form(), o=Path(folder) if folder else OUT / "id")


def ringkas(d):
    s = d.cek["status"].value_counts()
    return (f"**Data:** {len(d.cek)} submission, {s.get('final', 0)} final, "
            f"{s.get('cadangan', 0)} cadangan, {s.get('dikeluarkan', 0)} dikeluarkan.")


def tulis(teks):
    display(Markdown(teks))


def lihat(d, path):
    """Tampilkan PNG output yang dikecilkan supaya satu notebook tetap ringan dibuka di GitHub; berkas yang tidak ada dilewati."""
    p = d.o / path
    if not p.exists():
        return tulis(f"*Grafik `{path}` belum tersedia pada data ini.*")
    g = Gambar.open(p).convert("RGB")
    lebar = 1200 if g.width >= 3000 else 800  # grafik banyak panel butuh lebar lebih supaya label terbaca
    g.thumbnail((lebar, lebar * 2))
    b = BytesIO()
    # grafik berwarna datar: 32 warna octree tanpa dither cukup tajam, notebook ~3 MB (PNG penuh 22 MB gagal dibuka di GitHub)
    g.quantize(32, method=Gambar.Quantize.FASTOCTREE, dither=Gambar.Dither.NONE).save(b, "PNG", optimize=True)
    display(Image(data=b.getvalue()))


def sel(bagian=BAGIAN):
    """Daftar sel notebook dari BAGIAN."""
    # daftar isi berlink: jangkar HTML eksplisit supaya jalan di Jupyter, JupyterLab, dan VS Code
    isi = "\n".join(f"{i}. [{b['judul']}](#bagian-{i})" for i, b in enumerate(bagian, 1))
    c = [new_markdown_cell(PEMBUKA + '\n\n<a id="daftar-isi"></a>\n## Daftar isi\n\n' + isi), new_code_cell(MUAT)]
    for i, b in enumerate(bagian, 1):
        c.append(new_markdown_cell(f'<a id="bagian-{i}"></a>\n## {i}. {b["judul"]}\n\n[Kembali ke daftar isi](#daftar-isi)'
                                   f"\n\n{b['pengantar']}"))
        for png, fungsi in b["isi"]:
            kode = [f"buku.lihat(D, {png!r})"] if png else []
            c.append(new_code_cell("\n".join(kode + [f"buku.tulis({fungsi}(D))"])))
    return c


def buat(folder=None):
    """Tulis dan jalankan notebook; hasil jalan ikut tersimpan di berkas."""
    folder = Path(folder) if folder else OUT / "id"
    nb = new_notebook(cells=sel(), metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                            "language": "python"}})
    NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    nbformat.write(nb, folder / BUKU)
    return folder / BUKU
