"""Kerangka notebook: urutan sel dan pemanggilan modul, tanpa menjalankan kernel."""
from ricd import buku


def test_sel_memanggil_fungsi_narasi():
    bagian = [{"judul": "Uji", "pengantar": "Isi", "isi": [("a/b.png", "narasi_survei.x"), (None, "narasi_regresi.y")]}]
    sel = buku.sel(bagian)
    assert [c.cell_type for c in sel] == ["markdown", "code", "markdown", "code", "code"]
    assert "buku.lihat(D, 'a/b.png')" in sel[3].source and "narasi_survei.x(D)" in sel[3].source
    assert "lihat" not in sel[4].source and "narasi_regresi.y(D)" in sel[4].source
