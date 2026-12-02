"""Uji diagram teknis: lima PNG dua bahasa dari data contoh, nama enumerator tidak pernah ada di teks figur."""
from pathlib import Path

import matplotlib.text
import pytest

from ricd import clean, contoh, periksa, teknis
from ricd.form import baca_form

KELUAR = Path("/private/tmp/claude-501/teknis_cek")


@pytest.fixture(scope="module")
def data():
    form = baca_form()
    rt, pergi = clean.ratakan(contoh.buat_contoh(form), form)
    cek, cap = periksa.seleksi(periksa.periksa(rt, pergi, form))
    return cek, rt, cap


@pytest.mark.parametrize("bahasa", ["id", "en"])
def test_semua_lima_png_dan_enumerator_disamarkan(data, bahasa, monkeypatch):
    cek, rt, cap = data
    teks = []

    def simpan(fig, path, catatan=None):
        teks.extend(x.get_text() for x in fig.findobj(matplotlib.text.Text))
        return asli(fig, path, catatan)

    asli = teknis.simpan
    monkeypatch.setattr(teknis, "simpan", simpan)
    paths = teknis.semua(cek, rt, cap, bahasa, KELUAR / f"uji_{bahasa}", catatan="x")
    assert [p.name for p in paths] == ["kurva_kumulatif.png", "durasi.png", "kuota_sel.png", "peringatan.png", "enumerator.png"]
    assert all(p.stat().st_size > 5000 for p in paths)
    semua = "\n".join(teks).casefold()
    nama = {" ".join(str(x).split()).casefold() for x in rt["a_enumerator"].dropna()}
    assert nama and not [n for n in nama if n in semua]
    assert "E01" in semua.upper() and "\u2014" not in semua
