"""Penggantian label grafik bahasa Inggris per frasa."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ricd import label_en  # noqa: E402


def test_frasa_diganti_angka_tetap(monkeypatch):
    monkeypatch.setattr(label_en, "_kamus", {"Kelembagaan": "Institutions", "air": "water"})
    assert label_en.fragmen("Kelembagaan (n = 392)") == ["Kelembagaan"]
    assert label_en.teks("Kelembagaan (n = 392)") == "Institutions (n = 392)"
    assert label_en.teks("air\nKelembagaan") == "water\nInstitutions"
    assert label_en.teks("airnya") == "airnya"  # hanya frasa utuh
    assert label_en.kata({"air": 3, "water": 2, "sumur": 1}, Path("o/en/x.png")) == {"water": 5, "sumur": 1}
    assert label_en.kata({"air": 3}, Path("o/id/x.png")) == {"air": 3}


def test_label_sumbu_grafik_en(monkeypatch):
    monkeypatch.setattr(label_en, "_kamus", {"Bantuan": "Assistance"})
    for folder, harap in (("en", "Assistance (n = 5)"), ("id", "Bantuan (n = 5)")):
        fig, ax = plt.subplots()
        ax.barh(["Bantuan (n = 5)"], [5])
        ax.set_title("Bantuan", loc="left")
        label_en.gambar(fig, Path("o") / folder / "x.png")
        fig.canvas.draw()
        assert ax.get_yticklabels()[0].get_text() == harap and ax.get_title(loc="left") == harap.split(" (")[0]
        plt.close(fig)


def test_wilayah_dalam_nama_instansi():
    w = label_en.wilayah
    assert w("Dinsos Kab Bandung, Dinsos Kota Bandung") == "Dinsos Bandung Regency, Dinsos Bandung City"
    assert w("BPBD KBB") == "BPBD West Bandung Regency"
    assert w("West Bandung Regency (KBB)") == "West Bandung Regency (KBB)"
    assert w("KII-BPBD-KBB") == "KII-BPBD-WestBandungRegency"


def test_label_dibungkus_diterjemahkan_utuh(monkeypatch):
    monkeypatch.setattr(label_en, "_kamus", {"Lembaga statistik/kependudukan": "Statistics/population agency"})
    assert label_en.teks("Lembaga statis\ntik/kependuduk\nan") == "Statistics/population\nagency"
