"""Uji grafik lanjutan pada data contoh (survei) dan segmen sintetis, dua bahasa."""
import numpy as np
import pandas as pd
import pytest

from ricd import clean, contoh, lanjutan_grafik as lg
from ricd import qualitative as ql
from ricd.config import LOKASI_SESI, TRIANGULASI
from ricd.form import baca_form

NAMA = {"alur_mobilitas.png", "alasan_pergi.png", "tujuan_pergi.png", "adaptasi_kabupaten.png", "adaptasi_track.png",
        "kombinasi_adaptasi.png", "korelasi_indikator.png", "jaringan_kode.png", "sentralitas.png", "triangulasi_sebar.png"}


@pytest.fixture(scope="module")
def form():
    return baca_form()


@pytest.fixture(scope="module")
def data(form):
    rt, pergi = clean.ratakan(contoh.buat_contoh(form, n=300, seed=3), form)
    return clean.publik(rt), clean.publik(pergi)


@pytest.fixture(scope="module")
def segmen():
    g = np.random.default_rng(0)
    kode = [*TRIANGULASI, *(f"K{i:02d}" for i in range(24))]
    baris = []
    for i in range(160):
        sesi = g.choice(list(LOKASI_SESI))
        for k in g.choice(kode, g.integers(1, 5), replace=False):
            baris.append({"sesi": sesi, "kutipan": f"q{i}", "kode": k, "jenis": sesi.split("-")[0], "kabupaten": LOKASI_SESI[sesi]})
    return pd.DataFrame(baris).reindex(columns=ql.KOLOM)


@pytest.mark.parametrize("bahasa", ["id", "en"])
def test_semua(tmp_path, form, data, segmen, bahasa):
    rt, pergi = data
    hasil = lg.semua(rt, pergi, segmen, form, bahasa, tmp_path, "catatan")
    assert {p.name for p in hasil} == NAMA
    assert all(p.stat().st_size > 5000 for p in hasil)


def test_semua_kosong(tmp_path, form, data, segmen):
    rt, pergi = data
    assert lg.semua(rt.iloc[0:0], pergi.iloc[0:0], segmen.iloc[0:0], form, "id", tmp_path) == []


def test_wilson():
    lo, hi = lg._wilson(0, 10)
    assert lo == pytest.approx(0, abs=1e-9) and 0 < hi < 40
    lo, hi = lg._wilson(5, 10)
    assert lo < 50 < hi and lo + hi == pytest.approx(100)
