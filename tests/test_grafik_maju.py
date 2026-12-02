"""Uji grafik dan narasi lanjutan multivariat pada data contoh (survei) dan segmen sintetis, dua bahasa."""
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ricd import clean, contoh, grafik_maju as gm, narasi_maju as nm
from ricd import qualitative as ql
from ricd.config import LOKASI_SESI, TRIANGULASI
from ricd.form import baca_form

NAMA = {"radar_kabupaten.png", "radar_track.png", "radar_adaptasi.png", "pca_desa.png", "mca.png", "mosaik.png", "likert_divergen.png",
        "ridgeline.png", "violin.png", "paralel_desa.png", "slope_track.png", "lorenz_air.png", "treemap_tema.png", "chord_kode.png"}
DILARANG = re.compile(r"karena|sebab|akibat|menyebabkan|memengaruhi|pengaruh|efek|dipicu|mendorong|turlap|Cara baca|Temuan|\u2014", re.I)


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
            baris.append({"sesi": sesi, "kutipan": f"q{i}", "kode": k, "jenis": sesi.split("-")[0], "kabupaten": LOKASI_SESI[sesi],
                          "tema": f"Tema {int(k[-1], 36) % 9}" if k.startswith("K") else k.title()})
    return pd.DataFrame(baris).reindex(columns=ql.KOLOM)


def test_gini_dan_lorenz():
    assert gm.gini([1, 1, 1, 1]) == pytest.approx(0)
    assert gm.gini([1, 2, 3, 4]) == pytest.approx(0.25)
    assert gm.gini([0, 0, 0, 1]) == pytest.approx(0.75)
    assert np.isnan(gm.gini([])) and np.isnan(gm.gini([0, 0]))
    assert gm.lorenz([1, 3]).tolist() == pytest.approx([0, 0.25, 1])


def test_mca_dimensi():
    g = np.random.default_rng(1)
    kat = [g.integers(0, k, 200) for k in (2, 3, 2, 4)]
    Z = np.hstack([np.eye(k)[v] for k, v in zip((2, 3, 2, 4), kat)])
    kol, bar, ine, sup = gm.mca(Z, Z)
    assert kol.shape == (11, 7) and bar.shape == (200, 7) and sup.shape == kol.shape  # J - Q dimensi
    assert ine.sum() == pytest.approx(100)
    assert np.allclose(sup, kol)  # kategori tambahan = kategori aktif memberi koordinat sama
    dua = np.eye(2)[kat[0]]
    assert gm.mca(np.hstack([dua, dua]))[2][0] == pytest.approx(100)  # dua peubah identik: satu dimensi


def test_squarify():
    nilai = np.array([9, 6, 4, 3, 2, 1.0])
    kotak = np.array(gm.squarify(nilai, 1, 2, 10, 6))
    luas = kotak[:, 2] * kotak[:, 3]
    assert luas.sum() == pytest.approx(60)
    assert luas / luas.sum() == pytest.approx(nilai / nilai.sum())
    assert (kotak[:, 0] >= 1 - 1e-9).all() and (kotak[:, 0] + kotak[:, 2] <= 11 + 1e-9).all()
    assert (kotak[:, 1] >= 2 - 1e-9).all() and (kotak[:, 1] + kotak[:, 3] <= 8 + 1e-9).all()


def test_pca_ragam():
    skor, muat, v = gm.pca(np.random.default_rng(2).normal(size=(12, 5)))
    assert v.sum() == pytest.approx(100) and skor.shape == (12, 5) and muat.shape == (5, 5)


@pytest.mark.parametrize("bahasa", ["id", "en"])
def test_semua(tmp_path, form, data, segmen, bahasa):
    rt, pergi = data
    hasil = gm.semua(rt, pergi, segmen, form, bahasa, tmp_path, "catatan")
    nama = {p.name for p in hasil}
    assert {"radar_kabupaten.png", "radar_track.png", "mosaik.png", "likert_divergen.png", "ridgeline.png", "treemap_tema.png",
            "chord_kode.png"} <= nama
    assert nama <= NAMA
    assert all(p.stat().st_size > 5000 for p in hasil)


def test_semua_kosong(tmp_path, form, data, segmen):
    rt, pergi = data
    assert gm.semua(rt.iloc[0:0], pergi.iloc[0:0], segmen.iloc[0:0], form, "id", tmp_path) == []


def test_narasi(tmp_path, form, data, segmen):
    rt, pergi = data
    D = SimpleNamespace(rt=rt, pergi=pergi, segmen=segmen, form=form, o=tmp_path)
    b = nm.BAGIAN[0]
    assert b["judul"] == "Analisis lanjutan: pola multivariat" and len(b["isi"]) == 14
    for png, f in b["isi"]:
        assert png.startswith("05_lanjutan/maju/") and png.endswith(".png")
        teks = getattr(nm, f.split(".")[1])(D)
        assert isinstance(teks, str) and teks and not DILARANG.search(teks), f
    kosong = SimpleNamespace(rt=rt.iloc[0:0], pergi=pergi.iloc[0:0], segmen=segmen.iloc[0:0], form=form, o=tmp_path)
    assert all(isinstance(getattr(nm, f.split(".")[1])(kosong), str) for _, f in b["isi"])
    assert not DILARANG.search(b["pengantar"])
