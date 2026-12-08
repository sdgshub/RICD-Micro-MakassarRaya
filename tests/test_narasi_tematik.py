"""Uji narasi tematik: fungsi di BAGIAN ada, jalur PNG valid, teks terisi pada data contoh, data nyata, dan data kosong."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ricd import clean, contoh, narasi_tematik as nt
from ricd import qualitative as ql
from ricd.config import LOKASI_SESI, OUT, PROC, QUAL_DIRS, TRIANGULASI
from ricd.form import baca_form

FUNGSI = [f.split(".")[1] for b in nt.BAGIAN for _, f in b["isi"]]
ADA_SEGMEN = {"saturasi", "tema_teratas", "kode_teratas", "tema_kabupaten", "kode_per_kabupaten", "kode_jenis", "tema_sesi", "kookurensi", "kata_teratas",
              "kata_khas", "peta_kata_tema", "bubble_tema", "sankey_tema", "jaringan_kode", "sentralitas"}


@pytest.fixture(scope="module")
def form():
    return baca_form()


@pytest.fixture(scope="module")
def D(form):
    rt, pergi = clean.ratakan(contoh.buat_contoh(form, n=300, seed=3), form)
    g = np.random.default_rng(0)
    kode = [*TRIANGULASI, *(f"K{i:02d}" for i in range(24))]
    kosa = ["sumur", "pompa", "hujan", "sawah", "warga", "bantuan", "tangki", "desa", "musim", "tanah", "kering", "panen"]
    baris = []
    for i in range(240):
        sesi = g.choice(list(LOKASI_SESI))
        kutipan = " ".join(g.choice(kosa, 7)) + f" {i}"
        for k in g.choice(kode, g.integers(1, 5), replace=False):
            baris.append({"sesi": sesi, "kutipan": kutipan, "kode": k, "jenis": sesi.split("-")[0], "kabupaten": LOKASI_SESI[sesi],
                          "tema": f"Tema {kode.index(k) % 6}"})
    seg = pd.DataFrame(baris).reindex(columns=ql.KOLOM)
    return SimpleNamespace(rt=clean.publik(rt), pergi=clean.publik(pergi), cek=pd.DataFrame(), segmen=seg, form=form, o=OUT / "id")


def test_fungsi_dan_jalur_ada():
    assert len(FUNGSI) == 32 and len(set(FUNGSI)) == 32
    assert all(callable(getattr(nt, f)) for f in FUNGSI)
    ada_kii = any(any(p.glob("Kodifikasi*.xlsx")) for p in QUAL_DIRS)  # Makassar: KII/FGD belum dikode, grafik tematik belum ada
    for b in nt.BAGIAN:
        assert b["judul"] and b["pengantar"] and "—" not in b["pengantar"]
        for png, _ in b["isi"]:
            assert png is None or (OUT / "id" / png).exists() or not (OUT / "id").exists() or not ada_kii, png


def test_sankey_dampak_menyebut_html():
    assert "sankey_dampak.html" in nt.BAGIAN[2]["pengantar"]


@pytest.mark.parametrize("nama", FUNGSI)
def test_contoh_berisi_teks(D, nama):
    fn = getattr(nt, nama)
    teks = fn(D)
    assert isinstance(teks, str) and teks.strip()
    for kata in ("—", "menyebabkan", "mengakibatkan"):
        assert kata not in teks
    try:
        fn.__wrapped__(D)  # galat selain data kurang tidak boleh tersembunyi di balik catatan
    except nt._Kosong:
        pass
    if nama in ADA_SEGMEN:
        assert teks.strip() and "Temuan" not in teks and "Cara baca" not in teks


@pytest.mark.parametrize("nama", FUNGSI)
def test_data_kosong_tidak_galat(D, nama):
    kosong = SimpleNamespace(rt=D.rt.iloc[0:0], pergi=D.pergi.iloc[0:0], cek=D.cek, segmen=D.segmen.iloc[0:0], form=D.form, o=D.o)
    teks = getattr(nt, nama)(kosong)
    assert isinstance(teks, str) and teks.strip()


@pytest.mark.skipif(not (PROC / "rumah_tangga_final.csv").exists(), reason="data final belum ada")
def test_data_nyata_tanpa_galat():
    from ricd import buku
    d = buku.muat()
    for nama in FUNGSI:
        try:
            assert getattr(nt, nama).__wrapped__(d).strip(), nama
        except nt._Kosong:
            pass  # data nyata boleh kurang untuk satu grafik; galat lain tidak boleh
