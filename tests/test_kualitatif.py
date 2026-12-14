"""Uji modul kualitatif dan triangulasi: data kualitatif asli (dilewati bila kosong) + rt sintetis."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


from ricd import qualitative as ql  # noqa: E402
from ricd import triangulasi as tr  # noqa: E402
from ricd.config import KATA_KUNCI, PII, TRIANGULASI  # noqa: E402
from ricd.form import baca_form, urutan  # noqa: E402

KABUPATEN = ["Kabupaten Maros", "Kota Makassar"]  # wilayah Makassar Raya; dulu nama Bandung tersalin dari repo Bandung
JAWABAN = ["Pakai sumur dan beli galon dari PDAM", "Gagal panen, penghasilan turun", "Ada bantuan tangki dari BPBD",
           "Semoga ada perbaikan saluran", "Pindah ke kota untuk kerja", "tidak tahu"]


@pytest.fixture(scope="module")
def form():
    return baca_form()


@pytest.fixture(scope="module")
def segmen():
    s = ql.baca_segmen()
    if s.empty:
        pytest.skip("folder data/kualitatif kosong")
    return s


@pytest.fixture(scope="module")
def rt(form):
    """rt sintetis sesuai skema kontrak: kode pilihan, kabupaten, track, teks terbuka dan satu kolom PII."""
    g, n = np.random.default_rng(1), 90
    df = pd.DataFrame({"_id": range(n), "kabupaten": g.choice(KABUPATEN, n), "track": g.choice(["A", "B"], n)})
    for q in {q for qs in TRIANGULASI.values() for q in qs}:
        df[q] = g.choice(urutan(form, q), n)
    for q in ("b_sumber_air_baru", "d_harapan", "b_keadilan_air"):
        df[q] = g.choice(JAWABAN, n)
    df.loc[:5, "d_harapan"] = np.nan
    df["a_nama_responden"] = "Budi pindah"
    df["a_desa"] = "Mekarwangi"
    return df


def test_baca_segmen(segmen):
    assert {"sesi", "kode", "kutipan", "makna", "jenis", "kabupaten", "tema", "keyakinan"} <= set(segmen)
    assert not segmen.duplicated(["sesi", "kutipan", "kode"]).any()
    assert not segmen["kode"].str.contains(",").any()
    assert set(segmen["jenis"]) <= {"KII", "FGD"}
    assert segmen["kabupaten"].notna().all() and segmen["tema"].notna().all()
    baru = segmen[segmen["kode"].str.startswith("BARU-")]
    assert baru.empty or set(baru["tema"]) == {"Kode baru"}


def test_baca_segmen_kosong(tmp_path):
    s = ql.baca_segmen([tmp_path])
    assert s.empty and "kode" in s


def test_matriks(segmen):
    assert ql.matriks_kode_sesi(segmen).to_numpy().sum() == len(segmen)
    assert ql.matriks_kode_kabupaten(segmen).to_numpy().sum() == len(segmen)
    for satuan in ("segmen", "sesi"):
        m = ql.kookurensi_kode(segmen, satuan)
        assert m.equals(m.T) and list(m.index) == list(m.columns)
        assert (np.diag(m) >= m.max(axis=1)).all()
    assert np.diag(ql.kookurensi_kode(segmen)).sum() == len(segmen)
    with pytest.raises(ValueError):
        ql.kookurensi_kode(segmen, "kabupaten")


def test_frekuensi_kata_dan_contoh(segmen):
    f = ql.frekuensi_kata(segmen["kutipan"], top=20)
    assert len(f) == 20 and f["frekuensi"].is_monotonic_decreasing
    assert f["kata"].str.len().ge(3).all() and not set(f["kata"]) & ql.STOPWORDS
    c = ql.contoh_kutipan(segmen, "SUMBER-AIR", k=3)
    assert len(c) == 3 and (c["keyakinan"] == "tinggi").all()
    assert ql.contoh_kutipan(segmen, "TIDAK-ADA").empty


def test_teks_terbuka(rt, form):
    t = ql.teks_terbuka(rt, form)
    assert list(t.columns) == ["_id", "kabupaten", "track", "pertanyaan", "jawaban", "kode_otomatis"]
    assert set(t["pertanyaan"]) == {"b_sumber_air_baru", "d_harapan", "b_keadilan_air"}  # PII dan lokasi tidak ikut
    assert len(t) == 3 * len(rt) - 6 and "Budi" not in " ".join(t["jawaban"])
    kode = t.loc[t["jawaban"].str.contains("sumur"), "kode_otomatis"]
    assert kode.str.contains("SUMBER-AIR").all() and (t.loc[t["jawaban"] == "tidak tahu", "kode_otomatis"] == "").all()
    assert set(", ".join(t["kode_otomatis"]).split(", ")) - {""} <= set(KATA_KUNCI) and not set(PII) & set(t["pertanyaan"])


@pytest.mark.parametrize("bahasa", ["id", "en"])
def test_triangulasi(rt, segmen, form, bahasa):
    tab = tr.triangulasi(rt, segmen, form, bahasa)
    h = tr._header(bahasa)
    kab = set(KABUPATEN) | {tr.SEMUA[bahasa]}
    assert len(tab) == len(kab) * len(TRIANGULASI)
    assert set(tab[h["kabupaten"]]) == kab and not tab.duplicated([h["kabupaten"], h["kode"]]).any()
    assert tab[h["persen_positif"]].between(0, 100).all()
    semua = tab[tab[h["kabupaten"]] == tr.SEMUA[bahasa]].set_index(h["kode"])
    assert semua.loc["BANTUAN", h["segmen"]] == (segmen["kode"] == "BANTUAN").sum()
    label = baca_form()["tanya"]["b_beli_air"]["label"][bahasa]
    assert label in semua.loc["SUMBER-AIR", h["indikator"]]
    assert semua.loc["BANTUAN", h["kutipan"]] != ""


@pytest.mark.parametrize("bahasa", ["id", "en"])
def test_keluaran(rt, segmen, form, bahasa, tmp_path):
    hasil = ql.ringkasan_tematik(segmen, rt, form, bahasa, tmp_path / bahasa, contoh=True)
    assert all(p.exists() and p.stat().st_size > 0 for p in hasil)
    assert {p.name for p in hasil} == {"tematik.xlsx", "heatmap_sesi.png", "heatmap_kab.png", "heatmap_koo.png", "heatmap_auto.png"}
    sheet = pd.read_excel(hasil[0], sheet_name=None)
    assert len(sheet) == 7 and ql.TXT[bahasa]["sheet_sesi"] in sheet
    assert list(sheet[ql.TXT[bahasa]["sheet_contoh"]].columns[:2]) == [ql.TEKS[bahasa]["kode"], ql.TEKS[bahasa]["tema"]]
    png = tr.diagram_triangulasi(tr.triangulasi(rt, segmen, form, bahasa), bahasa, tmp_path / bahasa / "tri.png", "catatan")
    assert png.exists() and png.stat().st_size > 0


def test_segmen_kosong_tidak_gagal(rt, form, tmp_path):
    kosong = ql.baca_segmen([tmp_path])
    assert ql.ringkasan_tematik(kosong, rt, form, "id", tmp_path / "o")[0].exists()
    assert len(tr.triangulasi(rt, kosong, form, "en")) == (len(KABUPATEN) + 1) * len(TRIANGULASI)
