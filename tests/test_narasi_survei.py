import pandas as pd
import pytest

from ricd import buku, clean, contoh, narasi_survei as N, silang_lanjut
from ricd.config import OUT, PROC

pytestmark = pytest.mark.skipif(not (PROC / "rumah_tangga_final.csv").exists(), reason="data final belum ada (jalankan run.py analisis)")
from ricd.form import baca_form


def _fungsi():
    return [f.split(".")[1] for b in N.BAGIAN for _, f in b["isi"]]


def test_bagian_fungsi_dan_png():
    assert len(N.BAGIAN) == 4  # status, profil responden, dampak, silang
    for b in N.BAGIAN:
        assert b["judul"] and b["pengantar"].count("\n\n") in (1, 2, 3)
        for png, f in b["isi"]:
            assert f.startswith("narasi_survei.") and callable(getattr(N, f.split(".")[1]))
            assert png is None or (OUT / "id" / png).exists(), png


@pytest.fixture(scope="module")
def d_nyata():
    return buku.muat()


def test_narasi_data_nyata(d_nyata):
    for f in _fungsi():
        teks = getattr(N, f)(d_nyata)
        assert isinstance(teks, str) and teks.strip() and "Cara baca" not in teks, f


@pytest.fixture(scope="module")
def d_contoh(tmp_path_factory):
    form = baca_form()
    semua, _ = clean.ratakan(contoh.buat_contoh(form, n=300, seed=3), form)
    rt = clean.publik(semua)
    o = tmp_path_factory.mktemp("id")
    silang_lanjut.semua(rt, form, "id", o / "02_cross_section" / "uji")
    return buku.SimpleNamespace(rt=rt, form=form, o=o, pergi=pd.DataFrame(), segmen=None,
                                cek=pd.read_csv(buku.PROC / "status_responden.csv"))


def test_narasi_data_contoh_tidak_galat(d_contoh):
    for f in _fungsi():
        teks = getattr(N, f)(d_contoh)
        assert isinstance(teks, str) and teks and "tidak dapat dihitung" not in teks, f


def test_data_kosong_tidak_galat(d_nyata, tmp_path):
    kosong = buku.SimpleNamespace(rt=d_nyata.rt.iloc[:0], form=d_nyata.form, o=tmp_path, pergi=d_nyata.pergi.iloc[:0],
                                  segmen=None, cek=d_nyata.cek.iloc[:0])
    for f in _fungsi():
        assert isinstance(getattr(N, f)(kosong), str), f
