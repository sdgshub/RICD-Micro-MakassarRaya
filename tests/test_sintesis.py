"""Uji diagram sintesis: data sintetis, dua bahasa, dan pelewatan bila data terlalu kecil."""
import re

import numpy as np
import pandas as pd
import pytest

from ricd import sintesis
from ricd.config import INDIKATOR_UTAMA, POSITIF, TRIANGULASI
from ricd.form import baca_form

BAHASA = ["id", "en"]
KEC = {"Kabupaten Maros": "Bontoa", "Kota Makassar": "Tallo"}
NAMA = {"sankey_dampak.html", "sankey_dampak.png", "sankey_tema.png", "heatmap_desa.png", "heatmap_kelompok.png", "skor_dampak.png",
        "konvergensi.png", "waktu_pergi.png", "bubble_tema.png"}


@pytest.fixture(scope="module")
def form():
    return baca_form()


@pytest.fixture(scope="module")
def data():
    g = np.random.default_rng(0)
    n = 150
    kab = g.choice(sintesis.URUT_KAB, n)
    grup = g.choice(list("12345"), n)
    ada = g.random(n) < 0.5
    rt = pd.DataFrame({"_id": range(n), "kabupaten": kab, "a_kecamatan": [KEC[k] for k in kab], "q_grup_sampel": grup,
                       "a_desa": [f"{g.choice(['Desa ', 'Kelurahan ', ''])}{d}" for d in g.choice(["Aluna", "Bukit", "Cemara", "Dahlia"], n)],
                       "q_pernah_terdampak": np.where(ada, "ya", "tidak")})
    qs = {*INDIKATOR_UTAMA, *sintesis.DAMPAK, *(q for v in TRIANGULASI.values() for q in v), *(q for v in sintesis.ADAPTASI.values() for q in v)}
    for q in sorted(qs - {"q_pernah_terdampak"}):
        pos = sorted(POSITIF.get(q, {"ya"}))[0]
        rt[q] = np.where(ada | q.startswith("c_"), g.choice([pos, "tidak"], n), None)
    kode = [*TRIANGULASI, "K1", "K2", "K3"]
    segmen = pd.DataFrame({"kabupaten": g.choice(sintesis.URUT_KAB, 400), "kode": g.choice(kode, 400),
                           "tema": g.choice([f"Tema {i}" for i in range(15)], 400)})
    pergi = pd.DataFrame({"_id": g.integers(0, n, 60), "c_tahun_pergi": g.choice(["2019", "sekitar 2015", "2024 awal", "lama", "2008"], 60)})
    return rt, pergi, segmen


@pytest.mark.parametrize("bahasa", BAHASA)
def test_semua(tmp_path, form, data, bahasa):
    rt, pergi, segmen = data
    hasil = sintesis.semua(rt, pergi, segmen, form, bahasa, tmp_path / bahasa, "catatan")
    assert {p.name for p in hasil} == NAMA and all(p.stat().st_size > 5000 for p in hasil)
    html = (tmp_path / bahasa / "sankey_dampak.html").read_text()
    assert "cdn.plot.ly" in html and sintesis._T[bahasa]["kepala_dampak"][1] in html and not re.search(r"\bnan\b", html.lower())


def test_data_kecil(tmp_path, form, data):
    rt, pergi, segmen = data
    assert sintesis.semua(rt.head(10), pergi.head(3), segmen.head(5), form, "id", tmp_path) == []
    assert sintesis.semua(rt.drop(columns="kabupaten"), None, None, form, "en", tmp_path) == [tmp_path / "sankey_dampak.html", tmp_path / "sankey_dampak.png",
                                                                                           tmp_path / "heatmap_kelompok.png"]


def test_skor_dan_strategi():
    rt = pd.DataFrame({"q_pernah_terdampak": ["tidak", "ya", "ya", "ya"],
                       "b_beli_air": [None, "ya", "tidak", None], "b_ganti_sumber_air": [None, "ya", "tidak", None],
                       "b_layanan_terganggu": [None, "tidak", "tidak", None], "b_pendapatan_rt": [None, "jauh_lebih_rendah", "kurang_lebih_sama", None],
                       "b_hasil_panen_hilang": [None, "tidak_ada", "tidak_ada", None],
                       "b_adapt_a": [None, "ya", "ya", None], "b_adapt_b": [None, "ya", "tidak", None], "b_adapt_e": [None, "ya", "tidak", None]})
    s = sintesis.skor_dampak(rt)
    assert s.tolist()[:3] == [0, 3, 0] and np.isnan(s.iloc[3])
    assert sintesis.strategi_utama(rt).tolist() == ["tidak", "pangan", "pangan", "tidak"]


def test_desa_gabung_ejaan():
    rt = pd.DataFrame({"a_desa": ["Desa Jelekong", "Kelurahan Jelengkong", "jelekong", "Pasir Jati", "pasirjati", "Desa Pasirjati"]})
    d = sintesis._desa(rt)
    assert d.nunique() == 2 and d.iloc[0] == d.iloc[1] == d.iloc[2] and d.iloc[3] == d.iloc[4] == d.iloc[5]
