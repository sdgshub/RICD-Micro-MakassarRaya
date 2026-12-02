import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

from ricd import clean, contoh, regresi
from ricd.form import baca_form

BAHASA = ["id", "en"]


@pytest.fixture(scope="module")
def form():
    return baca_form()


def _sim(n, beta=0.5, seed=3):
    """Track A dibangkitkan dari jumlah ART (efek positif diketahui); lama tinggal hampir kembar usia (kolinear); kabupaten acak."""
    r = np.random.default_rng(seed)
    usia = r.normal(45, 12, n)
    art = r.integers(1, 9, n)
    track = np.where(r.random(n) < 1 / (1 + np.exp(-(beta * (art - 4.5)))), "A", "B")
    return pd.DataFrame({"_id": range(n), "track": track, "d_usia": usia.round(), "d_jumlah_art": art,
                         "d_lama_tinggal": (usia * 0.8 + r.normal(0, 1, n)).round(), "kabupaten": r.choice(["K1", "K2", "K3"], n),
                         "d_jenis_kelamin": r.choice(["laki_laki", "perempuan"], n), "q_status_rt": r.choice(["krt", "anggota"], n),
                         "q_pernah_terdampak": r.choice(["ya", "tidak"], n)})


def test_tanda_terpulihkan_dan_penyaringan(form):
    m = {r["kode"]: r for r in regresi.hitung(_sim(800), form, "en")[0]}["1a"]
    k = m["koef"].set_index("istilah")
    assert m["status"] == "fitted" and k.loc["art", "est"] > 1 and k.loc["art", "p"] < 0.01 and k.loc["art", "lo"] > 1
    assert 1.3 < k.loc["art", "est"] < 2.3  # sebenarnya exp(0.5) = 1.65
    assert not {"usia", "lama"} <= set(k.index)  # kembar kolinear: salah satu dibuang oleh VIF
    assert any(x[0] == "VIF" for x in m["log"])
    assert (m["koef"].groupby("kategori")["p_bh"].apply(lambda s: (s >= m["koef"].loc[s.index, "p"] - 1e-12).all())).all()
    assert m["fit"]["auc"] > 0.5 and m["fit"]["epv"] >= regresi.EPV


def test_epv_membatasi_istilah(form):
    rt = _sim(120, seed=5)
    rt["track"] = np.where(np.arange(120) < 25, "A", "B")  # 25 kejadian: maksimal 2 istilah
    m = {r["kode"]: r for r in regresi.hitung(rt, form, "en")[0]}["1a"]
    assert m["fit"]["istilah"] <= 2 and any(x[0] == "Events per variable" for x in m["log"])


def test_sampel_kecil_dilewati_bersih(form, tmp_path):
    rt = _sim(20)
    hasil, _ = regresi.hitung(rt, form, "id")
    assert hasil and all(r["status"].startswith("dilewati") and r["koef"].empty for r in hasil)
    paths = regresi.semua(rt, form, "id", tmp_path)
    assert [p.name for p in paths] == ["regresi.xlsx"]


def test_pemisahan_sempurna_dilewati(form):
    rt = _sim(200)
    rt["track"] = np.where(rt["d_jumlah_art"] > 4, "A", "B")
    m = {r["kode"]: r for r in regresi.hitung(rt, form, "en")[0]}["1a"]
    assert m["status"].startswith("skipped") and "separation" in m["status"]


def test_gabung_kategori_ordinal(form):
    y = pd.Series(["kurang_lebih_sama"] * 30 + ["agak_lebih_rendah"] * 20 + ["jauh_lebih_rendah"] * 12 + ["hampir_tidak_ada"] * 3)
    log = []
    idx, nama = regresi._gabung_ordinal(y, regresi.urutan(form, "b_pendapatan_rt"), "en", form, "b_pendapatan_rt", log)
    assert idx.nunique() == 3 and nama[-1].count("+") == 1 and len(log) == 1 and "n=3" in log[0][2]


@pytest.mark.parametrize("bahasa", BAHASA)
def test_semua_data_contoh(form, tmp_path, bahasa):
    rt, _ = clean.ratakan(contoh.buat_contoh(form, n=440, seed=2), form)
    paths = regresi.semua(clean.publik(rt), form, bahasa, tmp_path / bahasa, catatan=regresi.T[bahasa]["sheet"][0])
    assert paths[0].name == "regresi.xlsx" and all(p.stat().st_size > 0 for p in paths)
    assert {p.name for p in paths[1:]} <= {"or_mobilitas.png", "or_ordinal.png", "rrr_mobilitas.png", "irr_hitung.png"} and len(paths) > 1
    wb = load_workbook(paths[0])
    assert wb.sheetnames == regresi.T[bahasa]["sheet"]
    koef = pd.read_excel(paths[0], regresi.T[bahasa]["sheet"][0])
    assert list(koef.columns) == regresi.T[bahasa]["kol_koef"] and (koef.iloc[:, 6] > 0).all()
    fit = pd.read_excel(paths[0], regresi.T[bahasa]["sheet"][1])
    assert {"1a", "1b", "2", "3", "4"} <= set(fit.iloc[:, 0].astype(str))


def test_brant_memberi_label_variabel_kategori():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"kabupaten=Kota Bandung": rng.integers(0, 2, 200).astype(float), "x": rng.normal(size=200)})
    X["kabupaten=Kota Bandung"] = X["kabupaten=Kota Bandung"]
    y = pd.Series(rng.integers(0, 3, 200))
    teks = regresi._brant(y, X[["kabupaten=Kota Bandung"]], "id", {"kabupaten": "Kabupaten Bandung"})
    assert isinstance(teks, str) and teks
