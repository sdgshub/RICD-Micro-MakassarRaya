from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ricd import clean, contoh, narasi_uji as N, periksa, uji_data as U
from ricd.config import OUT
from ricd.form import baca_form

FORM0 = {"tanya": {}}
FUNGSI = [f.split(".")[1] for b in N.BAGIAN for _, f in b["isi"]]
DILARANG = ["Cara baca", "Temuan", "turlap", "—", "menyebabkan", "akibat", "karena", "pengaruh", "tidak dapat dihitung"]


def test_putusan_normal_dan_miring():
    r = np.random.default_rng(1)
    d = pd.DataFrame({"normal": r.normal(50, 10, 300), "miring": r.lognormal(0, 1, 300), "cacah": r.poisson(0.4, 300)})
    t = U.normalitas(d, FORM0, "id").set_index("kode")
    ya, tidak = U.teks("normal", "id"), U.teks("tidak_normal", "id")
    assert t.loc["normal", "putusan"] == ya
    assert t.loc["miring", "putusan"] == tidak
    assert t.loc["cacah", "putusan"] == tidak
    assert t.loc["cacah", "jenis"] == U.teks("diskrit", "id") and t.loc["miring", "jenis"] == "kontinu"
    assert t.loc["normal", "ad"] < t.loc["normal", "ad_krit"] < t.loc["miring", "ad"]
    assert U.normalitas(d.assign(normal=1.0), FORM0, "en").shape[0] == 3  # variabel tanpa variasi tidak membuat galat


def test_pilihan_uji_beda():
    r = np.random.default_rng(2)
    n1, n2 = r.normal(0, 1, 80), r.normal(1.5, 1, 80)
    e1, e2 = r.lognormal(0, 1, 80), r.lognormal(1, 1, 80)
    a = U._banding([n1, n2], ["A", "B"], "id")
    assert a["uji_utama"].startswith("Welch t") and a["p_utama"] == a["p_welch"] < 0.001 and a["d"] < 0 and a["r_rb"] < 0
    b = U._banding([e1, e2], ["A", "B"], "id")
    assert b["uji_utama"].startswith("Mann-Whitney") and b["p_utama"] == b["p_mw"] < 0.001
    c = U._banding([n1, n2, r.normal(0, 1, 80)], ["A", "B", "C"], "en")
    assert c["uji_utama"].startswith("One-way ANOVA") and c["p_utama"] == c["p_anova"] < 0.001 and c["tinggi"] == "B"
    d = U._banding([e1, e2, e1[::-1]], ["A", "B", "C"], "id")
    assert d["uji_utama"].startswith("Kruskal-Wallis") and 0 <= d["eps2"] < 1
    sama = U._banding([n1, r.normal(0, 1, 80)], ["A", "B"], "id")
    assert sama["p_utama"] > 0.05


def test_bh_dan_kelompok_kecil():
    assert U._bh([0.01, 0.02, 0.03, np.nan]) == pytest.approx([0.03, 0.03, 0.03, np.nan], nan_ok=True)
    r = np.random.default_rng(3)
    d = pd.DataFrame({"track": ["A"] * 30 + ["B"] * 30 + ["C"] * 3, "x": r.normal(size=63)})
    beda, pasca = U.uji_beda(d, FORM0, "id")
    assert beda["k"].tolist() == [2] and pasca.empty  # kelompok n < 5 dilewati


def test_margin_rumus():
    assert U.POPULASI["gabungan"] == 399055
    assert U._margin(420, U.POPULASI["gabungan"]) == pytest.approx(4.877, abs=1e-3)  # Sampling Makassar 420 HH, tanpa bobot
    # v7 skenario Bontoa 200: DEFF bobot 1.65, margin gabungan berbobot 6.27%; per lokasi 7.05, 9.32, 9.76
    dw = U._deff_bobot(pd.Series({"Bontoa": 200, "Biringkanaya": 115, "Tallo": 105}))
    assert dw == pytest.approx(1.65, abs=5e-3) and U._margin(420, U.POPULASI["gabungan"], dw) == pytest.approx(6.27, abs=5e-3)
    assert [round(U._margin(n, U.POPULASI[k]), 2) for k, n in (("Bontoa", 200), ("Biringkanaya", 115), ("Tallo", 105))] == [7.05, 9.32, 9.76]
    assert U._deff_bobot(pd.Series({"Tallo": 105})) == 1.0
    assert np.isnan(U._margin(0, 1000))


@pytest.fixture(scope="module")
def d_contoh(tmp_path_factory):
    form = baca_form()
    semua, _ = clean.ratakan(contoh.buat_contoh(form, n=300, seed=3), form)
    rt = clean.publik(semua)
    r = np.random.default_rng(4)
    sel = periksa.kuota_sel().drop_duplicates("desa")[["kecamatan", "desa"]]
    i = r.integers(0, len(sel), len(rt))
    cek = pd.DataFrame({"_id": rt["_id"], "status": "final", "durasi_menit": r.gamma(2, 12, len(rt)).round(1),
                        "kelengkapan": r.uniform(0.9, 1, len(rt)).round(3), "track": rt["track"],
                        "jenis_kelamin": rt["d_jenis_kelamin"], "kecamatan": sel["kecamatan"].to_numpy()[i],
                        "desa_baku": sel["desa"].to_numpy()[i]})
    o = tmp_path_factory.mktemp("out")
    for b in ("id", "en"):
        U.semua(rt, cek, form, b, o / b / "07_uji_statistik", catatan="DATA CONTOH")
    return SimpleNamespace(rt=rt, cek=cek, form=form, o=o / "id", dasar=o)


def test_semua_contoh(d_contoh):
    for b in ("id", "en"):
        f = d_contoh.dasar / b / "07_uji_statistik"
        x = pd.ExcelFile(f / "uji_statistik.xlsx")
        assert x.sheet_names == ["distribusi", "uji_beda", "pasca", "kecocokan_sampel", "margin_error", "nonrespons"]
        assert len(x.parse("distribusi")) >= 10 and len(x.parse("uji_beda")) > 0 and len(x.parse("margin_error")) == 6  # gabungan, 3 lokasi, 2 kabupaten/kota
        assert x.parse("kecocokan_sampel")["df"].between(1, 2).all()  # kecamatan 3 lokasi: df 2
        for png in ("distribusi", "qq", "uji_beda", "margin_error"):
            assert (f / f"{png}.png").stat().st_size > 5000


def test_bagian_png_dan_narasi_contoh(d_contoh):
    assert len(N.BAGIAN) == 1 and N.BAGIAN[0]["judul"] == "Uji distribusi, normalitas, dan uji beda"
    assert N.BAGIAN[0]["pengantar"].count("\n\n") in (1, 2, 3)
    for png, f in N.BAGIAN[0]["isi"]:
        assert f.startswith("narasi_uji.") and callable(getattr(N, f.split(".")[1]))
        assert png is None or (d_contoh.o / png).exists(), png
    for f in FUNGSI:
        teks = getattr(N, f)(d_contoh)
        assert teks.strip() and teks != N.CATUJI, f
        assert not [w for w in DILARANG if w in teks], (f, [w for w in DILARANG if w in teks])


def test_berkas_hilang_hanya_catatan(tmp_path):
    for f in FUNGSI:
        assert getattr(N, f)(SimpleNamespace(o=tmp_path)) == N.CATUJI


@pytest.mark.skipif(not (OUT / "id" / "07_uji_statistik").exists(), reason="output analisis belum ada")
def test_png_bagian_ada_di_output_nyata():
    for png, _ in N.BAGIAN[0]["isi"]:
        assert png is None or (OUT / "id" / png).exists(), png
