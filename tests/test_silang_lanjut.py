import pandas as pd
import pytest
from openpyxl import load_workbook

from ricd import clean, contoh, silang_lanjut
from ricd.form import baca_form
from ricd.silang_lanjut import T, cramer_v, wilson

BAHASA = ["id", "en"]


@pytest.fixture(scope="module")
def form():
    return baca_form()


@pytest.fixture(scope="module")
def rt(form):
    semua, _ = clean.ratakan(contoh.buat_contoh(form, n=300, seed=3), form)
    return clean.publik(semua)


def test_wilson_dan_cramer():
    lo, hi = wilson(5, 10)
    assert (lo, hi) == pytest.approx((23.66, 76.34), abs=0.01)
    assert all(pd.isna(x) for x in wilson(0, 0))
    assert cramer_v([[10, 20], [30, 40]]) == pytest.approx(0.0891, abs=1e-4)
    assert cramer_v([[10, 0], [0, 10]]) == pytest.approx(1.0)
    assert pd.isna(cramer_v([[5, 5]]))


@pytest.mark.parametrize("bahasa", BAHASA)
def test_semua(tmp_path, form, rt, bahasa):
    paths = silang_lanjut.semua(rt, form, bahasa, tmp_path, catatan="CONTOH")
    assert sorted(p.name for p in paths) == ["asosiasi.png", "forest_d_jenis_kelamin.png", "forest_kabupaten.png",
                                             "forest_track.png", "uji_silang.xlsx"]
    assert all(p.stat().st_size > 0 for p in paths)
    t = T[bahasa]
    wb = load_workbook(tmp_path / "uji_silang.xlsx")
    assert wb.sheetnames == t["sheet"]
    a = pd.read_excel(tmp_path / "uji_silang.xlsx", t["sheet"][0])
    assert (a[t["lo"]] <= a[t["pct"]] + 1e-9).all() and (a[t["pct"]] <= a[t["hi"]] + 1e-9).all()
    b = pd.read_excel(tmp_path / "uji_silang.xlsx", t["sheet"][1])
    ok = b[t["p_bh"]].notna()
    assert ok.any() and (b.loc[ok, t["p_bh"]] >= b.loc[ok, t["p"]] - 1e-12).all()
    assert b[t["v"]].dropna().between(0, 1).all()


def test_tanpa_data(tmp_path, form):
    assert silang_lanjut.semua(pd.DataFrame({"_id": []}), form, "id", tmp_path) == []
