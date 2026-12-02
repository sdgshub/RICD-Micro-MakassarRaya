import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ricd import clean, contoh, narasi_regresi as nr, regresi_kurva as rk
from ricd.form import baca_form

BAHASA = ["id", "en"]
BARU = ["kurva_logit", "roc_kalibrasi", "kurva_ordinal", "kurva_multinomial", "kurva_poisson", "linier", "diagnostik"]


@pytest.fixture(scope="module")
def form():
    return baca_form()


def _sim(n=800, seed=3):
    """Track A naik dengan jumlah ART (efek diketahui); bulan kurang air Poisson dengan log-laju naik 0.18 per ART."""
    r = np.random.default_rng(seed)
    usia = r.normal(45, 12, n)
    art = r.integers(1, 9, n)
    return pd.DataFrame({"_id": range(n), "track": np.where(r.random(n) < 1 / (1 + np.exp(-0.5 * (art - 4.5))), "A", "B"),
                         "d_usia": usia.round(), "d_jumlah_art": art, "d_lama_tinggal": (usia * 0.8 + r.normal(0, 1, n)).round(),
                         "kabupaten": r.choice(["K1", "K2", "K3"], n), "d_jenis_kelamin": r.choice(["laki_laki", "perempuan"], n),
                         "q_status_rt": r.choice(["krt", "anggota"], n), "q_pernah_terdampak": r.choice(["ya", "tidak"], n),
                         "b_bulan_air_kurang": r.poisson(np.exp(0.2 + 0.18 * (art - 4.5)))})


def test_logit_di_nol_sampai_satu(form):
    m = {r["kode"]: r for r in rk._pasang(_sim(), form, "en") if "res" in r}
    fig, _, s = rk._logit(m, "en", None)
    assert s["kunci"] == "art" and len(s["garis"]) == 3
    for g in s["garis"]:
        assert all(0 <= lo <= p <= hi <= 1 for lo, p, hi in zip(g["lo"], g["p"], g["hi"]))
        assert g["p"][1] > g["p"][0]
    X = m["1a"]["X"]
    eta, _ = rk._lin(m["1a"]["res"], rk._baris(X, "art", rk._grid(X, "art")))
    assert 0 < rk.expit(eta).min() and rk.expit(eta).max() < 1


def test_poisson_eksponensial_monoton(form):
    hasil = rk._pasang(_sim(1200), form, "en")
    r = rk._poisson_model(hasil, "en")[0]
    k = rk._kuat(r)
    X, res = r["X"], r["res"]
    g = rk._grid(X, k)
    mu = np.exp(rk._lin(res, rk._baris(X, k, g))[0])
    assert k == "art" and np.all(np.diff(mu) > 0) and np.allclose(np.diff(np.log(mu), 2), 0, atol=1e-9)
    _, _, s = rk._poisson(hasil, "en", None)
    assert 1.1 < s[0]["irr"] < 1.3 and s[0]["lo"][1] < s[0]["mu"][1] < s[0]["hi"][1]   # sebenarnya exp(0.18) = 1.20


@pytest.mark.parametrize("bahasa", BAHASA)
def test_semua_data_contoh(form, tmp_path, bahasa):
    rt, _ = clean.ratakan(contoh.buat_contoh(form, n=440, seed=2), form)
    paths = rk.semua(clean.publik(rt), form, bahasa, tmp_path / bahasa, catatan="contoh")
    assert paths and {p.name for p in paths} <= {f"{n}.png" for n in BARU} and all(p.stat().st_size > 0 for p in paths)
    ringkas = json.loads((tmp_path / bahasa / rk.JSON).read_text(encoding="utf-8"))
    assert set(ringkas) == {p.stem for p in paths}
    for g in ringkas["kurva_logit"]["garis"]:
        assert all(0 <= v <= 1 for v in g["lo"] + g["p"] + g["hi"])
    assert all(abs(sum(a) - 1) < 1e-6 for a in (ringkas["kurva_multinomial"]["p_rendah"], ringkas["kurva_ordinal"]["p_tinggi"]))


def test_sampel_kecil_dilewati_bersih(form, tmp_path):
    (tmp_path / "kurva_logit.png").write_bytes(b"basi")
    assert rk.semua(_sim(20), form, "id", tmp_path) == [] and not (tmp_path / "kurva_logit.png").exists()
    assert json.loads((tmp_path / rk.JSON).read_text(encoding="utf-8")) == {}


def test_narasi_kurva(form, tmp_path):
    rt, _ = clean.ratakan(contoh.buat_contoh(form, n=440, seed=2), form)
    rk.semua(clean.publik(rt), form, "id", tmp_path / "06_regresi")
    for f in BARU:
        s = getattr(nr, f)(SimpleNamespace(o=tmp_path))
        assert len(s) > 100 and "—" not in s and "turlap" not in s and "Cara baca" not in s and "Temuan" not in s
    assert "bukan tren" in nr.kurva_logit(SimpleNamespace(o=tmp_path)) and "belum tersedia" in nr.kurva_logit(SimpleNamespace(o=tmp_path / "x"))
