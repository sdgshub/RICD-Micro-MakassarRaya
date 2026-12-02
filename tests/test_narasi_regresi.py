from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from ricd import buku, narasi_regresi as nr
from ricd.config import OUT, PROC

pytestmark = pytest.mark.skipif(not (PROC / "rumah_tangga_final.csv").exists(), reason="data final belum ada (jalankan run.py analisis)")

KOEF = ["model", "hasil", "kategori / varian", "istilah", "referensi", "ukuran", "rasio", "CI bawah", "CI atas", "p (Wald)", "p (BH)"]
FIT = ["model", "hasil", "status", "n", "dibuang", "kejadian pembatas", "istilah", "EPV", "R2 McFadden", "AIC", "p (LR)", "p (HL)", "AUC",
       "dispersi", "AIC NB", "catatan"]
FUNGSI = [f.split(".")[1] for _, f in nr.BAGIAN[0]["isi"]]


def _contoh(tmp_path, p_bh=0.5):
    """regresi.xlsx kecil berbentuk sama: 1a (logit), 4 (NB terpilih), 2 dilewati."""
    (tmp_path / "06_regresi").mkdir()
    k = pd.DataFrame([["1a", "Track A vs B", None, "Lama tinggal (per 10 tahun)", "-", "OR", 0.5, 0.4, 0.6, p_bh, p_bh],
                      ["4", "Bulan kekurangan air", "Negatif binomial", "Ganti sumber air (vs tidak)", "tidak", "IRR", 2.0, 0.9, 4.0, p_bh, p_bh]], columns=KOEF)
    f = pd.DataFrame([["1a", "Track A vs B", "dipasang", 100, 0, 40, 4, 10.0, 0.2, 90.0, 0.001, 0.01, 0.8, None, None, ""],
                      ["4", "Bulan kekurangan air", "dipasang", 100, 0, 40, 4, 10.0, 0.1, 90.0, 0.001, None, None, 3.0, 70.0, ""],
                      ["2", "Kondisi setelah pindah (lebih tinggi = lebih buruk)", "dilewati: galat numerik", 90] + [None] * 12], columns=FIT)
    s = pd.DataFrame([["1a", "Track A vs B", "Data hilang", "Layanan terganggu (vs tidak)", "56% hilang (> 5%), tidak ditawarkan"]],
                     columns=["model", "hasil", "langkah", "item", "alasan"])
    with pd.ExcelWriter(tmp_path / "06_regresi" / "regresi.xlsx") as w:
        for n, d in (("koefisien", k), ("kecocokan", f), ("penyaringan", s)):
            d.to_excel(w, sheet_name=n, index=False)
    return SimpleNamespace(o=tmp_path)


def test_bagian_dan_png():
    b = buku.BAGIAN[-1]
    assert b is nr.BAGIAN[0] and b["pengantar"].strip()
    for png, fungsi in b["isi"]:
        assert hasattr(nr, fungsi.split(".")[1]) and (png is None or (OUT / "id" / png).exists())


@pytest.mark.parametrize("nama", FUNGSI)
def test_data_nyata(nama):
    d = SimpleNamespace(o=OUT / "id")
    s = getattr(nr, nama)(d)
    assert isinstance(s, str) and len(s) > 100 and "—" not in s


@pytest.mark.parametrize("nama", FUNGSI)
def test_berkas_tidak_ada(nama, tmp_path):
    s = getattr(nr, nama)(SimpleNamespace(o=tmp_path))
    assert isinstance(s, str) and s.strip()


@pytest.mark.parametrize("nama", FUNGSI)
def test_contoh_kecil(nama, tmp_path):
    s = getattr(nr, nama)(_contoh(tmp_path))
    assert isinstance(s, str) and s.strip()


def test_tanpa_signifikan_dan_artefak(tmp_path):
    assert "Tidak ada istilah yang signifikan" in nr.logit(_contoh(tmp_path))
    t = Path(tmp_path / "x")
    t.mkdir()
    s = nr.logit(_contoh(t, 0.001))
    assert "Artefak desain" in s and "Hosmer-Lemeshow" in s and "kalibrasi kurang baik" in s


def test_nb_terpilih_dan_dilewati(tmp_path):
    d = _contoh(tmp_path)
    assert "negatif binomial" in nr.hitung(d) and "dilewati" in nr.ordinal(d)
    assert "2 dari 3 model terpasang" in nr.ringkasan(d)
