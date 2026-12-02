"""Uji instrumen: CSV terbaca dan lengkap, kode ada di codebook, teks pertanyaan persis ada di dokumen sumber, cakupan."""
import re

import pandas as pd
import pytest

from ricd import instrumen as ins

SUMBER = ins.DIR / "sumber"
KOLOM = ["instrumen", "bagian", "nomor", "pertanyaan_id", "pertanyaan_en", "kode", "sumber"]
# butir per dokumen sumber: 50 + 1 probing (20a), 44, dan butir "Ruang Lingkup" ToR
JUMLAH = {"Panduan_FGD_Kekeringan.txt": 51, "ToR_FGD.txt": 12, "ToR_KII_Pemerintah_Desa.txt": 10,
          "ToR_Wawancara_Instansi.txt": 16, "Kuesioner_KII_Kekeringan.txt": 44}


def _norm(t):
    return re.sub(r"\s+", " ", t).strip()


@pytest.fixture(scope="module")
def instr():
    return ins.baca_instrumen()


@pytest.fixture(scope="module")
def teks():
    return {f: _norm((SUMBER / f).read_text(encoding="utf-8")) for f in JUMLAH}


def test_kolom_dan_isi(instr):
    assert list(instr.columns) == KOLOM
    assert set(instr["instrumen"]) == {"FGD", "KII_desa", "KII_instansi", "Kuesioner_KII"}
    assert instr.drop(columns="kode").ne("").all().all()  # hanya kode yang boleh kosong
    assert not instr.duplicated(["instrumen", "sumber", "nomor"]).any()
    assert set(instr["sumber"]) == set(JUMLAH)


def test_jumlah_per_sumber(instr, teks):
    assert instr.groupby("sumber").size().to_dict() == JUMLAH
    # Panduan dan Kuesioner: satu baris per butir bernomor di dokumen, ditambah probing bersuffiks huruf
    for f in ("Panduan_FGD_Kekeringan.txt", "Kuesioner_KII_Kekeringan.txt"):
        n_dok = len(re.findall(r"^\d+\. ", (SUMBER / f).read_text(encoding="utf-8"), re.M))
        assert instr[(instr["sumber"] == f) & instr["nomor"].str.isdigit()].shape[0] == n_dok


def test_kode_ada_di_codebook(instr):
    cb = set(ins.baca_codebook()["kode"])
    pakai = {k for v in instr["kode"] for k in v.split("; ") if k}
    assert pakai <= cb


def test_codebook():
    cb = ins.baca_codebook()
    asli = pd.read_csv(SUMBER / "codebook_kekeringan.csv", dtype=str)
    assert cb["kode"].is_unique
    assert cb[["kode", "topik_analisis", "definisi"]].equals(asli)
    assert cb[["topik_en", "definisi_en"]].ne("").all().all()


def test_pertanyaan_persis_di_sumber(instr, teks):
    for r in instr.itertuples():
        awal = "• " if r.sumber.startswith("ToR") else f"{r.nomor}. " if r.nomor.isdigit() else ""
        assert awal + _norm(r.pertanyaan_id) in teks[r.sumber], (r.sumber, r.nomor)
        assert _norm(r.bagian) in teks[r.sumber], (r.sumber, r.bagian)


def test_cakupan_buatan():
    q = pd.DataFrame({"instrumen": "FGD", "nomor": ["1", "2", "3", "4"], "pertanyaan_id": list("abcd"),
                      "kode": ["DEF", "PRAKTIK; TANTANGAN", "MOBILITAS", ""]})
    seg = pd.DataFrame({"sesi": ["FGD-A", "FGD-A", "FGD-A", "KII-B"], "kutipan": ["x", "y", "y", "x"],
                        "kode": ["DEF", "PRAKTIK", "TANTANGAN", "DEF"], "jenis": ["FGD", "FGD", "FGD", "KII"]})
    c = ins.cakupan(seg, q).set_index("nomor")
    assert c["jumlah_fgd"].tolist() == [1, 1, 0, 0]
    assert c["jumlah_kii"].tolist() == [1, 0, 0, 0]
    assert c["jumlah_segmen"].tolist() == [2, 1, 0, 0]  # segmen y berkode ganda dihitung sekali
    assert c["status"].tolist() == ["tergali", "tergali", "belum tergali", "tanpa kode"]
    kosong = ins.cakupan(seg.iloc[0:0], q)
    assert kosong["jumlah_segmen"].eq(0).all()
    assert kosong["status"].tolist() == ["belum tergali"] * 3 + ["tanpa kode"]


def test_cakupan_data_asli(instr):
    from ricd.qualitative import baca_segmen
    seg = baca_segmen()
    if seg.empty:
        pytest.skip("tidak ada Kodifikasi*.xlsx")
    c = ins.cakupan(seg, instr)
    assert len(c) == len(instr)
    assert set(c["status"]) <= {"tergali", "belum tergali", "tanpa kode"}
    assert c.loc[c["kode"] == "", "jumlah_segmen"].eq(0).all()
