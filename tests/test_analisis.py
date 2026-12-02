import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook
from PIL import Image

from ricd.analysis import deskriptif, persen_positif, silang, tabel_silang, tulis_excel
from ricd.charts import batang_silang, semua_diagram
from ricd.form import TEKS, baca_form


@pytest.fixture(scope="module")
def form():
    return baca_form()


@pytest.fixture
def kecil():
    """Delapan rumah tangga yang bisa dihitung tangan."""
    return pd.DataFrame({
        "q_pernah_terdampak": ["ya", "ya", "ya", "tidak", None, "ya", "tidak", "tidak"],
        "kabupaten": ["Kota Bandung"] * 4 + ["Bandung Barat"] * 4,
        "b_pendapatan_rt": ["kurang_lebih_sama", "agak_lebih_rendah", "jauh_lebih_rendah", "hampir_tidak_ada",
                            None, None, None, None],
        "b_adapt_a": ["ya", "ya", "tidak", None, "ya", None, None, None],
        "b_bantuan_diterima": ["truk_air bantuan_pangan", "truk_air", None, "tidak_ada", None, None, None, None],
        "d_usia": [30, 40, 50, np.nan, 20, np.nan, np.nan, np.nan],
    })


@pytest.fixture
def besar():
    """Enam puluh rumah tangga sintetis berskema kontrak clean.ratakan."""
    r = np.random.default_rng(7)
    n = 60
    rt = pd.DataFrame({
        "_id": range(n),
        "q_pernah_terdampak": r.choice(["ya", "tidak"], n, p=[.8, .2]),
        "b_beli_air": r.choice(["ya", "tidak"], n),
        "b_pendapatan_rt": r.choice(["kurang_lebih_sama", "agak_lebih_rendah", "jauh_lebih_rendah", "hampir_tidak_ada"], n),
        "q_grup_sampel": r.choice(["1", "2", "3", "4", "5"], n),
        "d_jenis_kelamin": r.choice(["laki_laki", "perempuan"], n),
        "q_status_rt": r.choice(["krt", "anggota"], n),
        "b_bantuan_cukup": np.where(r.random(n) < .3, None, r.choice(["tidak_sama_sekali", "sebagian_besar"], n)),
        "d_usia": r.integers(18, 80, n),
    })
    rt["track"] = rt["q_grup_sampel"].map({"1": "A", "2": "A", "3": "A", "4": "B", "5": "B"})
    rt["kabupaten"] = r.choice(["Kota Bandung", "Kabupaten Bandung", "Bandung Barat"], n)
    for k in "abcdef":
        rt[f"b_adapt_{k}"] = r.choice(["ya", "tidak"], n, p=[.2 + .1 * "abcdef".index(k), .8 - .1 * "abcdef".index(k)])
    return rt


def test_deskriptif_sheet_dan_bahasa(besar, form):
    for b, ya in (("id", "Ya"), ("en", "Yes")):
        d = deskriptif(besar, form, b)
        assert list(d) == ["frekuensi", "pilihan_ganda", "numerik", "adaptasi"]
        t = TEKS[b]
        assert list(d["frekuensi"].columns) == [t["pertanyaan"], t["pilihan"], t["n"], t["persen"]]
        assert ya in set(d["frekuensi"][t["pilihan"]])
        assert t["pertanyaan"] in d["numerik"].columns and len(d["numerik"]) == 1  # hanya d_usia
        assert len(d["adaptasi"]) == 6
        assert d["pilihan_ganda"].empty  # tidak ada kolom select_multiple


def test_persen_dihitung_tangan(kecil, form):
    d = deskriptif(kecil, form, "id")
    f = d["frekuensi"]
    ter = f[f["Pertanyaan"].str.startswith("Dalam 10 tahun terakhir")].set_index("Pilihan")
    # 7 menjawab: 4 ya, 3 tidak
    assert ter.loc["Ya", "Jumlah"] == 4 and ter.loc["Ya", "Persen responden (%)"] == pytest.approx(400 / 7)
    assert ter.loc["Tidak", "Jumlah"] == 3
    assert persen_positif(kecil, "q_pernah_terdampak") == pytest.approx(400 / 7)
    # POSITIF: tiga dari empat yang menjawab lebih rendah
    assert persen_positif(kecil, "b_pendapatan_rt") == pytest.approx(75.0)
    assert np.isnan(persen_positif(kecil, "tidak_ada_kolom"))
    ad = d["adaptasi"].iloc[0]
    assert (ad["Jumlah ya"], ad["Jumlah menjawab"]) == (3, 4) and ad["Persen responden (%)"] == pytest.approx(75.0)
    num = d["numerik"].iloc[0]
    assert (num["Jumlah"], num["Rata-rata"], num["Median"]) == (4, pytest.approx(35.0), pytest.approx(35.0))


def test_pilihan_ganda(kecil, form):
    g = deskriptif(kecil, form, "en")["pilihan_ganda"]
    # 3 responden menjawab; truk_air dipilih 2
    truk = g.iloc[0]
    assert truk["Count"] == 2 and truk["Respondents (%)"] == pytest.approx(200 / 3)
    assert g["Count"].sum() == 4  # 2 + 1 + 1 pilihan dari 3 responden


def test_silang_p_dan_none(form):
    rt = pd.DataFrame({"q_pernah_terdampak": ["ya"] * 3 + ["tidak"] + ["tidak"] * 3 + ["ya"], "track": ["A"] * 4 + ["B"] * 4})
    j, pr, p = silang(rt, form, "q_pernah_terdampak", "track", "id")
    assert j.to_numpy().tolist() == [[3, 1], [1, 3]] and pr.to_numpy().tolist() == [[75, 25], [25, 75]]
    assert p == pytest.approx(0.4795, abs=1e-3)  # chi2 = 0,5 dengan koreksi Yates, db 1
    assert list(j.columns) == ["Ya", "Tidak"] and j.index.name == "Track sampel"
    # semua jawab sama, satu kolom saja: tidak bisa diuji
    assert silang(rt.assign(q_pernah_terdampak="ya"), form, "q_pernah_terdampak", "track", "id")[2] is None
    # satu kelompok saja
    assert silang(rt.assign(track="A"), form, "q_pernah_terdampak", "track", "id")[2] is None
    # tanpa data atau kolom tidak ada
    j0, pr0, p0 = silang(rt, form, "b_beli_air", "track", "id")
    assert j0.empty and pr0.empty and p0 is None


def test_silang_pilihan_tanpa_jawaban_dibuang_dan_urut_form(form):
    rt = pd.DataFrame({"b_pendapatan_rt": ["jauh_lebih_rendah", "kurang_lebih_sama", "jauh_lebih_rendah", "kurang_lebih_sama"],
                       "q_grup_sampel": ["4", "4", "1", "1"]})
    j, _, p = silang(rt, form, "b_pendapatan_rt", "q_grup_sampel", "id")
    assert list(j.columns) == ["Kurang lebih sama", "Jauh lebih rendah"]  # urutan form, tanpa pilihan kosong
    assert j.index[0].startswith("Seluruh anggota") and p is not None


def test_tabel_silang(besar, form):
    t = tabel_silang(besar, form, "en")
    tab = t["q_pernah_terdampak x track"]
    assert "p (chi-square)" in tab.columns and tab["p (chi-square)"].notna().sum() == 1
    assert "q_pernah_terdampak x q_pernah_terdampak" not in t
    assert all(k.split(" x ")[0] in besar.columns for k in t)


def test_tulis_excel(tmp_path):
    panjang = "b_hasil_panen_hilang x q_grup_sampel"
    d = pd.DataFrame({"a": ["x" * 90, "y"], "persen": [33.3333, 50.0], "p (chi-square)": [0.00001, np.nan]})
    tulis_excel({panjang: d, panjang + " lagi": d, "a/b:c": d.set_index("a")}, tmp_path / "sub" / "t.xlsx")
    wb = load_workbook(tmp_path / "sub" / "t.xlsx")
    assert len(wb.sheetnames) == 3 and all(len(s) <= 31 for s in wb.sheetnames)
    assert len({s.lower() for s in wb.sheetnames}) == 3 and not any(c in s for s in wb.sheetnames for c in "/:")
    ws = wb[wb.sheetnames[0]]
    assert ws["A1"].font.bold and ws.column_dimensions["A"].width == 60 and ws.column_dimensions["B"].width < 20
    assert ws["B2"].number_format == "0.0" and ws["C2"].number_format == "0.0000"
    assert ws["B2"].value == pytest.approx(33.3333)


def test_semua_diagram_dua_bahasa(besar, form, tmp_path):
    for b in ("id", "en"):
        paths = semua_diagram(besar, form, b, tmp_path / b / "grafik", contoh=(b == "en"))
        nama = {p.name for p in paths}
        assert all(p.exists() and Image.open(p).format == "PNG" for p in paths)
        assert {"frek_q_pernah_terdampak.png", "adaptasi.png", "silang_q_pernah_terdampak_track.png",
                "silang_b_pendapatan_rt_kabupaten.png"} <= nama
        # indikator tanpa kolom di rt dilewati; potong yang sama dengan indikator juga
        assert not any(n.startswith("silang_c_ada_pergi") for n in nama)
        assert len(paths) == len(nama)


def test_batang_silang_gabung_lebih_dari_delapan(tmp_path):
    persen = pd.DataFrame(np.full((2, 10), 10.0), index=["A (n=5)", "B (n=7)"], columns=[f"opsi {i}" for i in range(10)])
    assert batang_silang(persen, "Judul", tmp_path / "x.png", "Jawaban", bahasa="en").exists()
