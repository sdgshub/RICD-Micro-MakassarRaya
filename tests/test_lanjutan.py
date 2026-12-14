import numpy as np
import pandas as pd
import pytest
import networkx as nx

from ricd import lanjutan
from ricd.config import LOKASI_SESI, QUAL_DIRS
from ricd.form import TEKS, baca_form

BAHASA = ["id", "en"]


@pytest.fixture(scope="module")
def form():
    return baca_form()


@pytest.fixture(scope="module")
def segmen():
    """Segmen berkode asli dalam skema kontrak: satu kode per baris, tema dari Codebook."""
    berkas = [p for d in QUAL_DIRS for p in sorted(d.glob("Kodifikasi*.xlsx"))]
    if not berkas:
        pytest.skip("tidak ada Kodifikasi*.xlsx")
    seg = pd.concat([pd.read_excel(p, "Segmen berkode") for p in berkas])
    cb = pd.concat([pd.read_excel(p, "Codebook") for p in berkas]).drop_duplicates("kode")
    seg = seg.assign(kode=seg["kode"].str.split(", ")).explode("kode")
    seg["jenis"] = seg["sesi"].str.split("-").str[0]
    seg["kabupaten"] = seg["sesi"].map(LOKASI_SESI)
    seg["tema"] = seg["kode"].map(cb.set_index("kode")["topik_analisis"])
    return seg[["sesi", "kode", "kutipan", "makna", "jenis", "kabupaten", "tema"]].reset_index(drop=True)


@pytest.fixture(scope="module")
def rt_pergi():
    rng = np.random.default_rng(1)
    n = 80
    grup = rng.choice(list("12345"), n)
    rt = pd.DataFrame({"_id": range(n), "q_grup_sampel": grup, "track": np.where(np.isin(grup, ["1", "2", "3"]), "A", "B")})
    rt.loc[[3, 4], "track"] = np.nan  # NaN pada tingkat awal harus diabaikan
    m = 120
    pergi = pd.DataFrame({"_id": rng.integers(0, n, m), "urutan": 1,
                          "c_alasan_kering": rng.choice(["alasan_utama", "salah_satu", "tidak", None], m),
                          "c_tujuan": rng.choice(["kecamatan_sama", "kabupaten_lain", "provinsi_lain", "luar_negeri", None], m)})
    return rt, pergi


@pytest.mark.parametrize("bahasa", BAHASA)
def test_sankey_survei(tmp_path, form, rt_pergi, bahasa):
    rt, pergi = rt_pergi
    p = lanjutan.sankey_survei(rt, pergi, form, bahasa, tmp_path / "s" / "sankey.html")
    html = p.read_text()
    assert "cdn.plot.ly" in html and "sankey" in html
    assert f"{TEKS[bahasa]['track']} A" in html and "nan" not in html.lower().replace("financ", "")


@pytest.mark.parametrize("bahasa", BAHASA)
def test_sankey_tema(tmp_path, segmen, bahasa):
    p = lanjutan.sankey_tema(segmen, bahasa, tmp_path / "tema.html")
    html = p.read_text()
    assert "Kota Makassar" in html and "KII" in html and "Sumber air" in html


@pytest.mark.parametrize("bahasa", BAHASA)
def test_jaringan_kode(tmp_path, segmen, bahasa):
    out = lanjutan.jaringan_kode(segmen, bahasa, tmp_path / bahasa)
    assert set(out) == {"png", "graphml", "csv"} and all(p.stat().st_size > 0 for p in out.values())
    tabel = pd.read_csv(out["csv"])
    assert list(tabel.columns) == lanjutan._T[bahasa]["kolom"]
    G = nx.read_graphml(out["graphml"])
    assert set(tabel.iloc[:, 0]) == set(G) and G.number_of_edges() > 0
    assert tabel.iloc[:, 3].between(0, 1).all()


@pytest.mark.parametrize("bahasa", BAHASA)
def test_jaringan_kata_dan_cloud(tmp_path, segmen, bahasa):
    out = lanjutan.jaringan_kata(segmen["kutipan"], bahasa, tmp_path / bahasa, min_bobot=3, top=40)
    G = nx.read_graphml(out["graphml"])
    assert out["png"].exists() and 0 < len(G) <= 40
    assert min(d["weight"] for *_, d in G.edges(data=True)) >= 3
    png = lanjutan.word_cloud(segmen["kutipan"], tmp_path / bahasa / "wc.png", judul="Kutipan", catatan=TEKS[bahasa]["contoh"])
    assert png.stat().st_size > 0


@pytest.mark.parametrize("bahasa", BAHASA)
def test_kosong_tidak_error(tmp_path, form, bahasa):
    kosong = pd.DataFrame()
    assert lanjutan.sankey_survei(kosong, kosong, form, bahasa, tmp_path / "a.html") is None
    assert lanjutan.sankey_survei(pd.DataFrame({"_id": [1], "track": [None], "q_grup_sampel": [None]}), kosong, form, bahasa, tmp_path / "a.html") is None
    assert lanjutan.sankey_tema(kosong, bahasa, tmp_path / "b.html") is None
    assert lanjutan.jaringan_kode(kosong, bahasa, tmp_path) is None
    assert lanjutan.jaringan_kode(pd.DataFrame(columns=["sesi", "kutipan", "kode"]), bahasa, tmp_path) is None
    # satu kode per segmen: tidak ada pasangan, jadi tidak ada sisi
    assert lanjutan.jaringan_kode(pd.DataFrame({"sesi": ["s"], "kutipan": ["q"], "kode": ["A"]}), bahasa, tmp_path) is None
    for teks in (pd.Series([], dtype=str), pd.Series([None, ""]), pd.Series(["yang dan di"])):
        assert lanjutan.jaringan_kata(teks, bahasa, tmp_path) is None
        assert lanjutan.word_cloud(teks, tmp_path / "wc.png") is None
    assert not list(tmp_path.iterdir())
