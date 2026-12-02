"""Uji grafik tematik dan pemangkasan heatmap: segmen sintetis, dua bahasa."""
import numpy as np
import pandas as pd

from ricd import qualitative as ql
from ricd import tematik_grafik as tg

SESI = {"KII-A": "Kota Bandung", "KII-B": "Bandung Barat", "FGD-C": "Kota Bandung", "FGD-D": "Kabupaten Bandung"}


def segmen_sintetis():
    g = np.random.default_rng(0)
    kode = [f"K{i:02d}" for i in range(20)]
    baris = []
    kosa = ["sumur", "pompa", "hujan", "sawah", "warga", "bantuan", "tangki", "desa", "musim", "tanah", "kering", "panen"]
    kutipan = [" ".join(g.choice(kosa, 7)) + (" Pak Budi" if i % 7 == 0 else "") + f" {i}" for i in range(150)]
    for i in range(150):
        sesi = g.choice(list(SESI))
        for k in g.choice(kode, g.integers(1, 4), replace=False):
            baris.append({"sesi": sesi, "kutipan": kutipan[i], "kode": k, "jenis": sesi.split("-")[0], "kabupaten": SESI[sesi], "tema": f"T{int(k[1:]) % 5}"})
    return pd.DataFrame(baris).reindex(columns=ql.KOLOM)


def test_semua_dua_bahasa(tmp_path):
    s = segmen_sintetis()
    for bahasa in ("id", "en"):
        hasil = tg.semua(s, bahasa, tmp_path / bahasa, "catatan")
        assert {p.name for p in hasil} == {"kode_teratas.png", "tema_kabupaten.png", "kode_jenis.png", "kookurensi.png", "saturasi.png", "tema_teratas.png",
                                           "kode_per_kabupaten.png", "tema_sesi.png", "kata_teratas.png", "kata_khas.png", "peta_kata_tema.png"}
        assert all(p.stat().st_size > 5000 for p in hasil)


def test_nama_dibuang_dari_kata():
    f = tg._frek(segmen_sintetis())
    assert "budi" in tg._nama(segmen_sintetis()) and "budi" not in set(f["kata"]) and "sumur" in set(f["kata"])


def test_logodds_kata_khas_positif_di_kelompoknya():
    hit = pd.DataFrame({"A": [30, 5, 10], "B": [2, 25, 10]}, index=["x", "y", "z"])
    z = tg._logodds_z(hit)
    assert z.loc["x", "A"] > 1 > -1 > z.loc["x", "B"] and z.loc["y", "B"] > 1 and abs(z.loc["z", "A"]) < 0.5


def test_semua_kosong(tmp_path):
    assert tg.semua(pd.DataFrame(columns=ql.KOLOM), "id", tmp_path) == []


def test_heatmap_dipangkas_dan_diurut(tmp_path, monkeypatch):
    tangkap = {}
    monkeypatch.setattr(ql, "simpan", lambda fig, path, catatan=None: tangkap.update(ax=fig.axes[0]) or path)
    m = pd.DataFrame(np.arange(60 * 3).reshape(60, 3), index=[f"k{i}" for i in range(60)], columns=list("abc"))
    ql.heatmap(m, "Judul", tmp_path / "h.png", ket_baris="top {n} of {total}")
    ax = tangkap["ax"]
    label = [t.get_text() for t in ax.get_yticklabels()]
    assert len(label) == 25 and label[0] == "k59" and label[-1] == "k35"
    assert "top 25 of 60" in ax.get_title("left")
