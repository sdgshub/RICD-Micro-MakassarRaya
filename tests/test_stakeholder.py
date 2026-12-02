"""Uji stakeholder mapping KII dengan data aktor dan relasi kecil buatan."""
import pandas as pd

from ricd import narasi_stakeholder as N
from ricd import stakeholder as S

AKTOR = pd.DataFrame([
    {"aktor": "Dinsos", "tingkat": "Kabupaten/kota", "dimensi": "Perlindungan sosial", "peran": "logistik", "kaitan_ricd": "x",
     "inti": "ya", "matriks": "ya", "pra_bencana": "Tagana", "tanggap_darurat": "dapur umum", "pasca_bencana": "", "ricd": "V K"},
    {"aktor": "Desa", "tingkat": "Kecamatan dan desa", "dimensi": "Komunitas", "peran": "surat", "kaitan_ricd": "y",
     "inti": "ya", "matriks": "ya", "pra_bencana": "", "tanggap_darurat": "permohonan", "pasca_bencana": "", "ricd": "P K"},
    {"aktor": "Warga", "tingkat": "Komunitas dan swasta", "dimensi": "Komunitas", "peran": "beli air", "kaitan_ricd": "z",
     "inti": "ya", "matriks": "tidak", "pra_bencana": "", "tanggap_darurat": "", "pasca_bencana": "", "ricd": "P V K"}])
REL = pd.DataFrame({"sesi": "s", "asal": ["Desa", "Dinsos", "Dinsos", "Warga", "Desa", "Dinsos"],
                    "tujuan": ["Dinsos", "Warga", "Desa", "Desa", "Warga", "Warga"],
                    "jenis": ["rujukan", "bantuan", "data", "rujukan", "bantuan", "bantuan"],
                    "fase": ["rutin", "tanggap darurat", "rutin", "rutin", "pasca-bencana", "Tanggap darurat (Agustus)"],
                    "dasar": "", "hipotetis": False})


def test_semua_dan_narasi(tmp_path, monkeypatch):
    AKTOR.to_csv(tmp_path / "aktor_kii.csv", index=False)
    REL.to_csv(tmp_path / "relasi_aktor_kii.csv", index=False)
    monkeypatch.setattr(S, "QUAL_DIRS", [tmp_path])
    aktor, rel = S.muat()
    assert set(rel["fase"]) <= set(S.FASE) and (rel["fase"] == "tanggap darurat").sum() == 2
    seg = pd.DataFrame({"sesi": ["KII-A", "KII-A", "KII-B"], "kode": ["SUMBER-AIR", "BANTUAN", "MOBILITAS"], "jenis": "KII"})
    rt = pd.DataFrame({"b_beli_air": ["ya", "tidak"]})
    out = S.semua(rt, seg, tmp_path / "o")
    for nama in ("02_peta_lapis", "03_peran_ricd_fase", "04_pengaruh_keterlibatan", "05_instansi_dimensi_ricd",
                 "06_jaringan_komunitas", "08_jenis_relasi_fase"):
        assert (tmp_path / "o" / f"{nama}.png").exists(), nama
    assert S.ego(rel, tmp_path / "ego.png", pusat=("Dinsos", "Tidak ada")).exists()
    assert all(p.exists() for p in out) and (tmp_path / "o" / "sentralitas_aktor.csv").exists()
    D = type("D", (), {"segmen": seg})
    for _, f in N.BAGIAN[0]["isi"]:
        teks = getattr(N, f.split(".")[1])(D)
        assert isinstance(teks, str) and "tidak dapat dihitung" not in teks, f


def test_tanpa_berkas_kosong(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "QUAL_DIRS", [tmp_path])
    assert S.muat() == (None, None) and S.semua(pd.DataFrame(), pd.DataFrame(), tmp_path) == []
