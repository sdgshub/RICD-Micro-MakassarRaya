"""Uji kategori profil responden dari teks bebas dan keluaran grafik/Excel."""
import numpy as np
import pandas as pd

from ricd import profil

P, D, A, L = (profil.TEKS_BEBAS[i][3] for i in (0, 1, 2, 3))


def test_kategori_teks_bebas():
    assert profil.kategori("Buruh tani", P) == "Pertanian dan peternakan"
    assert profil.kategori("ibu rumah tangga", P).startswith("Tidak bekerja")
    assert profil.kategori("sumur gali, sanyo", A) == "Sumur bor/pompa listrik"
    assert profil.kategori("SMA (anak)", D) == "SMA/SMK" and profil.kategori("ngontrak", L) == "Sewa/kontrak"
    assert profil.kategori("xyz", P) == profil.LAIN["id"] and profil.kategori("  ", P) is np.nan


def test_semua_menulis_grafik(tmp_path):
    rt = pd.DataFrame({"d_pekerjaan_krt": ["petani", "pedagang", "supir", "petani"], "d_usia": [25, 40, 61, 50],
                       "kabupaten": ["A", "A", "B", "B"], "track": ["A", "B", "A", "B"], "desa": ["Ampekale", "Buloa"] * 2})
    paths = profil.semua(rt, "en", tmp_path)
    assert (tmp_path / "profil.xlsx").exists() and len(paths) == 2 * 4 + 1 + 2 and all(p.exists() for p in paths)
    assert {"donut_total.png", "donut_01_desa.png", "donut_02_desa.png"} <= {p.name for p in paths}
