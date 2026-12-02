"""Pembakuan isian bebas sejarah kekeringan lewat kamus kategori."""
import pandas as pd

from ricd import sejarah


def test_kamus_dan_jawaban_baru(monkeypatch):
    monkeypatch.setattr(sejarah, "kamus", lambda: {
        "a_tahun_terparah": {"2026": {"kategori": "2026", "nilai": 2026}},
        "a_lama_kekeringan": {"6 bulan": {"kategori": "6 sampai 11 bulan", "nilai": 6}},
        "a_jumlah_musim_masalah": {}, "a_bandingkan_10_tahun": {"makin parah": {"frekuensi": "Tidak disebut", "dampak": "Lebih parah"}}})
    rt = pd.DataFrame({"_id": [1, 2, 3], "kabupaten": ["Kota Bandung"] * 3, "a_tahun_terparah": [" 2026 ", "2030-an", None],
                       "a_lama_kekeringan": ["6  Bulan", None, None], "a_jumlah_musim_masalah": ["sering", None, None],
                       "a_bandingkan_10_tahun": ["Makin parah", "x", None]})
    d = sejarah.baca(rt)
    assert len(d) == 2 and d.loc[0, "tahun"] == "2026" and d.loc[0, "lama_nilai"] == 6
    assert d.loc[1, "tahun"] == sejarah.BELUM and d.loc[0, "jumlah"] == sejarah.BELUM and d.loc[0, "dampak"] == "Lebih parah"
    t = sejarah.frekuensi(d["tahun"], "tahun", "en")
    assert list(t.index) == ["2026", "Not yet categorised"] and t["persen"].sum() == 100
