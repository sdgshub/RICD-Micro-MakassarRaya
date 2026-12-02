"""Pertanyaan KII/FGD dan codebook sebagai data terstruktur, untuk menautkan segmen kualitatif ke pertanyaan asli."""
import numpy as np
import pandas as pd

from .config import ROOT

DIR = ROOT / "instrumen"


def _baca(nama):
    # dtype teks: nomor seperti "20a" atau "1.1" tidak boleh jadi angka; sel kosong tetap "" (bukan NaN)
    return pd.read_csv(DIR / nama, dtype=str, keep_default_na=False)


def baca_instrumen():
    """Gabungan pertanyaan_fgd.csv dan pertanyaan_kii.csv, satu baris per pertanyaan."""
    return pd.concat([_baca("pertanyaan_fgd.csv"), _baca("pertanyaan_kii.csv")], ignore_index=True)


def baca_codebook():
    """Codebook dengan topik_en dan definisi_en."""
    return _baca("codebook.csv")


def cakupan(segmen, instrumen):
    """Per pertanyaan: kode, jumlah segmen FGD/KII yang memakai salah satu kodenya, dan status.

    Segmen yang membawa dua kode milik pertanyaan yang sama dihitung sekali. Status "tanpa kode" untuk
    butir administratif (persetujuan, GPS, nama petugas) yang tidak punya kode, supaya tidak tampak "belum tergali".
    """
    kunci = [c for c in ("sesi", "kutipan") if c in segmen]  # satu segmen = (sesi, kutipan)

    def pakai(kode):
        s = segmen[segmen["kode"].isin([k.strip() for k in kode.split(";")])]
        return s.drop_duplicates(kunci) if kunci else s

    hit = [pakai(k) for k in instrumen["kode"]]
    out = instrumen[["instrumen", "nomor", "pertanyaan_id", "kode"]].copy()
    out["jumlah_fgd"] = [int((s["jenis"] == "FGD").sum()) for s in hit]
    out["jumlah_kii"] = [int((s["jenis"] == "KII").sum()) for s in hit]
    out["jumlah_segmen"] = [len(s) for s in hit]
    out["status"] = np.select([out["kode"] == "", out["jumlah_segmen"] > 0], ["tanpa kode", "tergali"], "belum tergali")
    return out
