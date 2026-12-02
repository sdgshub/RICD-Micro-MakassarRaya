"""Triangulasi survei rumah tangga dengan temuan KII/FGD per kode codebook dan kabupaten/kota."""
from pathlib import Path

import numpy as np
import pandas as pd

from .config import POSITIF, TRIANGULASI
from .form import TEKS, label_tanya
from .gaya import KATEGORI, LATAR, TINTA, plt, simpan
from .qualitative import contoh_kutipan

KOLOM = ["kabupaten", "kode", "tema", "indikator", "persen_positif", "n", "segmen", "sesi", "kutipan"]
SEMUA = {"id": "Semua", "en": "All"}
TXT = {"id": {"persen_positif": "Persen positif indikator (%)", "n": "n survei (terkecil)", "rata": "Rata-rata persen positif indikator (%)"},
       "en": {"persen_positif": "Indicator positive (%)", "n": "Survey n (smallest)", "rata": "Mean indicator positive (%)"}}


def _header(bahasa):
    """Nama kolom tabel triangulasi dalam bahasa terpilih; dipakai bersama oleh triangulasi dan diagram."""
    t = TEKS[bahasa]
    return {**{k: t[k] for k in ("kabupaten", "kode", "tema", "indikator", "segmen", "sesi", "kutipan")},
            "persen_positif": TXT[bahasa]["persen_positif"], "n": TXT[bahasa]["n"]}


def _positif(rt, q):
    """(persen positif, n jawaban) untuk satu indikator; positif = POSITIF[q] atau 'ya'."""
    s = rt[q].dropna() if q in rt else pd.Series(dtype=object)
    return 100 * s.isin(POSITIF.get(q, {"ya"})).mean(), len(s)


def triangulasi(rt, segmen, form, bahasa):
    """Satu baris per (kabupaten + "Semua"/"All") x kode di TRIANGULASI.

    persen_positif = rata-rata persen positif indikator kode itu; n = jawaban terkecil di antara indikatornya.
    """
    kab = sorted(set(rt["kabupaten"].dropna()) | set(segmen["kabupaten"].dropna()))
    tema = segmen.drop_duplicates("kode").set_index("kode")["tema"]
    baris = []
    for nama in [*kab, None]:
        r = rt if nama is None else rt[rt["kabupaten"] == nama]
        s = segmen if nama is None else segmen[segmen["kabupaten"] == nama]
        for kode, qs in TRIANGULASI.items():
            hit = [(q, *_positif(r, q)) for q in qs]
            k = s[s["kode"] == kode]
            baris.append({
                "kabupaten": SEMUA[bahasa] if nama is None else nama, "kode": kode, "tema": tema.get(kode, ""),
                "indikator": "; ".join(f"{label_tanya(form, q, bahasa)}: {'n/a' if pd.isna(p) else f'{p:.0f}%'} (n={n})" for q, p, n in hit),
                "persen_positif": pd.Series([p for _, p, _ in hit]).mean(), "n": min(n for _, _, n in hit),
                "segmen": len(k), "sesi": ", ".join(sorted(k["sesi"].unique())),
                "kutipan": " | ".join(contoh_kutipan(k, kode)["kutipan"])})
    return pd.DataFrame(baris, columns=KOLOM).rename(columns=_header(bahasa))


def diagram_triangulasi(tabel, bahasa, path, catatan=None):
    """Dua panel berbagi sumbu y (kode): kiri persen positif survei, kanan jumlah segmen kualitatif; baris "Semua"/"All"."""
    h, t = _header(bahasa), TEKS[bahasa]
    d = tabel[tabel[h["kabupaten"]] == SEMUA[bahasa]].sort_values(h["segmen"], kind="stable")  # barh menggambar dari bawah
    y = np.arange(len(d))
    fig, (kiri, kanan) = plt.subplots(1, 2, sharey=True, figsize=(10, 0.55 * len(d) + 2.2))
    panel = ((kiri, h["persen_positif"], KATEGORI[0], t["survei"], TXT[bahasa]["rata"], 100, "{:.0f}%"),
             (kanan, h["segmen"], KATEGORI[1], t["kualitatif"], t["segmen"], d[h["segmen"]].max(), "{:.0f}"))
    for ax, kolom, warna, judul, sumbu_x, maks, fmt in panel:
        nilai = d[kolom].astype(float)
        ax.barh(y, nilai.fillna(0), height=0.55, color=warna, edgecolor=LATAR, linewidth=1.5)
        for yi, v in zip(y, nilai):
            ax.annotate("n/a" if pd.isna(v) else fmt.format(v), (0 if pd.isna(v) else v, yi), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=9, color=TINTA)
        ax.set_xlim(0, (maks or 1) * 1.18)
        ax.set_title(judul, loc="left")
        ax.set_xlabel(sumbu_x)
        ax.grid(axis="y", visible=False)
        ax.set_axisbelow(True)  # grid di bawah batang
        ax.tick_params(axis="y", length=0)
    kiri.set_xticks(range(0, 101, 25))
    kiri.set_yticks(y, d[h["kode"]])
    fig.tight_layout()
    return simpan(fig, Path(path), catatan)
