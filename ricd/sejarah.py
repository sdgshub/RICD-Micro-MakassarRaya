"""Sejarah kekeringan: empat pertanyaan isian bebas (tahun terparah, lama, jumlah musim bermasalah, dibanding 10 tahun lalu)
dibakukan ke kategori tetap lewat kamus data/sejarah/kategori.json, lalu dibuat tabel dan grafik di 01_deskriptif/sejarah/.

Kamus diisi agent pengelompok-jawaban (satu per pertanyaan) dari daftar jawaban unik; jawaban baru yang belum ada di kamus
masuk kategori "Belum dikategorikan" sampai kamus diperbarui:

    python -m ricd.sejarah potong   jawaban unik per pertanyaan -> logs/sejarah/<kode>.json
    python -m ricd.sejarah gabung   logs/sejarah/<kode>.out.json -> data/sejarah/kategori.json
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

from .analysis import bobot, tulis_excel
from .charts import batang_frekuensi, batang_silang
from .config import PROC, ROOT

KAMUS = ROOT / "data" / "sejarah" / "kategori.json"
KERJA = ROOT / "logs" / "sejarah"
BELUM = "Belum dikategorikan"
TANYA = ["a_tahun_terparah", "a_lama_kekeringan", "a_jumlah_musim_masalah", "a_bandingkan_10_tahun"]
# kategori urut seperti di grafik: id -> en
KAT = {
    "tahun": {"2026": "2026", "2025": "2025", "2024": "2024", "2023": "2023", "2020 sampai 2022": "2020 to 2022",
              "2019 atau sebelumnya": "2019 or earlier", "Sama setiap tahun": "Same every year",
              "Bukan kekeringan": "Not drought", "Tidak jelas": "Unclear"},
    "lama": {"Kurang dari 1 bulan": "Less than 1 month", "1 sampai 2 bulan": "1 to 2 months", "3 sampai 5 bulan": "3 to 5 months",
             "6 sampai 11 bulan": "6 to 11 months", "12 bulan atau lebih": "12 months or more",
             "Sepanjang kemarau, tanpa angka": "Whole dry season, no figure",
             "Bukan kekeringan atau saat musim hujan": "Not drought or in the rainy season", "Tidak jelas": "Unclear"},
    "jumlah": {"Tidak pernah": "Never", "1 kali": "Once", "2 sampai 3 kali": "2 to 3 times", "4 sampai 9 kali": "4 to 9 times",
               "Setiap tahun": "Every year", "Menjawab dampak, bukan jumlah": "Described impact, not a count",
               "Tidak jelas": "Unclear"},
    "frekuensi": {"Lebih sering": "More often", "Sama": "Same", "Lebih jarang": "Less often", "Tidak disebut": "Not stated"},
    "dampak": {"Lebih parah": "More severe", "Sama": "Same", "Lebih ringan": "Milder", "Tidak disebut": "Not stated"},
}
SUMBER = {"tahun": "a_tahun_terparah", "lama": "a_lama_kekeringan", "jumlah": "a_jumlah_musim_masalah",
          "frekuensi": "a_bandingkan_10_tahun", "dampak": "a_bandingkan_10_tahun"}
JUDUL = {"tahun": ("Tahun kekeringan paling parah dalam 10 tahun terakhir", "Worst drought year in the last 10 years"),
         "lama": ("Lama kekeringan terparah berlangsung", "How long the worst drought lasted"),
         "jumlah": ("Berapa kali musim kemarau menimbulkan masalah serius dalam 10 tahun terakhir",
                    "How many dry seasons caused serious problems in the last 10 years"),
         "frekuensi": ("Frekuensi kekeringan dibanding 10 tahun lalu", "Drought frequency compared with 10 years ago"),
         "dampak": ("Dampak kekeringan dibanding 10 tahun lalu", "Drought impact compared with 10 years ago")}
CATATAN = ("Isian bebas, dikelompokkan ke kategori tetap; hanya rumah tangga yang pernah terdampak.",
           "Free-text answers grouped into fixed categories; only households ever affected.")


def baku(x):
    return re.sub(r"\s+", " ", str(x).strip().lower())


def kamus():
    return json.loads(KAMUS.read_text()) if KAMUS.exists() else {}


def baca(rt):
    """Satu baris per responden yang menjawab: _id, kabupaten, kategori (label id) dan nilai tiap variabel."""
    k = kamus()
    d = rt[["_id", "kabupaten"]].copy()
    for v, q in SUMBER.items():
        jawab = rt[q].map(lambda x: baku(x) if pd.notna(x) and baku(x) else None)
        isi = jawab.map(lambda j: None if j is None else k.get(q, {}).get(j, {}))
        kunci = v if q == "a_bandingkan_10_tahun" else "kategori"
        d[v] = isi.map(lambda e: None if e is None else e.get(kunci, BELUM))
        if q != "a_bandingkan_10_tahun":
            d[v + "_nilai"] = isi.map(lambda e: None if e is None else e.get("nilai"))
    return d[rt["a_bandingkan_10_tahun"].notna() | rt["a_tahun_terparah"].notna()]


def frekuensi(s, v, bahasa, w=None):
    """n mentah; persen berbobot w (sejajar index s, default 1)."""
    kat = list(KAT[v]) + ([BELUM] if (s == BELUM).any() else [])
    f = s.value_counts().reindex(kat).dropna()
    f = f[f > 0]
    fw = (pd.Series(1.0, index=s.index) if w is None else w[s.index]).groupby(s).sum().reindex(f.index)
    t = pd.DataFrame({"n": f.astype(int), "persen": fw / fw.sum() * 100})
    if bahasa == "en":
        t.index = [KAT[v].get(i, "Not yet categorised") for i in t.index]
    return t


def semua(rt, bahasa, folder, catatan=None):
    """Tabel sejarah.xlsx dan grafik/ di folder. Daftar path PNG."""
    folder, i = Path(folder), 0 if bahasa == "id" else 1
    d, w = baca(rt), bobot(rt)
    if d.empty or not kamus():
        return []
    cat = CATATAN[i] + (f" {catatan}" if catatan else "")
    tabel, paths = {}, []
    for v in KAT:
        t = frekuensi(d[v].dropna(), v, bahasa, w)
        tabel[v] = t.round(1)
        paths.append(batang_frekuensi(t, f"{JUDUL[v][i]} (n = {int(t['n'].sum())})", folder / "grafik" / f"sejarah_{v}.png",
                                      cat, bahasa=bahasa))
    x = d.dropna(subset=["dampak"])
    pr = pd.crosstab(x["kabupaten"], x["dampak"], values=w[x.index], aggfunc="sum").fillna(0)
    pr = pr.div(pr.sum(axis=1), axis=0) * 100
    pr = pr.reindex(columns=[c for c in KAT["dampak"] if c in pr.columns])
    n = x["kabupaten"].value_counts()
    pr.index = [f"{k} (n={n[k]})" for k in pr.index]
    if bahasa == "en":
        pr.columns = [KAT["dampak"][c] for c in pr.columns]
    judul = (f"{JUDUL['dampak'][0]} menurut kabupaten/kota (n = {len(x)})" if bahasa == "id"
             else f"{JUDUL['dampak'][1]} by regency/city (n = {len(x)})")
    paths.append(batang_silang(pr, judul, folder / "grafik" / "sejarah_dampak_kabupaten.png",
                               "Dampak" if bahasa == "id" else "Impact", cat, bahasa=bahasa, nominal=True))
    per = d.drop(columns=["kabupaten"])  # tanpa nama; _id untuk pencocokan oleh tim
    if bahasa == "en":
        for v in KAT:
            per[v] = per[v].map(lambda x, v=v: KAT[v].get(x, "Not yet categorised") if isinstance(x, str) else x)
    tabel["per responden" if bahasa == "id" else "per respondent"] = per
    tulis_excel(tabel, folder / "sejarah.xlsx")
    return paths


def potong():
    rt = pd.read_csv(PROC / "rumah_tangga_final.csv", low_memory=False)
    KERJA.mkdir(parents=True, exist_ok=True)
    k = kamus()
    for q in TANYA:
        baru = sorted({baku(x) for x in rt[q].dropna() if baku(x)} - set(k.get(q, {})))
        (KERJA / f"{q}.json").write_text(json.dumps(baru, ensure_ascii=False, indent=0))
    return f"jawaban baru -> {KERJA}"


def gabung():
    k, tolak = kamus(), []
    for q in TANYA:
        p = KERJA / f"{q}.out.json"
        if not p.exists():
            continue
        for j, e in json.loads(p.read_text()).items():
            sah = all(e.get(v) in KAT[v] for v in ("frekuensi", "dampak")) if q == "a_bandingkan_10_tahun" else \
                e.get("kategori") in KAT[next(v for v, s in SUMBER.items() if s == q)]
            if sah:
                k.setdefault(q, {})[j] = e
            else:
                tolak.append(f"{q}: {j!r} -> {e}")
    KAMUS.parent.mkdir(parents=True, exist_ok=True)
    KAMUS.write_text(json.dumps(k, ensure_ascii=False, indent=1))
    return "\n".join(tolak + [f"{len(tolak)} ditolak; " + ", ".join(f"{q} {len(k.get(q, {}))}" for q in TANYA)])


if __name__ == "__main__":
    perintah = {"potong": potong, "gabung": gabung}.get("".join(sys.argv[1:2]))
    print(perintah() if perintah else __doc__)
