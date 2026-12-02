"""Analisis kualitatif gaya NVivo (matriks pengodean, ko-okurensi, frekuensi kata) dan kode otomatis teks terbuka survei."""
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .config import KATA_KUNCI, LOKASI_SESI, PII, QUAL_DIRS, STOPWORDS
from .form import TEKS, label_tanya
from .gaya import LATAR, SEKUENSIAL, TINTA, TINTA2, plt, simpan

KOLOM = ["sesi", "chunk", "waktu", "kutipan", "makna", "kode", "keyakinan", "jenis", "kabupaten", "tema"]
# isian lokasi ikut bertipe text tetapi bukan jawaban terbuka
LOKASI = {"a_desa", "a_kecamatan", "a_kabupaten"}
# shortcut: cocok awal kata tanpa stemming ("digilir" lolos "gilir" hanya bila berawalan sama); pengodean awal, wajib dicek manusia
_POLA = {k: re.compile(r"\b(?:" + "|".join(map(re.escape, v)) + ")", re.I) for k, v in KATA_KUNCI.items()}

# teks antarmuka khusus modul ini (TEKS bersama tidak memuatnya)
TXT = {
    "id": {"sheet_sesi": "Kode x sesi", "sheet_kab": "Kode x kabupaten", "sheet_koo": "Ko-okurensi", "sheet_kata": "Frekuensi kata",
           "sheet_teks": "Kode otomatis survei", "sheet_auto": "Kode otomatis x kab", "sheet_contoh": "Contoh kutipan",
           "judul_sesi": "Matriks pengodean: kode x sesi (jumlah segmen)",
           "judul_kab": "Matriks pengodean: kode x kabupaten/kota (jumlah segmen)",
           "judul_koo": "Ko-okurensi kode (jumlah segmen yang memuat kedua kode)",
           "judul_auto": "Kode otomatis jawaban terbuka survei x kabupaten/kota (jumlah jawaban)",
           "otomatis": "Kode otomatis (cek manual)", "makna": "Makna", "keyakinan": "Keyakinan",
           "ket_top": "{n} kode terbanyak dari {total}"},
    "en": {"sheet_sesi": "Code x session", "sheet_kab": "Code x regency", "sheet_koo": "Co-occurrence", "sheet_kata": "Word frequency",
           "sheet_teks": "Survey auto codes", "sheet_auto": "Auto codes x regency", "sheet_contoh": "Example quotes",
           "judul_sesi": "Coding matrix: code x session (coded segments)",
           "judul_kab": "Coding matrix: code x regency/city (coded segments)",
           "judul_koo": "Code co-occurrence (segments carrying both codes)",
           "judul_auto": "Survey open-text auto codes x regency/city (answers)",
           "otomatis": "Auto code (check manually)", "makna": "Meaning", "keyakinan": "Confidence",
           "ket_top": "top {n} of {total} codes"},
}
SUMBU_MATRIKS = {"sesi": "sesi", "kab": "kabupaten", "koo": "kode", "auto": "kabupaten"}  # nama kolom matriks -> kunci TEKS


def baca_segmen(dirs=QUAL_DIRS):
    """Sheet "Segmen berkode" semua Kodifikasi*.xlsx, satu baris per (segmen, kode); kosong bila tidak ada file."""
    berkas = sorted(f for d in dirs for f in Path(d).glob("Kodifikasi*.xlsx"))
    if not berkas:
        return pd.DataFrame(columns=KOLOM)
    sheet = [pd.read_excel(f, ["Segmen berkode", "Codebook"]) for f in berkas]
    cb = pd.concat([s["Codebook"] for s in sheet]).drop_duplicates("kode").set_index("kode")["topik_analisis"]
    seg = pd.concat([s["Segmen berkode"] for s in sheet], ignore_index=True)
    seg["kode"] = seg["kode"].str.split(",")
    seg = seg.explode("kode", ignore_index=True)
    seg["kode"] = seg["kode"].str.strip()
    seg = seg[seg["kode"].notna() & seg["kode"].ne("")]
    # duplikat dibuang setelah baris berkeyakinan "tinggi" didahulukan, supaya yang tinggi yang bertahan
    seg = seg.sort_values("keyakinan", key=lambda s: s.ne("tinggi"), kind="stable").drop_duplicates(["sesi", "kutipan", "kode"]).sort_index()
    seg["jenis"] = seg["sesi"].str.split("-").str[0]
    seg["kabupaten"] = seg["sesi"].map(LOKASI_SESI)
    seg["tema"] = seg["kode"].map(cb).mask(seg["kode"].str.startswith("BARU-"), "Kode baru")
    return seg[KOLOM].reset_index(drop=True)


def _silang(segmen, kolom):
    m = pd.crosstab(segmen["kode"], segmen[kolom])
    return m.loc[m.sum(axis=1).sort_values(ascending=False, kind="stable").index]


def matriks_kode_sesi(segmen):
    """Kode (baris, terbanyak di atas) x sesi: jumlah segmen."""
    return _silang(segmen, "sesi")


def matriks_kode_kabupaten(segmen):
    return _silang(segmen, "kabupaten")


def kookurensi_kode(segmen, satuan="segmen"):
    """Matriks simetris kode x kode; sel = jumlah satuan ("segmen" atau "sesi") yang memuat kedua kode, diagonal = frekuensi kode."""
    if satuan not in ("segmen", "sesi"):
        raise ValueError(f"satuan harus 'segmen' atau 'sesi', bukan {satuan!r}")
    unit = segmen["sesi"] if satuan == "sesi" else segmen.groupby(["sesi", "kutipan"]).ngroup()
    ada = pd.crosstab(unit, segmen["kode"]).clip(upper=1)
    m = ada.T @ ada
    urut = m.index[np.argsort(-np.diag(m), kind="stable")]
    return m.loc[urut, urut]


def kata(teks, minimal=3):
    """Kata huruf kecil tanpa STOPWORDS; enklitik -nya dilepas (airnya -> air) setelah kata fungsi (biasanya) dibuang."""
    hasil = []
    for w in re.findall(rf"[^\W\d_]{{{minimal},}}", str(teks).lower()):
        w = w[:-3] if len(w) > 5 and w.endswith("nya") and w not in STOPWORDS else w
        if w not in STOPWORDS:
            hasil.append(w)
    return hasil


def frekuensi_kata(series, top=50):
    """Kata (huruf, minimal 3) terbanyak tanpa STOPWORDS: kolom kata, frekuensi."""
    hitung = Counter(w for t in series.dropna().astype(str) for w in kata(t))
    return pd.DataFrame(hitung.most_common(top), columns=["kata", "frekuensi"])


def contoh_kutipan(segmen, kode, k=2):
    """k segmen contoh untuk satu kode: keyakinan tinggi dulu, lalu yang lebih panjang (sampai 300 huruf). Kolom sesi, kutipan, makna, keyakinan."""
    s = segmen[segmen["kode"] == kode]
    urut = np.lexsort((-s["kutipan"].str.len().clip(upper=300).to_numpy(), s["keyakinan"].ne("tinggi").to_numpy()))[:k]
    return s.iloc[urut][["sesi", "kutipan", "makna", "keyakinan"]].reset_index(drop=True)


def teks_terbuka(rt, form):
    """Jawaban teks terbuka (long): _id, kabupaten, track, pertanyaan, jawaban, kode_otomatis (kode KATA_KUNCI, dipisah ', ')."""
    q = [c for c, i in form["tanya"].items() if i["tipe"] == "text" and c not in PII and c not in LOKASI and c in rt]
    id_vars = ["_id", "kabupaten", "track"]
    t = rt[id_vars + q].melt(id_vars=id_vars, var_name="pertanyaan", value_name="jawaban")
    t["jawaban"] = t["jawaban"].astype("string").str.strip()
    t = t[t["jawaban"].notna() & t["jawaban"].ne("")].reset_index(drop=True)
    t["kode_otomatis"] = [", ".join(k for k, p in _POLA.items() if p.search(j)) for j in t["jawaban"]]
    return t


def heatmap(matriks, judul, path, catatan=None, maks_baris=25, ket_baris=TXT["id"]["ket_top"], rotasi=45):
    """Heatmap beranotasi dari DataFrame angka; nama index/kolom dipakai sebagai judul sumbu.
    Baris diurut menurut total (terbesar di atas); bila lebih dari maks_baris, hanya maks_baris terbesar digambar dan judul menyebutnya (ket_baris memakai {n} dan {total}).
    Matriks simetris (index sama dengan kolom) dipangkas dan diurut di kedua sumbu."""
    asal = len(matriks)
    urut = np.argsort(-matriks.sum(axis=1).to_numpy(), kind="stable")[:maks_baris]
    matriks = matriks.iloc[urut, urut] if matriks.index.equals(matriks.columns) else matriks.iloc[urut]
    if asal > maks_baris:
        judul += "\n" + ket_baris.format(n=maks_baris, total=asal)
    n_baris, n_kolom = matriks.shape
    nilai = matriks.to_numpy()
    maks = nilai.max()
    fig, ax = plt.subplots(figsize=(max(4.5, 0.5 * n_kolom + 3), max(3.5, 0.3 * n_baris + 1.8)))
    ax.imshow(nilai, cmap=SEKUENSIAL, vmin=0, vmax=maks, aspect="auto")
    huruf = 8 if n_kolom <= 12 else 7
    for (i, j), v in np.ndenumerate(nilai):
        if v or n_kolom <= 12:
            ax.text(j, i, f"{v:g}", ha="center", va="center", fontsize=huruf, color="white" if v > 0.6 * maks else TINTA)
    ax.set_xticks(range(n_kolom), matriks.columns.astype(str), rotation=rotasi, ha="right" if rotasi else "center",
                  rotation_mode="anchor", fontsize=9)
    ax.set_yticks(range(n_baris), matriks.index.astype(str), fontsize=9)
    ax.tick_params(colors=TINTA2, length=0)
    ax.set_xlabel(matriks.columns.name or "")
    ax.set_ylabel(matriks.index.name or "")
    ax.grid(False)
    # celah warna latar antar sel lewat grid minor
    ax.set_xticks(np.arange(-0.5, n_kolom), minor=True)
    ax.set_yticks(np.arange(-0.5, n_baris), minor=True)
    ax.grid(which="minor", color=LATAR, linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    for sisi in ax.spines.values():
        sisi.set_visible(False)
    ax.set_title(judul, loc="left")
    return simpan(fig, Path(path), catatan)


def ringkasan_tematik(segmen, rt, form, bahasa, folder, contoh=False):
    """Tulis tematik.xlsx dan heatmap_*.png ke folder; kembalikan daftar path. contoh=True menandai bagian dari data survei contoh."""
    t, x = TEKS[bahasa], TXT[bahasa]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    catatan = t["contoh"] if contoh else None
    mat = {}
    if not segmen.empty:
        mat = {"sesi": matriks_kode_sesi(segmen), "kab": matriks_kode_kabupaten(segmen), "koo": kookurensi_kode(segmen)}
    ot = teks_terbuka(rt, form)
    auto = ot.assign(kode=ot["kode_otomatis"].str.split(", ")).explode("kode", ignore_index=True)
    mat["auto"] = pd.crosstab(auto["kode"][auto["kode"].ne("")], auto["kabupaten"])
    mat = {k: m.rename_axis(index=t["kode"], columns=t[SUMBU_MATRIKS[k]]) for k, m in mat.items()}

    teks = ot.assign(pertanyaan=[label_tanya(form, q, bahasa) for q in ot["pertanyaan"]]).rename(columns={
        "kabupaten": t["kabupaten"], "track": t["track"], "pertanyaan": t["pertanyaan"], "jawaban": t["jawaban"], "kode_otomatis": x["otomatis"]})
    kata = frekuensi_kata(segmen.drop_duplicates(["sesi", "kutipan"])["kutipan"]).rename(columns={"kata": t["kata"], "frekuensi": t["frekuensi"]})
    kode = mat["sesi"].index if "sesi" in mat else []
    tema = segmen.drop_duplicates("kode").set_index("kode")["tema"] if not segmen.empty else {}
    contoh_df = pd.concat([contoh_kutipan(segmen, k).assign(kode=k, tema=tema[k]) for k in kode], ignore_index=True) if len(kode) else pd.DataFrame()
    if not contoh_df.empty:
        contoh_df = contoh_df[["kode", "tema", "sesi", "kutipan", "makna", "keyakinan"]].rename(columns={
            "kode": t["kode"], "tema": t["tema"], "sesi": t["sesi"], "kutipan": t["kutipan"], "makna": x["makna"], "keyakinan": x["keyakinan"]})

    xlsx = folder / "tematik.xlsx"
    with pd.ExcelWriter(xlsx) as w:
        for k in ("sesi", "kab", "koo"):
            if k in mat:
                mat[k].to_excel(w, sheet_name=x[f"sheet_{k}"], index_label=t["kode"])
        kata.to_excel(w, sheet_name=x["sheet_kata"], index=False)
        teks.to_excel(w, sheet_name=x["sheet_teks"], index=False, startrow=int(contoh))
        if contoh:
            w.sheets[x["sheet_teks"]]["A1"] = t["contoh"]
        mat["auto"].to_excel(w, sheet_name=x["sheet_auto"], index_label=t["kode"], startrow=int(contoh))
        if contoh:
            w.sheets[x["sheet_auto"]]["A1"] = t["contoh"]
        contoh_df.to_excel(w, sheet_name=x["sheet_contoh"], index=False)
    return [xlsx] + [heatmap(m, x[f"judul_{k}"], folder / f"heatmap_{k}.png", catatan if k == "auto" else None, ket_baris=x["ket_top"])
                     for k, m in mat.items() if not m.empty]
