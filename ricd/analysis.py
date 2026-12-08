"""Tabel deskriptif, tabulasi silang, dan ekspor Excel untuk survei rumah tangga."""
import re
from pathlib import Path

import pandas as pd
from openpyxl.styles import Alignment, Font
from scipy.stats import chi2_contingency

from .config import KUOTA, POPULASI, POSITIF, POTONG
from .form import TEKS, label_pilihan, label_tanya, urutan

DESA = pd.read_csv(KUOTA)["desa"].tolist()  # urutan baris grafik per desa: kabupaten, kecamatan, desa
# kata antarmuka yang belum ada di form.TEKS (form.py tidak boleh diubah)
TEKS2 = {
    "id": {"p": "p (chi-kuadrat)", "rata": "Rata-rata", "sd": "SD", "min": "Min", "q1": "Q1", "median": "Median",
           "q3": "Q3", "max": "Maks", "strategi": "Strategi adaptasi", "n_ya": "Jumlah ya", "n_jawab": "Jumlah menjawab",
           "menurut": "menurut", "desa": "Desa/kelurahan", "judul_adaptasi": "Strategi adaptasi rumah tangga selama kekeringan (% menjawab ya)"},
    "en": {"p": "p (chi-square)", "rata": "Mean", "sd": "SD", "min": "Min", "q1": "Q1", "median": "Median",
           "q3": "Q3", "max": "Max", "strategi": "Adaptation strategy", "n_ya": "Yes count", "n_jawab": "Answered",
           "menurut": "by", "desa": "Village/ward",
           "judul_adaptasi": "Household adaptation strategies during the drought (% answering yes)"},
}


def pasang_bobot(rt, cek):
    """Tambah kolom lokasi (kecamatan baku dari cek) dan bobot populasi (N lokasi / N semua lokasi) / (n lokasi / n), rata-rata 1.

    Bobot tetap di dalam satu lokasi, jadi angka per lokasi dan per desa sama dengan tanpa bobot; yang berubah hanya angka
    gabungan dan kelompok lintas lokasi (track, jenis kelamin, Kota Makassar). Lokasi tak dikenal mendapat bobot 1.
    """
    lok = rt["_id"].map(cek.set_index("_id")["kecamatan"])
    n = lok.map(lok.value_counts())
    N = lok.map(POPULASI)
    total = sum(POPULASI[k] for k in lok.dropna().unique() if k in POPULASI)
    return rt.assign(lokasi=lok, bobot=((N / total) / (n / len(rt))).fillna(1.0))


def bobot(rt):
    """Bobot per baris rt (kolom bobot), 1 bila belum dipasang."""
    return rt["bobot"].astype(float) if "bobot" in rt else pd.Series(1.0, index=rt.index)


def n_efektif(w):
    """n efektif Kish (jumlah w)^2 / jumlah w^2; sama dengan n bila semua bobot sama."""
    w = pd.Series(w, dtype=float)
    return float(w.sum() ** 2 / (w ** 2).sum()) if len(w) else 0.0


def persen_berbobot(positif, w=None, z=1.96):
    """(persen, CI bawah, CI atas) proporsi positif berbobot; CI Wilson 95% pada n efektif Kish. NaN bila kosong.

    positif: Series bool (hanya baris yang menjawab); w: bobot sejajar (default 1, hasil sama dengan Wilson biasa).
    """
    positif = pd.Series(positif, dtype=bool)
    w = pd.Series(1.0, index=positif.index) if w is None else pd.Series(w, index=positif.index, dtype=float)
    if not len(positif) or not w.sum():
        return float("nan"), float("nan"), float("nan")
    p, n = float((w * positif).sum() / w.sum()), n_efektif(w)
    tengah, lebar = p + z * z / (2 * n), z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5
    return p * 100, (tengah - lebar) / (1 + z * z / n) * 100, (tengah + lebar) / (1 + z * z / n) * 100


def _kode(s):
    """Kode jawaban sebagai string tanpa NaN; angka bulat dari Excel (1.0) dijadikan "1"."""
    return s.dropna().map(lambda v: str(int(v)) if isinstance(v, float) and v.is_integer() else str(v))


def _kolom(rt, q):
    return _kode(rt[q]) if q in rt.columns else pd.Series(dtype=str)


def _pilih(rt, form, tipe):
    return [q for q, i in form["tanya"].items() if i["tipe"] == tipe and not i["repeat"] and q in rt.columns]


def pilih_satu(rt, form):
    """Pertanyaan select_one di luar repeat yang kolomnya ada di rt, urutan form."""
    return _pilih(rt, form, "select_one")


def frekuensi(rt, form, q, bahasa):
    """Index = label pilihan (urutan form, termasuk yang n=0), kolom n (mentah) dan persen berbobot dari yang menjawab."""
    s = _kode(rt[q])
    k = s.value_counts()
    form_kode = urutan(form, q)
    kode = form_kode + sorted(set(k.index) - set(form_kode))
    n = k.reindex(kode, fill_value=0)
    nw = bobot(rt)[s.index].groupby(s).sum().reindex(kode, fill_value=0)
    return pd.DataFrame({"n": n.to_numpy(), "persen": (nw / nw.sum() * 100).to_numpy()},
                        index=[label_pilihan(form, q, c, bahasa) for c in kode])


def _ganda(rt, form, q, bahasa):
    """Seperti frekuensi, untuk select_multiple: persen terhadap responden yang menjawab, bukan terhadap pilihan."""
    pilih = rt[q].dropna().astype(str).str.split()
    kode = urutan(form, q)
    w = bobot(rt)[pilih.index]
    ada = [pilih.map(lambda p, c=c: c in p) for c in kode]
    n = pd.Series([a.sum() for a in ada], dtype=int)
    pw = pd.Series([w[a].sum() for a in ada], dtype=float)
    return pd.DataFrame({"n": n.to_numpy(), "persen": (pw / w.sum() * 100).to_numpy()},
                        index=[label_pilihan(form, q, c, bahasa) for c in kode])


def _positif(rt, q):
    k = _kolom(rt, q)
    return int(k.isin(POSITIF.get(q, {"ya"})).sum()), len(k)


def persen_positif(rt, q):
    """Persen berbobot jawaban positif (POSITIF, default "ya") dari yang menjawab; NaN bila kolom tidak ada atau kosong."""
    k = _kolom(rt, q)
    return persen_berbobot(k.isin(POSITIF.get(q, {"ya"})), bobot(rt)[k.index])[0]


def adaptasi(rt, form, bahasa):
    """Index = label strategi b_adapt_*, kolom n (ya), n_jawab, persen (urutan form)."""
    qs = [q for q in _pilih(rt, form, "select_one") if q.startswith("b_adapt_")]
    hasil = [_positif(rt, q) for q in qs]
    return pd.DataFrame({"n": [a for a, _ in hasil], "n_jawab": [n for _, n in hasil],
                         "persen": [persen_positif(rt, q) for q in qs]},
                        index=[label_tanya(form, q, bahasa).rstrip(".") for q in qs])


def _panjang(frames, form, bahasa):
    t = TEKS[bahasa]
    kolom = [t["pertanyaan"], t["pilihan"], t["n"], t["persen"]]
    if not frames:
        return pd.DataFrame(columns=kolom)
    d = pd.concat({q: f for q, f in frames.items()}, names=["q", t["pilihan"]]).reset_index()
    d["q"] = d["q"].map(lambda q: label_tanya(form, q, bahasa))
    return d.rename(columns={"q": t["pertanyaan"], "n": t["n"], "persen": t["persen"]})[kolom]


def deskriptif(rt, form, bahasa):
    """Sheet: frekuensi, pilihan_ganda, numerik, adaptasi (kolom berlabel sesuai bahasa)."""
    t, h = TEKS[bahasa], TEKS2[bahasa]
    satu = {q: frekuensi(rt, form, q, bahasa) for q in _pilih(rt, form, "select_one")}
    ganda = {q: _ganda(rt, form, q, bahasa) for q in _pilih(rt, form, "select_multiple")}
    num = _pilih(rt, form, "integer")
    stat = ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]
    d = pd.DataFrame({label_tanya(form, q, bahasa): pd.to_numeric(rt[q], errors="coerce").describe() for q in num},
                     index=stat).T
    d["count"] = d["count"].astype(int)
    d.columns = [t["n"], h["rata"], h["sd"], h["min"], h["q1"], h["median"], h["q3"], h["max"]]
    numerik = d.rename_axis(t["pertanyaan"]).reset_index()
    a = adaptasi(rt, form, bahasa).sort_values("persen", ascending=False, kind="stable")
    a.columns = [h["n_ya"], h["n_jawab"], t["persen"]]
    return {"frekuensi": _panjang(satu, form, bahasa), "pilihan_ganda": _panjang(ganda, form, bahasa),
            "numerik": numerik, "adaptasi": a.rename_axis(h["strategi"]).reset_index()}


def _label_potong(form, potong, bahasa):
    return label_tanya(form, potong, bahasa) if potong in form["tanya"] else TEKS[bahasa].get(potong, TEKS2[bahasa].get(potong, potong))


def silang(rt, form, q, potong, bahasa):
    """(jumlah mentah, persen berbobot per baris kelompok, p chi-kuadrat tanpa bobot atau None).

    Baris/kolom tanpa responden dibuang (urutan form), jadi tidak pernah nol; p None bila tabel < 2x2.
    Tanpa data: dua DataFrame kosong dan p None.
    """
    d = pd.DataFrame({"q": _kolom(rt, q), "g": _kolom(rt, potong), "w": bobot(rt)}).dropna()
    if d.empty:
        return pd.DataFrame(), pd.DataFrame(), None
    j = pd.crosstab(d["g"], d["q"])
    kolom, baris = (urutan(form, x) if x in form["tanya"] else DESA if x == "desa" else [] for x in (q, potong))
    j = j.reindex(index=[c for c in baris if c in j.index] + sorted(set(j.index) - set(baris)),
                  columns=[c for c in kolom if c in j.columns] + sorted(set(j.columns) - set(kolom)))
    jw = pd.crosstab(d["g"], d["q"], values=d["w"], aggfunc="sum").reindex_like(j).fillna(0)
    p = float(chi2_contingency(j.to_numpy())[1]) if min(j.shape) >= 2 else None
    j.index = pd.Index([label_pilihan(form, potong, c, bahasa) for c in j.index], name=_label_potong(form, potong, bahasa))
    j.columns = [label_pilihan(form, q, c, bahasa) for c in j.columns]
    jw.index, jw.columns = j.index, j.columns
    return j, jw.div(jw.sum(axis=1), axis=0) * 100, p


def tabel_desa(rt, form, bahasa):
    """Satu tabel per select_one x desa: jumlah, n, persen baris (urut desa menurut berkas kuota)."""
    hasil = {}
    for q in pilih_satu(rt, form):
        j, pr, _ = silang(rt, form, q, "desa", bahasa)
        if not j.empty:
            hasil[q] = pd.concat([j, j.sum(axis=1).rename(TEKS[bahasa]["n"]), pr.add_suffix(" (%)").round(1)], axis=1)
    return hasil


def tabel_silang(rt, form, bahasa):
    """Satu tabel per select_one x POTONG ("q x potong"): jumlah, total, persen baris, dan p di baris pertama."""
    t, h = TEKS[bahasa], TEKS2[bahasa]
    hasil = {}
    for q in pilih_satu(rt, form):
        for g in POTONG:
            if g == q:
                continue
            j, pr, p = silang(rt, form, q, g, bahasa)
            if j.empty:
                continue
            tab = pd.concat([j, j.sum(axis=1).rename(t["n"]), pr.add_suffix(" (%)")], axis=1)
            tab[h["p"]] = [float("nan") if p is None else p] + [float("nan")] * (len(tab) - 1)
            hasil[f"{q} x {g}"] = tab
    return hasil


def _nama_sheet(kunci, dipakai):
    """Maks 31 karakter, tanpa karakter terlarang Excel, unik tanpa membedakan huruf besar kecil."""
    dasar = re.sub(r"[\[\]:*?/\\]", "_", str(kunci)).strip("'")[:31] or "sheet"
    nama, i = dasar, 1
    while nama.lower() in dipakai:
        i += 1
        akhir = f"_{i}"
        nama = dasar[:31 - len(akhir)] + akhir
    dipakai.add(nama.lower())
    return nama


def tulis_excel(tabel_dict, path):
    """Satu sheet per kunci; header tebal, panel beku, lebar kolom menyesuaikan isi (maks 60), float 1 desimal."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dipakai = set()
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        for kunci, df in (tabel_dict or {"kosong": pd.DataFrame()}).items():
            nama = _nama_sheet(kunci, dipakai)
            pakai_index = not isinstance(df.index, pd.RangeIndex)
            df.to_excel(w, sheet_name=nama, index=pakai_index)
            ws = w.sheets[nama]
            ws.freeze_panes = "A2"
            for c in ws[1]:
                c.font = Font(bold=True)
                c.alignment = Alignment(wrap_text=True, vertical="top")
            for kol in ws.columns:
                isi = [len(str(c.value)) for c in kol[1:] if c.value is not None]
                lebar = min(max([*isi, min(len(str(kol[0].value or "")), 24)]) + 2, 60)
                ws.column_dimensions[kol[0].column_letter].width = max(lebar, 8)
                if lebar >= 60:
                    for c in kol[1:]:
                        c.alignment = Alignment(wrap_text=True, vertical="top")
            for j, c in enumerate(df.columns, start=2 if pakai_index else 1):
                if pd.api.types.is_float_dtype(df[c]):
                    fmt = "0.0000" if str(c).startswith("p (") else "0.0"
                    for kol in ws.iter_cols(min_col=j, max_col=j, min_row=2):
                        for sel in kol:
                            sel.number_format = fmt
    return path


def tulis_silang(hasil, path, bahasa):
    """Tabel silang dari tabel_silang: satu sheet per variabel pemotong (tabel ditumpuk) + sheet daftar isi dengan p."""
    h, path = TEKS2[bahasa], Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    isi, baris = [], {}
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        for kunci, tab in hasil.items():
            q, g = kunci.split(" x ")
            sheet, r = g[:31], baris.get(g[:31], 2)
            pd.DataFrame([[kunci]]).to_excel(w, sheet_name=sheet, startrow=r - 2, index=False, header=False)
            tab.to_excel(w, sheet_name=sheet, startrow=r - 1)
            baris[sheet] = r + len(tab) + 4
            isi.append({"tabel": kunci, "sheet": sheet, h["p"]: tab[h["p"]].iloc[0]})
        pd.DataFrame(isi).to_excel(w, sheet_name="daftar_isi", index=False)
    return path
