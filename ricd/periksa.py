"""Pemeriksaan mutu dan seleksi responden: submission mentah -> valid -> 400 final per sel kuota (desa x track x jenis kelamin).

Input `periksa` adalah hasil `clean.ratakan` SEBELUM `publik`: kolom nama, start, end, _uuid masih ada.
Keluaran (`cek`, `capaian`, laporan) tidak memuat nama atau enumerator.
"""
import difflib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import tulis_excel
from .config import (ALIAS_DESA, KUOTA, MIN_KELENGKAPAN, TANGGAL_MULAI, TARGET_ANALISIS, TRACK, USIA_MAX,
                     USIA_MIN, WAJIB)
from .form import label_tanya
from .gaya import KATEGORI, LATAR, plt, simpan

JK = ("laki_laki", "perempuan")
DURASI_PANJANG = 180  # menit; di atas ini hanya peringatan
ART_WAJAR = (1, 20)
SEL = ["desa_baku", "track", "jenis_kelamin"]
# kata utuh (huruf saja yang membatasi): "Test1" kena, "Tessa" tidak
UJI = re.compile(r"(?<![a-z])(?:tes|test|testing|coba)(?![a-z])", re.I)

KELUAR = ["tidak_bersedia", "uji_coba", "duplikat", "di_luar_lokasi", "wajib_kosong",
          "kelengkapan_rendah", "usia_tidak_valid"]
PERINGATAN = ["art_tidak_wajar", "bulan_lebih_12", "biaya_air_ekstrem", "track_tidak_konsisten", "jumlah_pergi_beda",
              "durasi_panjang"]

# teks antarmuka (id, en): kode alasan, nama kolom, judul sheet
T = {
    "tidak_bersedia": ("Tidak bersedia diwawancarai", "Declined the interview"),
    "uji_coba": ("Uji coba", "Test submission"),
    "duplikat": ("Duplikat", "Duplicate"),
    "di_luar_lokasi": ("Desa di luar lokasi kajian", "Village outside the study area"),
    "wajib_kosong": ("Isian wajib kosong", "Required answer missing"),
    "kelengkapan_rendah": ("Kelengkapan rendah", "Low completeness"),
    "usia_tidak_valid": ("Usia tidak valid", "Invalid age"),
    "art_tidak_wajar": ("Jumlah ART tidak wajar", "Implausible household size"),
    "bulan_lebih_12": ("Jumlah bulan lebih dari 12", "More than 12 months reported"),
    "biaya_air_ekstrem": ("Biaya air ekstrem", "Extreme water cost"),
    "track_tidak_konsisten": ("Track tidak sesuai jawaban migrasi", "Track inconsistent with migration answers"),
    "jumlah_pergi_beda": ("Jumlah anggota pergi tidak cocok dengan daftar", "Departed-member count differs from list"),
    "durasi_panjang": ("Durasi sangat panjang", "Very long interview"),
    "kuota desa penuh": ("Kuota desa penuh", "Village quota full"),
    "_id": ("ID", "ID"), "_submission_time": ("Waktu kirim (UTC)", "Submitted (UTC)"),
    "desa_baku": ("Desa", "Village"), "desa": ("Desa", "Village"), "kabupaten": ("Kabupaten/Kota", "Regency/City"),
    "kecamatan": ("Kecamatan", "Subdistrict"), "track": ("Track", "Track"), "jenis_kelamin": ("Jenis kelamin", "Sex"),
    "kelengkapan": ("Kelengkapan (%)", "Completeness (%)"), "durasi_menit": ("Durasi (menit)", "Duration (min)"),
    "alasan_keluar": ("Alasan dikeluarkan", "Exclusion reasons"), "peringatan": ("Peringatan", "Warnings"),
    "status": ("Status", "Status"), "alasan_status": ("Alasan status", "Status reason"),
    "kuota_420": ("Kuota 420", "Quota 420"), "kuota_400": ("Kuota 400", "Quota 400"), "masuk": ("Masuk", "Received"),
    "valid": ("Valid", "Valid"), "final": ("Final", "Final"), "cadangan": ("Cadangan", "Reserve"),
    "dikeluarkan": ("Dikeluarkan", "Excluded"), "kurang": ("Kurang", "Shortfall"),
    "kelompok": ("Kelompok", "Group"), "item": ("Item", "Item"), "jumlah": ("Jumlah", "Count"),
    "g_status": ("Status", "Status"), "g_keluar": ("Alasan dikeluarkan", "Exclusion reasons"),
    "g_peringatan": ("Peringatan", "Warnings"),
    "s_ringkasan": ("ringkasan", "summary"), "s_responden": ("per_responden", "per_respondent"),
    "s_capaian": ("capaian_kuota", "quota_progress"),
    "laki_laki": ("Laki-laki", "Male"), "perempuan": ("Perempuan", "Female"),
    "target": ("Target", "Target"), "sumbu": ("Jumlah responden", "Respondents"),
    "judul": ("Capaian sampel per desa", "Sample progress by village"),
    "bersedia": ("Bersedia", "Consented"), "g_waktu": ("Waktu kirim (WIB)", "Submitted (WIB)"),
    "pertama": ("Pertama", "First"), "terakhir": ("Terakhir", "Last"), "g_mutu": ("Mutu", "Quality"),
    "durasi_median": ("Median durasi (menit)", "Median duration (min)"),
    "kelengkapan_median": ("Median kelengkapan (%)", "Median completeness (%)"),
    "g_catatan": ("Catatan pemeriksaan (belum dikeluarkan)", "Check flags (not excluded)"),
    "tak_cocok": ("(desa tidak cocok daftar)", "(village not in list)"), "tanggal": ("Tanggal (WIB)", "Date (WIB)"),
    "terjawab": ("Terjawab", "Answered"), "persen": ("Persen bersedia (%)", "Consented (%)"),
    "tipe": ("Tipe", "Type"), "pertanyaan": ("Pertanyaan", "Question"), "nama": ("Nama variabel", "Variable"),
    "s_desa": ("per_desa", "by_village"), "s_hari": ("per_hari", "by_day"), "s_tanya": ("per_pertanyaan", "by_question"),
}


def _t(kunci, bahasa):
    return T.get(kunci, (kunci, kunci))[bahasa != "id"]


def _ejaan(teks):
    """Huruf kecil tanpa awalan wilayah, spasi, dan tanda baca."""
    t = re.sub(r"\b(?:desa|kelurahan|kel|ds)\b\.?", " ", str(teks).lower())
    return re.sub(r"[^a-z0-9]", "", t)


def baku_desa(teks, daftar):
    """Nama desa pada `daftar` yang paling mirip (rasio difflib >= 0.85), atau None."""
    if not isinstance(teks, str):
        return None
    peta = {_ejaan(d): d for d in daftar}
    n = _ejaan(teks)
    if ALIAS_DESA.get(n) in daftar:
        return ALIAS_DESA[n]
    cocok = difflib.get_close_matches(n, peta, n=1, cutoff=0.85) if n else []
    return peta[cocok[0]] if cocok else None


def kuota_sel(path=KUOTA, target=TARGET_ANALISIS):
    """Satu baris per sel (desa x track x jenis kelamin): kuota_420 dari berkas, kuota_400 = skala target, largest remainder."""
    sel = pd.DataFrame([{**{c: b[c] for c in ("kabupaten", "kecamatan", "desa")}, "track": t, "jenis_kelamin": j,
                         "kuota_420": int(b[f"{t}_{j}"])}
                        for b in pd.read_csv(path).to_dict("records") for t in "AB" for j in JK])
    total = sel["kuota_420"].sum()
    if not total:
        raise ValueError(f"{path}: kuota kosong.")
    bulat, sisa = divmod(sel["kuota_420"] * target, total)  # bilangan bulat, tanpa galat pecahan
    tambah = sisa.rank(method="first", ascending=False) <= target - bulat.sum()  # seri: urutan berkas
    return sel.assign(kuota_400=(bulat + tambah).astype(int))


def _isi(df):
    """True bila sel terisi (bukan NaN dan bukan teks kosong)."""
    return df.notna() & df.map(lambda v: str(v).strip() != "").astype(bool)


def _kelengkapan(r, form):
    """Proporsi terjawab dari WAJIB + semua select_one di grup yang dijawab.

    shortcut: syarat tampil (relevant) per pertanyaan tidak dihitung, jadi select_one yang sah kosong menurunkan angka
    sedikit; upgrade bila ambang MIN_KELENGKAPAN terlalu sering menolak.
    """
    t = form["tanya"]
    qs = [q for q, i in t.items() if not i["repeat"]]
    ada = _isi(r.reindex(columns=qs))
    grup = {g: ada[[q for q in qs if t[q]["grup"] == g]].any(axis=1) for g in {t[q]["grup"] for q in qs}}
    rel = [q for q in qs if q in WAJIB or t[q]["tipe"] == "select_one"]
    relevan = pd.DataFrame({q: pd.Series(True, index=r.index) if q in WAJIB else grup[t[q]["grup"]] for q in rel})
    return (ada[rel] & relevan).sum(axis=1) / relevan.sum(axis=1), ada[[q for q in WAJIB if q in qs]].all(axis=1)


def _duplikat(kunci, urut):
    """True untuk semua anggota kelompok kunci sama kecuali yang pertama menurut `urut` (indeks terurut)."""
    k = kunci.loc[urut]
    return (k.duplicated(keep="first") & k.notna()).reindex(kunci.index)


def _gabung(tanda):
    """dict kode -> Series bool menjadi satu teks per baris: kode yang berlaku dipisah '; '."""
    m = pd.DataFrame(tanda)
    return pd.Series(["; ".join(k for k, v in b.items() if v) for b in m.to_dict("records")], index=m.index)


def _desa_kuota():
    """{desa: kecamatan} menurut urutan berkas kuota."""
    k = pd.read_csv(KUOTA)
    return dict(zip(k["desa"], k["kecamatan"]))


def periksa(rt, pergi, form):
    """Satu baris per _id: desa baku, sel kuota, kelengkapan, durasi, alasan keluar, peringatan, status valid/dikeluarkan."""
    kec = _desa_kuota()
    daftar = list(kec)
    r = rt.reset_index(drop=True)
    perlu = ["_id", "_submission_time", "_uuid", "start", "end", "a_nama_responden", "a_enumerator", "a_desa", "a_kecamatan",
             "q_bersedia", "q_grup_sampel", "d_jenis_kelamin", "d_usia", "d_jumlah_art", "b_bulan_air_kurang",
             "b_bulan_makanan_kurang", "b_biaya_air", "c_ada_pergi", "c_jumlah_pergi", "c_pindah_6h"]
    r = r.reindex(columns=[*r.columns, *(c for c in perlu if c not in r)])
    num = {c: pd.to_numeric(r[c], errors="coerce") for c in ("d_usia", "d_jumlah_art", "b_bulan_air_kurang",
                                                              "b_bulan_makanan_kurang", "b_biaya_air", "c_jumlah_pergi")}
    utc = lambda c: pd.to_datetime(r[c], utc=True, format="ISO8601", errors="coerce")  # noqa: E731
    kirim, durasi = utc("_submission_time"), (utc("end") - utc("start")).dt.total_seconds() / 60

    desa = r["a_desa"].map(lambda v: baku_desa(v, daftar))
    kecamatan = desa.map(kec).fillna(r["a_kecamatan"].astype("string").str.strip().str.title())
    track = r["track"] if "track" in r else r["q_grup_sampel"].map(lambda v: TRACK.get(str(v)))
    kelengkapan, wajib_ada = _kelengkapan(r, form)

    tidak = r["q_bersedia"].eq("tidak")
    nama = r["a_nama_responden"].astype("string").str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
    kunci_nama = (nama.where(nama.ne("")) + "|" + desa.fillna(r["a_desa"].map(_ejaan)) + "|" + num["d_usia"].astype("string"))
    urut = pd.DataFrame({"l": -kelengkapan, "k": kirim, "i": r["_id"]}).sort_values(["l", "k", "i"]).index
    uji = (r["a_nama_responden"].astype("string").str.contains(UJI, na=False) | r["a_enumerator"].astype("string").str.contains(UJI, na=False)
           | (kirim.dt.tz_localize(None) < pd.Timestamp(TANGGAL_MULAI)))
    usia = num["d_usia"]

    # yang lain hanya bermakna untuk responden yang bersedia: penolak memang singkat, tidak lengkap, tanpa usia
    ok = ~tidak
    keluar = {
        "tidak_bersedia": tidak,
        "uji_coba": uji,
        "duplikat": _duplikat(r["_uuid"].astype("string"), urut) | _duplikat(kunci_nama, urut),
        "di_luar_lokasi": desa.isna() & r["a_desa"].notna(),
        "wajib_kosong": ok & ~wajib_ada,
        "kelengkapan_rendah": ok & (kelengkapan < MIN_KELENGKAPAN),
        "usia_tidak_valid": ok & ((usia < USIA_MIN) | (usia > USIA_MAX)),
    }
    q1, q3 = num["b_biaya_air"].quantile([0.25, 0.75])
    n_pergi = r["_id"].map(pergi["_id"].value_counts() if len(pergi) else {}).fillna(0)
    peringatan = {
        "art_tidak_wajar": (num["d_jumlah_art"] < ART_WAJAR[0]) | (num["d_jumlah_art"] > ART_WAJAR[1]),
        "bulan_lebih_12": (num["b_bulan_air_kurang"] > 12) | (num["b_bulan_makanan_kurang"] > 12),
        "biaya_air_ekstrem": num["b_biaya_air"] > q3 + 3 * (q3 - q1),
        "track_tidak_konsisten": track.eq("A") & r["c_ada_pergi"].ne("ya") & r["c_pindah_6h"].ne("ya"),
        "jumlah_pergi_beda": r["c_ada_pergi"].eq("ya") & n_pergi.ne(num["c_jumlah_pergi"]),
        "durasi_panjang": durasi > DURASI_PANJANG,
    }
    alasan = _gabung(keluar)
    return pd.DataFrame({
        "_id": r["_id"], "_submission_time": kirim.dt.tz_localize(None), "desa_baku": desa, "kecamatan": kecamatan,
        "track": track, "jenis_kelamin": r["d_jenis_kelamin"], "kelengkapan": kelengkapan.round(3),
        "durasi_menit": durasi.round(1), "alasan_keluar": alasan, "peringatan": _gabung(peringatan),
        "status": np.where(alasan.eq(""), "valid", "dikeluarkan")})


def seleksi(cek, kuota_path=KUOTA, target=TARGET_ANALISIS):
    """Pilih responden final per sel sampai kuota_400, lalu kelebihan sel mengisi sisa target total desa (desa yang sama saja).

    Urutan kualitas: peringatan paling sedikit, kelengkapan tertinggi, submission paling awal.
    Status baru: final, cadangan (valid tapi kuota desa penuh), dikeluarkan. Kembalikan (cek, capaian).
    """
    kuota = kuota_sel(kuota_path, target)
    c = cek.copy()
    c["peringatan"] = c["peringatan"].fillna("")
    # durasi tidak ikut menentukan urutan (arahan 9 Des 2026); peringatan lain tetap hanya catatan
    n_per = c["peringatan"].map(lambda s: len([k for k in s.split("; ") if k and k != "durasi_panjang"]))
    v = (c[c["status"] == "valid"].assign(n_per=n_per)
         .sort_values(["n_per", "kelengkapan", "_submission_time", "_id"], ascending=[True, False, True, True]))
    v["urut"] = v.groupby(SEL, dropna=False).cumcount()
    v = v.merge(kuota.rename(columns={"desa": "desa_baku"})[[*SEL, "kuota_400"]], on=SEL, how="left")  # sel tak dikenal: kuota 0
    v["final"] = v["urut"] < v["kuota_400"].fillna(0)
    # kelebihan sel (mis. Track B sudah penuh) mengisi sisa target total desa, sesuai arahan tim 7 Nov 2026
    sisa = kuota.groupby("desa")["kuota_400"].sum() - v[v["final"]].groupby("desa_baku").size().reindex(kuota["desa"].unique(), fill_value=0)
    lebih = v[~v["final"] & v["desa_baku"].isin(sisa.index)]  # urutan kualitas v tetap
    v.loc[lebih.index[lebih.groupby("desa_baku").cumcount() < lebih["desa_baku"].map(sisa.clip(lower=0))], "final"] = True
    # total masih di bawah target (kelurahan Kota Makassar kurang 1): cadangan terbaik desa lain menutup sisa, jadi n tetap
    # 400 dan Kota Makassar memakai seluruh kuota 420-nya, margin tiap lokasi di bawah 10% (keputusan 9 Des 2026)
    kurang = target - int(v["final"].sum())
    if kurang > 0:
        v.loc[v.index[~v["final"] & v["kuota_400"].notna()][:kurang], "final"] = True
    final = v.loc[v["final"], "_id"]

    valid = c["status"] == "valid"
    c.loc[valid, "status"] = np.where(c.loc[valid, "_id"].isin(final), "final", "cadangan")
    c["alasan_status"] = np.select([c["status"] == "dikeluarkan", c["status"] == "cadangan"],
                                   [c["alasan_keluar"], "kuota desa penuh"], default="")

    d = c.rename(columns={"desa_baku": "desa"}).assign(valid=lambda x: x["status"].isin(["final", "cadangan"]),
                                                       final=lambda x: x["status"] == "final")
    hitung = d.groupby(["desa", "track", "jenis_kelamin"]).agg(masuk=("_id", "size"), valid=("valid", "sum"),
                                                              final=("final", "sum")).reset_index()
    cap = kuota.merge(hitung, how="left", on=["desa", "track", "jenis_kelamin"])
    isi = ["masuk", "valid", "final"]
    cap[isi] = cap[isi].fillna(0).astype(int)
    cap["kurang"] = (cap["kuota_400"] - cap["final"]).clip(lower=0)
    return c, cap


def _diagram(capaian, bahasa, path, catatan):
    """Batang horizontal per desa: target dan final berdampingan, satu sumbu x."""
    d = capaian.groupby("desa", sort=False)[["kuota_400", "final"]].sum()
    target = int(d["kuota_400"].sum())
    fig, ax = plt.subplots(figsize=(8, 2 + 0.42 * len(d)), layout="constrained")
    if catatan:
        fig.get_layout_engine().set(rect=(0, 0.03, 1, 0.97))
    fig.suptitle(_t("judul", bahasa), x=0.01, ha="left", fontsize=11, fontweight="bold")
    y, h = np.arange(len(d)), 0.38
    for geser, kolom, warna, label in ((-h / 2, "kuota_400", KATEGORI[0], f"{_t('target', bahasa)} ({target})"),
                                      (h / 2, "final", KATEGORI[1], f"{_t('final', bahasa)} ({int(d['final'].sum())})")):
        # celah 2px warna latar antar batang
        ax.bar_label(ax.barh(y + geser, d[kolom], h, color=warna, edgecolor=LATAR, linewidth=1.5, label=label), padding=3, fontsize=9)
    ax.set_yticks(y, d.index)
    ax.set_ylim(len(d) - 0.5, -0.5)
    ax.set_xlim(0, max(d.max().max() * 1.15, 1))
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(_t("sumbu", bahasa))
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper right", ncol=2)  # di luar sumbu: tidak menimpa batang
    return simpan(fig, path, catatan)


def _sebut(cek, kolom, kode):
    """Jumlah baris yang daftar kode di `kolom` memuat `kode`."""
    return int(cek[kolom].fillna("").str.split("; ").map(lambda daftar: kode in daftar).sum())


def _per_responden(cek, b):
    """Tabel per responden berlabel bahasa b; daftar putih kolom: nama responden, enumerator, dan uuid tidak pernah ikut."""
    kolom = ["_id", "_submission_time", "desa_baku", "kecamatan", "track", "jenis_kelamin", "kelengkapan", "durasi_menit",
             "alasan_keluar", "peringatan", "status", "alasan_status"]
    resp = cek[[x for x in kolom if x in cek]].fillna({"alasan_keluar": "", "peringatan": ""}).copy()
    for x in ("alasan_keluar", "peringatan", "alasan_status"):
        if x in resp:
            resp[x] = resp[x].fillna("").map(lambda s: "; ".join(_t(k, b) for k in s.split("; ")) if s else "")
    resp["kelengkapan"] = (resp["kelengkapan"] * 100).round(1)
    resp["status"] = resp["status"].map(lambda s: _t(s, b))
    resp["jenis_kelamin"] = resp["jenis_kelamin"].map(lambda s: _t(s, b) if isinstance(s, str) else s)
    return resp.rename(columns=lambda x: _t(x, b))


def laporan_status(cek, rt, form, bahasa, folder):
    """Status data selama turlap, belum dibersihkan dan belum diseleksi: tulis folder/status_data.xlsx.

    Sheet: ringkasan, per desa x track x jenis kelamin, per hari x desa, jumlah terjawab per pertanyaan, per responden.
    Hasil pemeriksaan hanya dicatat; tidak ada submission yang dikeluarkan. rt hanya dihitung, tidak ditulis.
    """
    b, folder, desa = bahasa, Path(folder), _desa_kuota()
    c = cek[cek["alasan_keluar"].fillna("").map(lambda s: "tidak_bersedia" not in s.split("; "))]
    c = c.assign(desa_baku=c["desa_baku"].fillna(_t("tak_cocok", b)))
    wib = c["_submission_time"] + pd.Timedelta(hours=7)
    jam = lambda t: f"{t:%Y-%m-%d %H:%M}" if pd.notna(t) else ""  # noqa: E731
    ringkas = [("g_status", "masuk", len(cek)), ("g_status", "tidak_bersedia", len(cek) - len(c)),
               ("g_status", "bersedia", len(c)), ("g_waktu", "pertama", jam(wib.min())), ("g_waktu", "terakhir", jam(wib.max())),
               ("g_mutu", "durasi_median", round(c["durasi_menit"].median(), 1)),
               ("g_mutu", "kelengkapan_median", round(c["kelengkapan"].median() * 100, 1)),
               *(("g_catatan", k, _sebut(c, "alasan_keluar", k)) for k in KELUAR[1:]),
               *(("g_peringatan", k, _sebut(c, "peringatan", k)) for k in PERINGATAN)]
    ringkasan = pd.DataFrame([(_t(g, b), _t(k, b), v) for g, k, v in ringkas],
                             columns=[_t("kelompok", b), _t("item", b), _t("jumlah", b)])

    n = c.groupby(["desa_baku", "track", "jenis_kelamin"]).size()
    urut = [*desa, *sorted(set(c["desa_baku"]) - set(desa))]  # desa tanpa submission tetap tampil dengan 0
    per_desa = pd.DataFrame([{_t("kecamatan", b): desa.get(x, ""), _t("desa", b): x,
                              **{f"{t} {_t(j, b)}": int(n.get((x, t, j), 0)) for t in "AB" for j in JK},
                              _t("jumlah", b): int((c["desa_baku"] == x).sum())} for x in urut])
    hari = pd.crosstab(wib.dt.date.rename(_t("tanggal", b)), c["desa_baku"])
    hari = hari[[x for x in urut if x in hari]].assign(**{_t("jumlah", b): hari.sum(axis=1)}).reset_index()

    r = rt[rt["_id"].isin(c["_id"])]
    qs = [q for q, i in form["tanya"].items() if not i["repeat"]]
    isi = _isi(r.reindex(columns=qs)).sum()
    tanya = pd.DataFrame({_t("nama", b): qs, _t("pertanyaan", b): [label_tanya(form, q, b) for q in qs],
                          _t("tipe", b): [form["tanya"][q]["tipe"] for q in qs], _t("terjawab", b): isi.to_numpy(),
                          _t("persen", b): (isi / max(len(r), 1) * 100).round(1).to_numpy()})

    return tulis_excel({_t("s_ringkasan", b): ringkasan, _t("s_desa", b): per_desa, _t("s_hari", b): hari,
                        _t("s_tanya", b): tanya, _t("s_responden", b): _per_responden(c, b)},
                       folder / "status_data.xlsx")


PROGRES = ("<!-- progres:mulai -->", "<!-- progres:selesai -->")


def tulis_progres(cek, capaian, readme):
    """Tulis ulang bagian README di antara penanda PROGRES: capaian per desa dari hasil seleksi (bahasa Inggris)."""
    readme = Path(readme)
    teks = readme.read_text(encoding="utf-8")
    awal, akhir = teks.index(PROGRES[0]) + len(PROGRES[0]), teks.index(PROGRES[1])
    baris, kec_lalu = [], None
    for (kab, kec, desa), g in capaian.groupby(["kabupaten", "kecamatan", "desa"], sort=False):
        masuk, final = int(g["masuk"].sum()), int(g["final"].sum())
        kurang = max(int(g["kuota_400"].sum()) - final, 0)  # kelebihan sel ikut mengisi target desa
        if not masuk:
            status = "Pending"
        elif not kurang:
            status = "**Completed**"
        else:
            sisa = ", ".join(f"Track {r.track} {'male' if r.jenis_kelamin == 'laki_laki' else 'female'}"
                             for r in g[g["kurang"] > 0].itertuples())
            status = f"**In progress** ({kurang} remaining; under cell quota: {sisa})"
        baris.append(f"| {f'**{kec}** ({kab})' if kec != kec_lalu else ''} | {desa} | {int(g['kuota_420'].sum())} "
                     f"| {masuk} | {final} / {int(g['kuota_400'].sum())} | {status} |")
        kec_lalu = kec
    status = cek["status"]
    final, target = int((status == "final").sum()), int(capaian["kuota_400"].sum())
    # capaian dihitung terhadap target desa: final di atas target desa hanya tambalan total 400, bukan capaian
    isi_target = int(capaian.groupby("desa")[["final", "kuota_400"]].sum().min(axis=1).sum())
    tambal = f" ({final - isi_target} of them from villages above target, topping up the total)" if final > isi_target else ""
    t = pd.to_datetime(cek["_submission_time"]).max()
    isi = (f"\n\nAs of **{t.day} {t:%B %Y}** (latest submission), **{len(cek)}** household surveys have been received; "
           f"**{isi_target} of {target}** village target places are filled ({isi_target / target:.1%}) and {final} respondents are final{tambal}; "
           f"{int((status == 'dikeluarkan').sum())} excluded. "
           "This section is rewritten by `run.py status` and `run.py analisis`.\n\n"
           "| Sub-district | Village / Ward | Target (420) | Received | Final / quota (400) | Status |\n"
           "|---|---|:---:|:---:|:---:|---|\n" + "\n".join(baris) +
           f"\n| **Total** | **{capaian['desa'].nunique()} villages** | **{int(capaian['kuota_420'].sum())}** "
           f"| **{len(cek)}** | **{final} / {target}** | **{isi_target / target:.1%} of target** |\n\n")
    readme.write_text(teks[:awal] + isi + teks[akhir:], encoding="utf-8")
    return readme


def laporan_mutu(cek, capaian, bahasa, folder, catatan=None):
    """Tulis folder/data_check.xlsx (ringkasan, per responden tanpa nama, capaian kuota) dan folder/grafik/capaian_desa.png."""
    b, folder = bahasa, Path(folder)
    sebut = lambda kolom, kode: _sebut(cek, kolom, kode)  # noqa: E731
    status = cek["status"]
    ringkas = [("g_status", "masuk", len(cek)), ("g_status", "dikeluarkan", (status == "dikeluarkan").sum()),
               ("g_status", "valid", status.isin(["valid", "final", "cadangan"]).sum()),
               ("g_status", "final", (status == "final").sum()), ("g_status", "cadangan", (status == "cadangan").sum()),
               ("g_status", "kurang", capaian["kurang"].sum()),
               *(("g_keluar", k, sebut("alasan_keluar", k)) for k in KELUAR),
               *(("g_peringatan", k, sebut("peringatan", k)) for k in PERINGATAN)]
    ringkasan = pd.DataFrame([(_t(g, b), _t(k, b), int(n)) for g, k, n in ringkas],
                             columns=[_t("kelompok", b), _t("item", b), _t("jumlah", b)])

    cap = capaian.assign(jenis_kelamin=capaian["jenis_kelamin"].map(lambda s: _t(s, b)))
    xlsx = tulis_excel({_t("s_ringkasan", b): ringkasan,
                        _t("s_responden", b): _per_responden(cek, b),
                        _t("s_capaian", b): cap.rename(columns=lambda x: _t(x, b))}, folder / "data_check.xlsx")
    return xlsx, _diagram(capaian, b, folder / "grafik" / "capaian_desa.png", catatan)
