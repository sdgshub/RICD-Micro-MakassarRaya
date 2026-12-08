"""Profil responden: kategori dari isian teks bebas (pekerjaan, pendidikan, sumber air, status rumah, perlindungan sosial)
dan kelompok umur/ukuran rumah tangga/lama tinggal, lalu grafik total dan silang menurut kabupaten, track, dan desa.

shortcut: kategori teks memakai kata kunci, aturan pertama yang cocok menang; isian ganda ("sumur gali, sanyo") masuk
kategori pertama yang cocok. Cek sheet "kategori" di profil.xlsx dan tambah pola bila "Lainnya" membesar.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from .analysis import DESA, bobot, tulis_excel
from .charts import batang_frekuensi, batang_silang
from .form import TEKS
from .gaya import KATEGORI, NETRAL, plt, simpan, tinta_di_atas, warna_urut

# (kolom asal, nama id, nama en, [(pola regex, kategori id, kategori en), ...]); urutan pola = prioritas, urutan kategori di grafik
TEKS_BEBAS = [
    ("d_pekerjaan_krt", "Pekerjaan kepala rumah tangga", "Household head occupation", [
        (r"tani|kebun|sawah|ternak|ngebon|garap|ngarit", "Pertanian dan peternakan", "Farming and livestock"),
        (r"buruh|kuli|serabut|harian|bangunan|tukang|pabrik|proyek|kontraktor|konveksi|konstruksi|mandor|borongan", "Buruh dan pekerja harian", "Labour and day work"),
        (r"dagang|dangang|jual|warung|wira|usaha|bengkel|jahit|toko|catering|kuliner|fillet|pasar|retail|sales", "Dagang dan usaha sendiri", "Trade and own business"),
        (r"supir|sopir|ojek|ojol|driver|kurir|satpam|security|cleaning|jasa|montir|lukis|sampah|freelance|ekspedisi|expedisi|jnt|paket|office boy|asisten rumah tangga|\\(art\\)|seniman|atlet|audio|offic|pijat|kunci|villa|guide|wisata|musik|parkir|tiktok|online|lapangan",
         "Jasa dan transportasi", "Services and transport"),
        (r"karyawan|pegawai|pns|asn|guru|honorer|tni|polri|perawat|bidan|staf|swasta|bank|peneliti|ketua r[tw]|forum rw|kepala desa|kepala sekolah|polisi|admin|farmasi|metro|satgas|gober|dkm|mbg", "Karyawan dan pegawai", "Employee"),
        (r"ibu rumah tangga|\birt\b|tidak bekerja|tdk bekerja|nganggur|pensiun|tidak ada|meninggal|almarhum|belum bekerja|belum ada pekerjaan|mencari pekerjaan|di rumah|mahasiswa|tidak menentu",
         "Tidak bekerja, mengurus rumah tangga, pensiun", "Not working, homemaking, retired")]),
    ("d_pendidikan", "Pendidikan tertinggi anggota rumah tangga", "Highest education in household", [
        (r"s2|s3|magister|doktor", "S2 atau lebih", "Master or higher"),
        (r"s1|sarjana|\bd4\b", "S1", "Bachelor"),
        (r"\bd1\b|\bd2\b|\bd3\b|diploma", "Diploma", "Diploma"),
        (r"sma|smk|slta|stm|smea|\bma\b|menengah atas|aliyah|paket c", "SMA/SMK", "Senior high"),
        (r"smp|sltp|mts|menengah pertama|paket b", "SMP", "Junior high"),
        (r"\bsd\b|\bmi\b|tidak sekolah|tidak tamat|belum sekolah|paket a", "SD atau kurang", "Primary or less")]),
    ("d_sumber_air", "Sumber air utama", "Main water source", [
        (r"pdam|ledeng|\bpam\b|perpipaan", "PDAM/ledeng", "Piped (PDAM)"),
        (r"bor|sanyo|sibel|simbel|seabel|ebel|jet|artesis|artetis|artestis|pompa|pump", "Sumur bor/pompa listrik", "Borehole or pump"),
        (r"gunung|pegunungan|mata air|air desa|seke|bumdes|pipa desa|pamdes|kali|sungai|masjid|mesjid|air dari rt|tetangga|\bsab\b", "Mata air, air desa, berbagi", "Spring, village or shared water"),
        (r"sumur|galian", "Sumur gali", "Dug well"),
        (r"beli|isi ulang|galon|tangki", "Membeli air", "Bought water")]),
    ("d_lahan_rumah", "Status rumah dan lahan", "House and land tenure", [
        (r"ontrak|onteak|sewa|kost|kos\b", "Sewa/kontrak", "Rented"),
        (r"orang ?tua|ortu|mertua|keluarga|warisan|turunan|suami|anak", "Milik keluarga", "Family owned"),
        (r"sendiri|pribadi|milik", "Milik sendiri", "Own"),
        (r"pemerintah|dinas|bos|numpang|orang lain|mess", "Lainnya (dinas, menumpang)", "Other (official, borrowed)")]),
    ("d_perlindungan_sosial", "Perlindungan sosial", "Social protection", [
        (r"tidak ada|tidak punya|belum ada|belum punya|sudah tidak|ga ada|gak ada|^tidak$|^-$|bpjs tidak", "Tidak ada", "None"),
        (r"bpjs|pbjs|kis|pbi|askes|jamsostek|pkh|bpnt|bansos|bantuan|kip|pip|beras|sembako|^ada$|ditanggung|kesehatan|yang punya", "Ada (BPJS, bansos)", "Yes (insurance, aid)")]),
]
ANGKA = [  # (kolom, nama id, nama en, batas bawah kelompok, label)
    ("d_usia", "Umur responden", "Respondent age", [18, 30, 45, 60, np.inf], ["18-29", "30-44", "45-59", "60+"]),
    ("d_jumlah_art", "Jumlah anggota rumah tangga", "Household size", [1, 3, 5, 7, np.inf], ["1-2", "3-4", "5-6", "7+"]),
    ("d_lama_tinggal", "Lama tinggal di desa (tahun)", "Years in the village", [0, 5, 15, 30, np.inf], ["<5", "5-14", "15-29", "30+"]),
]
# variabel tanpa urutan (warna kategorikal); sisanya berjenjang (gradasi)
NOMINAL = {b: {n[1 if b == "id" else 2] for n in TEKS_BEBAS if n[0] != "d_pendidikan"} for b in ("id", "en")}
LAIN = {"id": "Lainnya/tidak jelas", "en": "Other/unclear"}
POTONG_PROFIL = {"kabupaten": ("Kabupaten/kota", "Regency/city"), "track": ("Track", "Track"), "desa": ("Desa/kelurahan", "Village/ward")}


def _p(p):
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def kategori(teks, aturan, bahasa="id"):
    """Kategori pertama yang polanya cocok; Lainnya bila tidak ada; NaN bila kosong."""
    if pd.isna(teks) or not str(teks).strip():
        return np.nan
    t = str(teks).lower()
    return next((a[1 if bahasa == "id" else 2] for a in aturan if re.search(a[0], t)), LAIN[bahasa])


def profil(rt, bahasa="id"):
    """DataFrame kategori profil (kolom = nama variabel) + kolom potong; dan urutan kategori per variabel."""
    i = 1 if bahasa == "id" else 2
    d, urut = pd.DataFrame(index=rt.index), {}
    for kol, *nama, aturan in TEKS_BEBAS:
        if kol in rt:
            d[nama[i - 1]] = rt[kol].map(lambda v: kategori(v, aturan, bahasa))
            urut[nama[i - 1]] = list(dict.fromkeys(a[i] for a in aturan)) + [LAIN[bahasa]]
    for kol, *nama, batas, label in ANGKA:
        if kol in rt:
            d[nama[i - 1]] = pd.cut(pd.to_numeric(rt[kol], errors="coerce"), batas, right=False, labels=label).astype("string")
            urut[nama[i - 1]] = label
    for k in POTONG_PROFIL:
        if k in rt:
            d[k] = rt[k].map(lambda v: f"Track {v}" if k == "track" and pd.notna(v) else v)
    return d, urut


def _donut(ax, counts, colors):
    """Donat pada ax; label persen untuk irisan >= 5%. Mengembalikan irisan untuk legenda."""
    w, _, at = ax.pie(np.asarray(counts, float), colors=colors, startangle=90, counterclock=False, pctdistance=0.8,
                      wedgeprops={"width": 0.4, "edgecolor": "white"}, textprops={"fontsize": 7},
                      autopct=lambda p: f"{p:.0f}%" if p >= 5 else "")
    for a, c in zip(at, colors):
        a.set_color(tinta_di_atas(c))
    return w


def _donut_total(d, w, urut, warna, path, catatan):
    n = len(urut)
    nc = min(4, n)
    nr = -(-n // nc)
    fig, axes = plt.subplots(nr, nc, figsize=(3.6 * nc, 5.6 * nr), layout="constrained", squeeze=False)
    fig.get_layout_engine().set(h_pad=0.45)  # ruang legenda di bawah tiap donut supaya tidak menimpa judul baris berikutnya
    for ax, (v, kats) in zip(axes.flat, urut.items()):
        s = d[v].dropna()
        ks = [k for k in kats if k in set(s)]
        w_ = _donut(ax, w[s.index].groupby(s).sum().reindex(ks), [warna[v][k] for k in ks])  # irisan berbobot
        ax.set_title(f"{v}\n(n = {len(s)})", fontsize=9, loc="center")
        ax.legend(w_, ks, loc="upper center", bbox_to_anchor=(0.5, 0), fontsize=7)
    for ax in axes.flat[n:]:
        ax.axis("off")
    return simpan(fig, path, catatan)


def _donut_desa(d, v, kats, warna, bahasa, path, catatan):
    x = d[[v, "desa"]].dropna()
    j_ = pd.crosstab(x["desa"], x[v]).reindex(index=[k for k in DESA if k in set(x["desa"])],
                                              columns=[k for k in kats if k in set(x[v])])
    nc = min(4, len(j_))
    nr = -(-len(j_) // nc)
    fig, axes = plt.subplots(nr, nc, figsize=(2.6 * nc, 2.6 * nr + 1), layout="constrained", squeeze=False)
    for ax, (desa, c) in zip(axes.flat, j_.iterrows()):
        w = _donut(ax, c, [warna[k] for k in j_.columns])
        ax.set_title(f"{desa} (n={int(c.sum())})", fontsize=9, loc="center")
    for ax in axes.flat[len(j_):]:
        ax.axis("off")
    fig.legend(w, list(j_.columns), loc="outside lower center", ncol=min(len(j_.columns), 3), fontsize=7)
    fig.suptitle(f"{v} menurut desa/kelurahan" if bahasa == "id" else f"{v} by village/ward", fontsize=11, fontweight="bold")
    return simpan(fig, path, catatan)


def semua(rt, bahasa, folder, catatan=None):
    """Tulis folder/profil.xlsx dan grafik/: profil_<var>.png (total), profil_<var>_<potong>.png, donut_total.png, donut_<var>_desa.png. Daftar path PNG."""
    t, folder = TEKS[bahasa], Path(folder)
    d, urut = profil(rt, bahasa)
    w = bobot(rt)  # persen berbobot, n mentah
    tabel, paths = {}, []
    kat = pd.DataFrame([{"variabel": v, "isian": x, "kategori": k} for v, kol in
                        zip([n[1 if bahasa == "id" else 2] for n in TEKS_BEBAS], [n[0] for n in TEKS_BEBAS]) if kol in rt
                        for x, k in zip(rt[kol], d[v]) if pd.notna(x)]).drop_duplicates()
    for j, (v, kats) in enumerate(urut.items()):
        s = d[v].dropna()
        f = s.value_counts().reindex([k for k in kats if k in set(s)])
        fw = w[s.index].groupby(s).sum().reindex(f.index)
        frek = pd.DataFrame({"n": f, "persen": fw / fw.sum() * 100})
        tabel[f"{j + 1} {v}"] = frek.round(1)
        paths.append(batang_frekuensi(frek, f"{v} (n = {int(f.sum())})", folder / "grafik" / f"profil_{j + 1:02d}.png",
                                      catatan, bahasa=bahasa))
        for g, (nid, nen) in POTONG_PROFIL.items():
            if g not in d:
                continue
            x = d[[v, g]].dropna()
            j_ = pd.crosstab(x[g], x[v]).reindex(columns=[k for k in kats if k in set(x[v])])
            if g == "desa":
                j_ = j_.reindex([k for k in DESA if k in j_.index])
            p = chi2_contingency(j_.to_numpy())[1] if min(j_.shape) >= 2 else np.nan
            jw = pd.crosstab(x[g], x[v], values=w[x.index], aggfunc="sum").reindex_like(j_).fillna(0)
            pr = jw.div(jw.sum(axis=1), axis=0) * 100
            pr.index = [f"{a} (n={n})" for a, n in zip(pr.index, j_.sum(axis=1))]
            nama_g = nid if bahasa == "id" else nen
            tabel[f"{j + 1} x {g}"] = pd.concat([j_, pr.round(1).add_suffix(" (%)").set_axis(j_.index)], axis=1).assign(p_chi2=round(p, 4))
            judul = f"{v} menurut {nama_g.lower()} (n = {int(j_.to_numpy().sum())}; chi-kuadrat p {_p(p)})" if bahasa == "id" else \
                f"{v} by {nama_g.lower()} (n = {int(j_.to_numpy().sum())}; chi-square p {_p(p)})"
            paths.append(batang_silang(pr, judul, folder / "grafik" / f"profil_{j + 1:02d}_{g}.png", v, catatan, bahasa=bahasa,
                                       nominal=v in NOMINAL[bahasa]))
    warna = {}
    for v, kats in urut.items():
        pal = [NETRAL if k == LAIN[bahasa] else KATEGORI[i] for i, k in enumerate(kats)] if v in NOMINAL[bahasa] else warna_urut(len(kats))
        warna[v] = dict(zip(kats, pal))
    paths.append(_donut_total(d, w, urut, warna, folder / "grafik" / "donut_total.png", catatan))
    if "desa" in d:
        paths += [_donut_desa(d, v, kats, warna[v], bahasa, folder / "grafik" / f"donut_{j + 1:02d}_desa.png", catatan)
                  for j, (v, kats) in enumerate(urut.items())]
    tabel["kategori"] = kat
    tulis_excel(tabel, folder / "profil.xlsx")
    return paths


if __name__ == "__main__":
    a = TEKS_BEBAS[0][3]
    assert kategori("Buruh tani", a) == "Pertanian dan peternakan" and kategori("ibu rumah tangga", a).startswith("Tidak bekerja")
    assert kategori("sumur gali, sanyo", TEKS_BEBAS[2][3]) == "Sumur bor/pompa listrik" and kategori("", a) is np.nan
    assert kategori("SMA (anak)", TEKS_BEBAS[1][3]) == "SMA/SMK" and kategori("ngontrak", TEKS_BEBAS[3][3]) == "Sewa/kontrak"
    print("ok")
