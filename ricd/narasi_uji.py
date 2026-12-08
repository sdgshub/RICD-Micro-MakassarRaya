"""Narasi bagian 07 buku analisis (ricd/uji_data.py): sebaran, normalitas, uji beda, kecocokan sampel, dan kelayakan data.

Setiap fungsi menerima D (buku.muat) dan membaca output/id/07_uji_statistik/uji_statistik.xlsx lewat D.o. Angka dihitung
saat dijalankan; berkas yang belum ada menghasilkan catatan singkat, bukan galat.
"""
import pandas as pd

from . import uji_data
from .narasi_survei import _aman, _p

P7 = "07_uji_statistik/"
CATUJI = "*Hasil uji statistik belum tersedia pada data ini.*"
BESAR = [(0.01, "diabaikan"), (0.06, "kecil"), (0.14, "sedang")]
GALAT_NR = 5  # persen nonrespons item yang masih dianggap rendah


def _baca(D, sheet):
    p = D.o / "07_uji_statistik" / "uji_statistik.xlsx"
    return uji_data.baca(p, sheet, "id") if p.exists() else None


def _L(kunci):
    return uji_data.teks(kunci, "id")


def _angka(x):
    return f"{x:.0f}" if abs(x) >= 100 or x == round(x) else f"{x:.1f}" if abs(x) >= 10 else f"{x:.2f}"


def _daftar(xs):
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " dan " + xs[-1]


def _pp(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _besar(e):
    return next((n for batas, n in BESAR if e < batas), "besar")


def _bagian(t, i):
    """Variabel pada gambar ke-i (urutan sama dengan uji_data.gambar_sebaran), atau None bila tidak ada."""
    b = uji_data._potong(len(t))
    return t.iloc[b[i][0]:b[i][1]] if i < len(b) else None


def _ekstrem(t):
    """Variabel kontinu dengan ekor sangat berat: kurtosis berlebih >= 10 dan maksimum jauh di atas median."""
    return t[(t["jenis"] == _L("kontinu")) & (t["kurtosis"] >= 10) & (t["max"] > t["median"] + 5 * t["iqr"])]


def _sebaran(t):
    teks = []
    for bentuk, s in (("miring ke kanan", t[t["miring"] >= 1]), ("miring ke kiri", t[t["miring"] <= -1]),
                      ("hampir simetris", t[t["miring"].abs() < 1])):
        if len(s):
            teks.append(f"Sebaran {bentuk} pada " + _daftar(f"{r.variabel} (n = {r.n}, median {_angka(r.median)}, rata-rata "
                                                            f"{_angka(r.rata)})" for r in s.itertuples()) + ".")
    lolos = t[t["putusan"] == _L("normal")]
    teks.append("Yang lolos uji normal pada gambar ini: " + _daftar(lolos["variabel"]) + "." if len(lolos)
                else "Tidak ada variabel pada gambar ini yang lolos uji normal.")
    for r in _ekstrem(t).itertuples():
        teks.append(f"Nilai terbesar {r.variabel} adalah {_angka(r.max)}, jauh di atas median {_angka(r.median)} (kurtosis "
                    f"berlebih {r.kurtosis:.0f}); nilai ekstrem seperti ini perlu dicek ke data mentah.")
    return " ".join(teks)


@_aman
def distribusi(D):
    t = _baca(D, "distribusi")
    if t is None:
        return CATUJI
    m, tn = len(t), int((t["putusan"] == _L("tidak_normal")).sum())
    cacah, miring = int((t["jenis"] == _L("diskrit")).sum()), int((t["miring"].abs() >= 1).sum())
    mk = int(((t["miring"].abs() >= 1) | (t["jenis"] == _L("diskrit"))).sum())
    ada = t.dropna(subset=["p_sw", "p_k2", "ad"])
    tolak = (ada["p_sw"] < 0.05) & (ada["p_k2"] < 0.05) & (ada["ad"] > ada["ad_krit"])
    tak_ada = (ada["p_sw"] >= 0.05) & (ada["p_k2"] >= 0.05) & (ada["ad"] <= ada["ad_krit"])
    paling = t.loc[t["miring"].abs().idxmax()]
    umum = (f"Seluruh {m} variabel numerik berdistribusi tidak normal." if tn == m else
            f"Semua {m} variabel numerik lolos uji normal." if tn == 0 else
            f"{tn} dari {m} variabel numerik berdistribusi tidak normal.")
    umum += (f" Normal berarti Shapiro-Wilk p >= 0.05 dan |kemiringan| < 1. {miring} variabel miring kuat dan {cacah} berupa "
             f"cacah. Shapiro-Wilk, D'Agostino K2, dan Anderson-Darling menolak normalitas serempak pada {int(tolak.sum())} "
             f"dari {len(ada)} variabel yang dapat diuji" +
             (f" dan sama-sama tidak menolaknya pada {int(tak_ada.sum())}." if tak_ada.sum() else "."))
    paling = (f"Sebaran paling miring ada pada {paling['variabel']} (kemiringan {paling['miring']:.1f}, median "
              f"{_angka(paling['median'])}, rata-rata {_angka(paling['rata'])}).")
    wajar = (f"{'Sebagian besar' if mk / m >= 0.5 else 'Sebagian'} variabel survei miring atau berupa cacah (biaya, lama, jumlah "
             "orang, skor). Sebaran tidak normal seperti itu bukan cacat data. Regresi logistik, ordinal, multinomial, dan Poisson "
             "tidak mengandaikan prediktor berdistribusi normal. Maka uji beda memakai uji non-parametrik bila normalitas tidak "
             "terpenuhi, dan Welch atau ANOVA hanya bila semua kelompok normal. Untuk variabel cacah, uji normalitas hanya "
             "gambaran dan bukan syarat.")
    return "\n\n".join([f"{umum} {paling}", wajar, _sebaran(_bagian(t, 0))])


@_aman
def distribusi_lanjut(D):
    t = _baca(D, "distribusi")
    s = None if t is None else _bagian(t, 1)
    return CATUJI if t is None else _sebaran(s) if s is not None else None


def _qq(t):
    teks = []
    lolos = t[t["putusan"] == _L("normal")]
    if len(lolos):
        teks.append("Titik mengikuti garis, tanda sebaran mendekati normal, pada " + _daftar(lolos["variabel"]) + ".")
    sisa = t.drop(lolos.index)
    cacah = sisa[sisa["jenis"] == _L("diskrit")]
    for arah, s in (("kanan", sisa[sisa["miring"] >= 1]), ("kiri", sisa[sisa["miring"] <= -1])):
        if len(s):
            teks.append(f"Titik menjauh dari garis di ekor {arah} pada " + _daftar(s["variabel"]) + ".")
    lain = sisa[sisa["miring"].abs() < 1]
    if len(lain):
        teks.append("Titik melengkung tanpa kemiringan kuat pada " + _daftar(
            f"{r.variabel} (kurtosis berlebih {r.kurtosis:.1f}, {'ekor lebih berat' if r.kurtosis > 0 else 'puncak lebih datar'}"
            " dari normal)" for r in lain.itertuples()) + ".")
    if len(cacah):
        teks.append("Titik membentuk anak tangga pada " + _daftar(cacah["variabel"]) + ", ciri variabel cacah dengan banyak nilai kembar.")
    return " ".join(teks)


@_aman
def qq(D):
    t = _baca(D, "distribusi")
    return CATUJI if t is None else _qq(_bagian(t, 0))


@_aman
def qq_lanjut(D):
    t = _baca(D, "distribusi")
    s = None if t is None else _bagian(t, 1)
    return CATUJI if t is None else _qq(s) if s is not None else None


def _uji_beda_isi(b, pc):
    m = int(b["p_utama"].notna().sum())
    sig = b[b["p_bh"] < 0.05].sort_values("eps2", ascending=False)
    pakai = b["uji_utama"].str.split(":").str[0]
    peringkat = int(pakai.isin([_L("u_mw"), _L("u_kw")]).sum())
    teks = [f"{m} uji dijalankan pada {b['kode'].nunique()} variabel menurut {b['pengelompokan'].nunique()} pengelompokan, "
            f"dikoreksi Benjamini-Hochberg (BH). Uji peringkat (Mann-Whitney atau Kruskal-Wallis) menjadi uji utama pada "
            f"{peringkat} uji, yaitu bila ada kelompok tidak normal atau ragam tidak homogen; Welch atau ANOVA menjadi uji "
            f"utama pada {m - peringkat} uji."]
    par = []
    if not len(sig):
        teks.append("Tidak ada perbedaan yang signifikan setelah koreksi BH.")
    else:
        teks.append(f"{len(sig)} dari {m} uji signifikan (p BH < 0.05).")
        par, teks = par + [teks], []
        for r in sig.head(6).itertuples():
            dua = f", r rank-biserial {r.r_rb:.2f}, d Cohen {r.d:.2f}" if r.k == 2 and pd.notna(r.r_rb) and pd.notna(r.d) else ""
            teks.append(f"{r.variabel} berbeda menurut {r.pengelompokan.lower()} ({r.uji_utama.split(':')[0]}, {_p(r.p_bh)}, "
                        f"epsilon kuadrat {r.eps2:.2f}, ukuran {_besar(r.eps2)}{dua}); peringkat tertinggi pada {r.tinggi} dan "
                        f"terendah pada {r.rendah}.")
        if len(sig) > 6:
            teks.append(f"{len(sig) - 6} uji signifikan lainnya ada di sheet uji_beda.")
        kecil = int((sig["eps2"] < 0.06).sum())
        if kecil:
            teks.append(f"{kecil} dari {len(sig)} uji signifikan berukuran kecil atau diabaikan (epsilon kuadrat < 0.06), jadi "
                        "signifikan secara statistik belum berarti besar.")
        proses = sig[sig["kode"].isin(["durasi_menit", "kelengkapan"])]
        if len(proses):
            teks.append("Durasi atau kelengkapan isian berbeda menurut " + _daftar(proses["pengelompokan"].str.lower().unique()) +
                        "; pelaksanaan wawancara di kelompok itu perlu dicek.")
    par, teks = par + [teks], []
    dua, tiga = b[b["k"] == 2].dropna(subset=["p_mw", "p_welch"]), b[b["k"] >= 3].dropna(subset=["p_kw", "p_anova"])
    beda = int(((dua["p_mw"] < 0.05) != (dua["p_welch"] < 0.05)).sum() + ((tiga["p_kw"] < 0.05) != (tiga["p_anova"] < 0.05)).sum())
    teks.append(f"Uji parametrik dan non-parametrik memberi putusan berbeda pada {beda} dari {len(dua) + len(tiga)} uji yang "
                "memiliki keduanya." if beda else "Uji parametrik dan non-parametrik searah pada semua uji yang memiliki keduanya.")
    lev = int((b["p_lev"] < 0.05).sum())
    teks.append(f"Ragam antar kelompok berbeda (Levene p < 0.05) pada {lev} perbandingan; Welch dan uji peringkat tidak "
                "mengandaikan ragam sama." if lev else "Ragam antar kelompok tidak berbeda menurut Levene pada perbandingan mana pun.")
    par, teks = par + [teks], []
    k3 = sig[sig["k"] >= 3]
    if not len(k3) and (b["k"] >= 3).any():
        teks.append("Tidak ada perbandingan tiga kelompok atau lebih yang signifikan, jadi uji pasca tidak dijalankan.")
    for r in k3.head(4).itertuples():
        pas = pc[(pc["variabel"] == r.variabel) & (pc["pengelompokan"] == r.pengelompokan) & (pc["signifikan"] == _L("ya"))]
        teks.append(f"Uji pasca Mann-Whitney dengan koreksi BH pada {r.variabel} menurut {r.pengelompokan.lower()} " +
                    ("menemukan pasangan yang berbeda: " + _daftar(f"{a.kel_a} dan {a.kel_b} ({_p(a.p_bh)})" for a in pas.itertuples())
                     if len(pas) else "tidak menemukan pasangan yang berbeda") + ".")
    teks.append("Perbedaan ini menggambarkan responden dalam sampel dan tidak dapat digeneralisasi ke populasi.")
    return "\n\n".join(" ".join(x) for x in par + [teks] if x)


@_aman
def uji_beda(D):
    b, pc = _baca(D, "uji_beda"), _baca(D, "pasca")
    return CATUJI if b is None or not len(b) else _uji_beda_isi(b, pc)


def _kecocokan_isi(k, nr, d):
    teks = []
    for dim, g in k.groupby("dimensi", sort=False):
        p, chi, df = g["p_chi"].iloc[0], g["chi2"].iloc[0], int(g["df"].iloc[0])
        ujinya = f"chi-kuadrat = {chi:.2f}, df = {df}, {_pp(p)}"
        if p >= 0.05:
            teks.append(f"Menurut {dim.lower()}, komposisi responden final sesuai kuota ({ujinya}).")
        else:
            r = g.loc[g["residu"].abs().idxmax()]
            teks.append(f"Menurut {dim.lower()}, komposisi responden final menyimpang dari kuota ({ujinya}); selisih terbesar "
                        f"pada {r['kategori']} ({int(r['amatan'])} responden final dari harapan {r['harapan']:.0f}).")
    n, t = int(k.groupby("dimensi", sort=False)["amatan"].sum().iloc[0]), int(k.groupby("dimensi", sort=False)["kuota"].sum().iloc[0])
    teks.insert(0, f"Responden final {n} dari target {t} ({n / t * 100:.0f}%). Uji ini membandingkan proporsi, bukan jumlah, "
                   "terhadap proporsi kuota.")
    if (k["harapan"] < 5).any():
        teks.append("Sebagian harapan kurang dari 5, jadi p chi-kuadrat kurang andal pada dimensi itu.")
    if nr is not None and len(nr):
        s = nr[nr["bagian"] == _L("semua")].iloc[0]
        teks.append(f"Dari {int(s['n_item'])} item tanpa syarat tampil, " +
                    ("tidak ada yang kosong pada responden yang menjawab bagiannya." if s["nr_maks"] == 0 else
                     f"nonrespons item rata-rata {s['nr_rata']:.1f}% dan tertinggi {s['nr_maks']:.1f}% pada {s['item_maks']}."))
    kel = d[d["kode"] == "kelengkapan"] if d is not None else []
    if len(kel):
        teks.append(f"Median kelengkapan isian {kel['median'].iloc[0]:.1f}%.")
    return " ".join(teks)


@_aman
def kecocokan(D):
    k = _baca(D, "kecocokan_sampel")
    if k is None or not len(k):
        return CATUJI
    return _kecocokan_isi(k, _baca(D, "nonrespons"), _baca(D, "distribusi"))


def _tingkat(me, jenis):
    s = me[me["jenis_tingkat"] == _L(jenis)]
    ya, tidak = s[s["memenuhi"] == _L("ya")], s[s["memenuhi"] != _L("ya")]
    t = s["target"].iloc[0]
    teks = []
    if len(ya):
        teks.append(f"{_daftar(f'{r.tingkat} ({r.margin_final:.1f}%)' for r in ya.itertuples())} sudah memenuhi target {t:g}%")
    if len(tidak):
        teks.append(f"{_daftar(f'{r.tingkat} ({r.margin_final:.1f}%, perlu {r.n_perlu} responden, kurang {max(r.n_perlu - r.n_final, 0)})' for r in tidak.itertuples())} "
                    f"belum memenuhi target {t:g}%")
    return teks


def _margin_isi(me):
    g, lok, kab = (me[me["jenis_tingkat"] == _L(j)] for j in ("gabungan", "lokasi", "kab"))
    teks = ["Margin of error dihitung dengan rumus desain sampel, e = akar dari (DEFF bobot/n - 1/N), pada responden final; DEFF bobot adalah efek desain Kish dari bobot populasi (1 untuk satu lokasi)."]
    for r in g.itertuples():
        teks.append(f"Gabungan tiga lokasi (DEFF bobot {r.deff_bobot:.2f}): n = {r.n_final}, margin {r.margin_final:.1f}%, " +
                    (f"sudah memenuhi target {r.target:g}%." if r.memenuhi == _L("ya") else
                     f"belum memenuhi target {r.target:g}%; diperlukan sekitar {r.n_perlu} responden, kurang {max(r.n_perlu - r.n_final, 0)}."))
    for jenis, nama in (("lokasi", "lokasi"), ("kab", "kabupaten atau kota")):
        t = _tingkat(me, jenis)
        if t:
            teks.append(f"Pada tingkat {nama}, " + "; ".join(t) + ".")
    for r in g.itertuples():
        teks.append(f"Bila kuota penuh terisi (n = {r.n_kuota}), margin gabungan menjadi {r.margin_kuota:.1f}%, dan pada target final "
                    f"{r.n_target} responden margin gabungan {r.margin_target:.1f}%.")
    ok = lok[lok["margin_final"] < 10]
    if len(ok):
        teks.append(f"Lokasi yang margin finalnya di bawah 10%: {_daftar(ok['tingkat'])}.")
    kota = me[me["tingkat"].astype(str).str.contains("Kota Makassar")]
    if len(kota):
        teks.append(f"Kota Makassar (Biringkanaya dan Tallo) memakai DEFF bobot {kota['deff_bobot'].iloc[0]:.2f}.")
    q = lok[lok["margin_kuota"] > lok["target"]]
    teks.append("Pada kuota penuh, semua lokasi memenuhi target " + f"{lok['target'].iloc[0]:g}%." if not len(q) else
                f"Pada kuota penuh, {_daftar(q['tingkat'])} masih di atas target {lok['target'].iloc[0]:g}%.")
    d = me.dropna(subset=["deff"])
    if len(d):
        r = d.iloc[0]
        memenuhi = int((d["memenuhi_eff"] == _L("ya")).sum())
        teks.append(f"Dengan efek desain pengelompokan per desa (ICC 0.05, rata-rata {r['m_desa']:.0f} responden per desa), DEFF gabungan "
                    f"{r['deff']:.2f}, n efektif {r['n_eff']:.0f}, dan margin gabungan {r['margin_eff']:.1f}%; " +
                    (f"{memenuhi} dari {len(d)} tingkat memenuhi target pada hitungan ini." if memenuhi else
                     "tidak ada tingkat yang memenuhi target pada hitungan ini."))
    teks.append("Angka ini hanya indikatif. Sampel berbasis kuota dan tidak acak, jadi margin of error menunjukkan kecukupan jumlah "
                "responden, bukan batas galat inferensial yang ketat.")
    return " ".join(teks)


@_aman
def margin(D):
    me = _baca(D, "margin_error")
    return CATUJI if me is None or not len(me) else _margin_isi(me)


@_aman
def kelayakan(D):
    k, nr, d, b, me = (_baca(D, s) for s in ("kecocokan_sampel", "nonrespons", "distribusi", "uji_beda", "margin_error"))
    if k is None or d is None:
        return CATUJI
    p = k.groupby("dimensi", sort=False)["p_chi"].first()
    buruk = [x.lower() for x in p[p < 0.05].index]
    nr_maks = float(nr.loc[nr["bagian"] == _L("semua"), "nr_maks"].max()) if nr is not None and len(nr) else 0.0
    if not buruk:
        awal = f"Data layak dianalisis lebih lanjut: komposisi responden final sesuai kuota menurut {_daftar(x.lower() for x in p.index)}"
    else:
        sisa = "; komposisi lainnya sesuai kuota" if len(buruk) < len(p) else ""
        awal = (f"Data layak dianalisis dengan satu catatan: komposisi responden final menyimpang dari kuota menurut {_daftar(buruk)}. "
                f"Hasil dibaca sebagai gambaran responden dalam sampel, dan dimensi itu dipertimbangkan sebagai kontrol pada model{sisa}")
    awal += (", dan tidak ada nonrespons item pada pertanyaan tanpa syarat tampil." if nr_maks == 0 else
             f", dan nonrespons item pada pertanyaan tanpa syarat tampil paling tinggi {nr_maks:.1f}%." if nr_maks < GALAT_NR else
             f". Nonrespons item mencapai {nr_maks:.1f}% pada satu item, jadi item itu dipakai dengan hati-hati.")
    ek = _ekstrem(d)
    isi = [awal]
    if me is not None and len(me):
        belum = me[me["memenuhi"] != _L("ya")]
        if len(belum):
            isi.append("Jumlah responden final belum memenuhi target margin of error pada " + _daftar(belum["tingkat"]) +
                       "; hasil pada tingkat itu dibaca sebagai gambaran indikatif.")
    pakai = "" if b is None or not len(b) else (
        f" Uji peringkat dipakai pada {int(b['uji_utama'].str.split(':').str[0].isin([_L('u_mw'), _L('u_kw')]).sum())} dari "
        f"{int(b['p_utama'].notna().sum())} uji beda, tempat normalitas tidak terpenuhi.")
    isi.append("Sebaran tidak normal tidak menghalangi analisis: model logistik, ordinal, multinomial, dan Poisson tidak mengandaikan "
               "prediktor berdistribusi normal." + pakai)
    if len(ek):
        isi.append("Nilai ekstrem pada " + _daftar(ek["variabel"]) + " perlu dicek ke data mentah sebelum dipakai sebagai peubah "
                   "model, misalnya dengan transformasi log atau pemotongan yang dilaporkan.")
    return "\n\n".join(isi)


BAGIAN = [{
    "judul": "Uji distribusi, normalitas, dan uji beda",
    "pengantar": ("Bagian ini memeriksa apakah data survei yang sudah diproses layak dianalisis: bagaimana variabel numerik tersebar, "
                  "apakah berdistribusi normal, dan apakah kelompok responden berbeda. Setiap variabel diuji dengan uji yang sesuai "
                  "dengan sebaran dan jenisnya.\n\n"
                  "Normalitas dinilai dengan Shapiro-Wilk, D'Agostino K2, dan Anderson-Darling, disertai kemiringan dan kurtosis. "
                  "Perbedaan antar kelompok diuji dengan Mann-Whitney atau Kruskal-Wallis, dan dengan Welch atau ANOVA bila semua "
                  "kelompok normal. Semua p dikoreksi Benjamini-Hochberg, dan hanya p BH < 0.05 disebut signifikan.\n\n"
                  "Kecocokan sampel dengan kuota desain diuji dengan chi-kuadrat, lalu nonrespons item diringkas. Hasil menggambarkan "
                  "responden dalam sampel kuota. Chi-kuadrat dan uji beda tidak dibobot; hanya persen gabungan antarlokasi yang dibobot menurut jumlah penduduk."),
    "isi": [(P7 + "distribusi.png", "narasi_uji.distribusi"), (P7 + "distribusi_2.png", "narasi_uji.distribusi_lanjut"),
            (P7 + "qq.png", "narasi_uji.qq"), (P7 + "qq_2.png", "narasi_uji.qq_lanjut"),
            (P7 + "uji_beda.png", "narasi_uji.uji_beda"), (None, "narasi_uji.kecocokan"),
            (P7 + "margin_error.png", "narasi_uji.margin"), (None, "narasi_uji.kelayakan")]}]
