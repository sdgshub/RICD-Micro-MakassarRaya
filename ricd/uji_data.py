"""Uji kelayakan data survei: sebaran dan normalitas variabel numerik, uji beda antar kelompok, kecocokan sampel
dengan kuota desain, dan nonrespons item. Keluaran: uji_statistik.xlsx dan PNG sebaran, Q-Q, serta besar efek uji beda.
"""
import textwrap
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
from openpyxl import load_workbook
from scipy import stats
from statsmodels.stats.multitest import multipletests

from . import analysis, periksa
from .analysis import tulis_excel
from .config import FORM, POPULASI as POP
from .form import label_pilihan, label_tanya
from .gaya import GRID, KATEGORI, LATAR, SEKUENSIAL, SUMBU, TINTA, TINTA2, plt, simpan, tinta_di_atas
from .silang_lanjut import T as T_SILANG
from .sintesis import URUT_KAB, _bingkai, skor_dampak

GRUP = ["track", "d_jenis_kelamin", "kabupaten"]
MIN_G = 5        # n minimum per kelompok
ALFA = 0.05
MAKS_PANEL = 9
DISKRIT_MAKS = 15  # nilai berbeda paling banyak agar variabel bilangan bulat dianggap cacah
# populasi (jiwa) per tingkat dari config.POPULASI (Sampling Makassar 420 HH, BPS 2025); gabungan = jumlah tiga lokasi
POPULASI = {**POP, "gabungan": sum(POP[k] for k in pd.read_csv(periksa.KUOTA)["kecamatan"].unique())}
TARGET_MARGIN = {"gabungan": 5.0, "lokasi": 10.0, "kab": 10.0}  # persen, menurut desain sampel
ICC = 0.05

# teks antarmuka (id, en): nama kolom, nilai sel, dan kata di gambar
P = {
    "variabel": ("Variabel", "Variable"), "kode": ("Kode", "Code"), "jenis": ("Jenis", "Type"),
    "kontinu": ("kontinu", "continuous"), "diskrit": ("diskrit (cacah)", "discrete (count)"), "n": ("n", "n"),
    "rata": ("Rata-rata", "Mean"), "median": ("Median", "Median"), "sd": ("SD", "SD"), "iqr": ("IQR", "IQR"),
    "min": ("Min", "Min"), "max": ("Maks", "Max"), "miring": ("Kemiringan", "Skewness"),
    "kurtosis": ("Kurtosis berlebih", "Excess kurtosis"), "w": ("W Shapiro-Wilk", "Shapiro-Wilk W"),
    "p_sw": ("p (Shapiro-Wilk)", "p (Shapiro-Wilk)"), "p_k2": ("p (D'Agostino K2)", "p (D'Agostino K2)"),
    "ad": ("A2 Anderson-Darling", "Anderson-Darling A2"), "ad_krit": ("Nilai kritis A2 (5%)", "A2 critical value (5%)"),
    "putusan": ("Putusan normalitas", "Normality verdict"), "normal": ("normal", "normal"),
    "tidak_normal": ("tidak normal", "not normal"), "tak_uji": ("tidak dapat diuji", "cannot be tested"),
    "catatan": ("Catatan", "Note"),
    "cat_diskrit": ("Variabel cacah: uji normalitas hanya bersifat deskriptif.",
                    "Count variable: the normality test is descriptive only."),
    "pengelompokan": ("Pengelompokan", "Grouping"), "kelompok": ("Kelompok (n)", "Groups (n)"),
    "k": ("Jumlah kelompok", "Number of groups"), "p_lev": ("p (Levene)", "p (Levene)"),
    "u": ("U Mann-Whitney", "Mann-Whitney U"), "p_mw": ("p (Mann-Whitney)", "p (Mann-Whitney)"),
    "r_rb": ("r rank-biserial", "Rank-biserial r"), "t": ("t Welch", "Welch t"), "p_welch": ("p (Welch)", "p (Welch)"),
    "d": ("d Cohen", "Cohen d"), "h": ("H Kruskal-Wallis", "Kruskal-Wallis H"),
    "p_kw": ("p (Kruskal-Wallis)", "p (Kruskal-Wallis)"), "eps2": ("Epsilon kuadrat", "Epsilon squared"),
    "f": ("F ANOVA", "ANOVA F"), "p_anova": ("p (ANOVA)", "p (ANOVA)"), "uji_utama": ("Uji utama", "Primary test"),
    "p_utama": ("p (uji utama)", "p (primary test)"), "p_bh": ("p (BH)", "p (BH)"),
    "signifikan": ("Signifikan (p BH < 0.05)", "Significant (BH p < 0.05)"), "ya": ("Ya", "Yes"), "tidak": ("Tidak", "No"),
    "tinggi": ("Peringkat tertinggi", "Highest rank"), "rendah": ("Peringkat terendah", "Lowest rank"),
    "u_mw": ("Mann-Whitney U", "Mann-Whitney U"), "u_welch": ("Welch t", "Welch t"),
    "u_kw": ("Kruskal-Wallis", "Kruskal-Wallis"), "u_anova": ("ANOVA satu arah", "One-way ANOVA"),
    "a_dua_normal": ("kedua kelompok normal", "both groups normal"),
    "a_tak_normal": ("ada kelompok tidak normal", "a group is not normal"),
    "a_semua_normal": ("semua kelompok normal dan ragam homogen", "all groups normal and variances homogeneous"),
    "a_lain": ("ada kelompok tidak normal atau ragam tidak homogen", "a group is not normal or variances differ"),
    "kel_a": ("Kelompok A", "Group A"), "kel_b": ("Kelompok B", "Group B"), "n_a": ("n A", "n A"), "n_b": ("n B", "n B"),
    "med_a": ("Median A", "Median A"), "med_b": ("Median B", "Median B"),
    "dimensi": ("Dimensi", "Dimension"), "kategori": ("Kategori", "Category"), "kuota": ("Target kuota", "Quota target"),
    "amatan": ("Responden final", "Final respondents"), "persen_kuota": ("Persen kuota (%)", "Quota share (%)"),
    "persen_amatan": ("Persen final (%)", "Final share (%)"), "harapan": ("Harapan", "Expected"),
    "residu": ("Residu baku", "Standardised residual"), "chi2": ("Chi-kuadrat", "Chi-square"), "df": ("df", "df"),
    "p_chi": ("p (chi-kuadrat)", "p (chi-square)"),
    "d_track": ("Track sampel", "Sample track"), "d_jk": ("Jenis kelamin", "Gender"),
    "d_kec": ("Kecamatan", "Sub-district"),
    "bagian": ("Bagian kuesioner", "Questionnaire section"), "n_resp": ("Responden", "Respondents"),
    "n_item": ("Jumlah item", "Items"), "nr_rata": ("Rata-rata nonrespons item (%)", "Mean item non-response (%)"),
    "nr_maks": ("Nonrespons item tertinggi (%)", "Highest item non-response (%)"),
    "item_maks": ("Item dengan nonrespons tertinggi", "Item with highest non-response"),
    "semua": ("Semua bagian", "All sections"), "track": ("Track", "Track"),
    "g_normal": ("Kurva normal terpasang (rata-rata dan SD data)", "Fitted normal curve (data mean and SD)"),
    "g_hist": ("Histogram", "Histogram"), "g_jumlah": ("Jumlah responden", "Respondents"),
    "g_teori": ("Kuantil normal teoretis", "Theoretical normal quantile"),
    "g_amati": ("Nilai teramati", "Observed value"),
    "g_judul_dist": ("Sebaran variabel numerik dengan kurva normal terpasang (responden final: {n}; bagian {i} dari {m})",
                     "Distribution of numeric variables with a fitted normal curve (final respondents: {n}; part {i} of {m})"),
    "g_judul_qq": ("Plot Q-Q normal variabel numerik (responden final: {n}; bagian {i} dari {m})",
                   "Normal Q-Q plots of numeric variables (final respondents: {n}; part {i} of {m})"),
    "g_cat_dist": ("n per panel tertera di atas panel. Normal bila Shapiro-Wilk p >= 0.05 dan |kemiringan| < 1. Variabel cacah "
                   "diuji hanya sebagai gambaran. Nilai di atas persentil 99 pada variabel kontinu yang sangat miring tidak "
                   "digambar bila tertera pada panel.",
                   "n per panel is shown above each panel. Normal if Shapiro-Wilk p >= 0.05 and |skewness| < 1. Count "
                   "variables are tested for description only. Values above the 99th percentile of very skewed continuous "
                   "variables are not drawn where stated on the panel."),
    "g_cat_qq": ("Titik di sekitar garis berarti mendekati normal. Variabel cacah membentuk anak tangga (banyak nilai kembar). "
                 "Nilai di atas persentil 99 pada variabel kontinu yang sangat miring tidak digambar bila tertera pada panel.",
                 "Points near the line indicate near-normality. Count variables form steps (many tied values). Values "
                 "above the 99th percentile of very skewed continuous variables are not drawn where stated on the panel."),
    "g_dipotong": ("{k} nilai di atas P99 tidak digambar", "{k} values above P99 not drawn"),
    "g_info": ("n = {n}, kemiringan {s:.1f}, {v}", "n = {n}, skewness {s:.1f}, {v}"),
    "g_judul_beda": ("Besar efek perbedaan variabel numerik antar kelompok, epsilon kuadrat (responden final: {n})",
                     "Effect size of differences in numeric variables between groups, epsilon squared (final respondents: {n})"),
    "g_cat_beda": ("Warna dan angka: epsilon kuadrat Kruskal-Wallis (0 = tidak ada beda peringkat; 0.01 kecil, 0.06 sedang, "
                   "0.14 besar). Bintang menurut p BH uji utama tiap sel (Welch atau ANOVA bila semua kelompok normal, selain "
                   "itu Mann-Whitney atau Kruskal-Wallis): * < 0.05, ** < 0.01. Koreksi Benjamini-Hochberg atas {m} uji. "
                   "Kelompok dengan n < {g} dilewati; sel abu-abu tidak dapat diuji.",
                   "Colour and figure: Kruskal-Wallis epsilon squared (0 = no rank difference; 0.01 small, 0.06 medium, 0.14 "
                   "large). Stars follow the BH p of each cell's primary test (Welch or ANOVA when all groups are normal, "
                   "otherwise Mann-Whitney or Kruskal-Wallis): * < 0.05, ** < 0.01. Benjamini-Hochberg correction over {m} "
                   "tests. Groups with n < {g} are skipped; grey cells could not be tested."),
    "g_bar": ("Epsilon kuadrat", "Epsilon squared"),
    "tingkat": ("Tingkat", "Level"), "jenis_tingkat": ("Jenis tingkat", "Level type"),
    "gabungan": ("Gabungan tiga lokasi", "Three sites combined"), "lokasi": ("Lokasi", "Site"),
    "kab": ("Kabupaten/kota", "Regency/city"), "populasi": ("Populasi (N)", "Population (N)"),
    "target": ("Target margin (%)", "Target margin (%)"), "n_final": ("n final", "Final n"),
    "margin_final": ("Margin capaian (%)", "Achieved margin (%)"), "memenuhi": ("Memenuhi target", "Meets target"),
    "n_kuota": ("n kuota penuh", "Full-quota n"), "margin_kuota": ("Margin pada kuota penuh (%)", "Margin at full quota (%)"),
    "n_target": ("n target final", "Final-target n"), "margin_target": ("Margin pada target final (%)", "Margin at final target (%)"),
    "n_perlu": ("n yang diperlukan", "n required"), "m_desa": ("Rata-rata responden per desa (m)", "Mean respondents per village (m)"),
    "deff_bobot": ("DEFF bobot populasi", "Population-weight DEFF"), "deff": ("DEFF", "DEFF"), "n_eff": ("n efektif", "Effective n"), "margin_eff": ("Margin dengan DEFF (%)", "Margin with DEFF (%)"),
    "memenuhi_eff": ("Memenuhi target dengan DEFF", "Meets target with DEFF"),
    "g_judul_margin": ("Margin of error capaian pada responden final saat ini (n = {n}) terhadap target",
                       "Achieved margin of error on current final respondents (n = {n}) against target"),
    "g_margin": ("Margin of error (%)", "Margin of error (%)"),
    "g_cap": ("Capaian saat ini", "Achieved now"), "g_kuota": ("Bila kuota penuh", "At full quota"),
    "g_deff": ("Capaian dengan DEFF", "Achieved with DEFF"),
    "g_target": ("Target {t:g}%", "Target {t:g}%"),
    "g_cat_margin": ("Margin e = sqrt(DEFF bobot/n - 1/N), rumus desain sampel; N dari Sampling Makassar 420 HH; DEFF bobot = DEFF Kish bobot populasi antar lokasi (1 untuk satu lokasi). DEFF = 1 + (m - 1) x ICC "
                     "dengan ICC {icc:g} dan m = rata-rata responden final per desa; n efektif = n / DEFF. Angka indikatif: "
                     "sampel berbasis kuota, bukan acak.",
                     "Margin e = sqrt(weight DEFF/n - 1/N), the sampling design formula; N from Sampling Makassar 420 HH; weight DEFF = Kish DEFF of the population weights across sites (1 for one site). DEFF = 1 + (m - 1) "
                     "x ICC with ICC {icc:g} and m = mean final respondents per village; effective n = n / DEFF. Indicative figure: "
                     "the sample is quota based, not random."),
}
NAMA = {  # nama pendek variabel; selain ini dipakai label form
    "d_usia": ("Usia responden (tahun)", "Respondent age (years)"),
    "d_jumlah_art": ("Jumlah anggota rumah tangga", "Household size"),
    "d_lama_tinggal": ("Lama tinggal di desa (tahun)", "Years living in the village"),
    "b_biaya_air": ("Biaya air per bulan (Rp)", "Monthly water cost (IDR)"),
    "b_bulan_air_kurang": ("Bulan kekurangan air", "Months of water shortage"),
    "b_bulan_makanan_kurang": ("Bulan kekurangan pangan", "Months of food shortage"),
    "b_panen_gagal": ("Panen buruk berturut-turut (kali)", "Consecutive poor harvests"),
    "c_jumlah_pergi": ("Anggota yang pergi (orang)", "Members who left"),
    "strategi": ("Jumlah strategi adaptasi", "Number of coping strategies"),
    "skor_dampak": ("Skor dampak (0 sampai 5)", "Impact score (0 to 5)"),
    "durasi_menit": ("Durasi wawancara (menit)", "Interview duration (min)"),
    "kelengkapan": ("Kelengkapan isian (%)", "Form completeness (%)"),
}
KOL = {
    "distribusi": ["variabel", "kode", "jenis", "n", "rata", "median", "sd", "iqr", "min", "max", "miring", "kurtosis", "w",
                   "p_sw", "p_k2", "ad", "ad_krit", "putusan", "catatan"],
    "uji_beda": ["variabel", "kode", "pengelompokan", "kelompok", "k", "n", "p_lev", "u", "p_mw", "r_rb", "t", "p_welch", "d",
                 "h", "p_kw", "eps2", "f", "p_anova", "uji_utama", "p_utama", "p_bh", "signifikan", "tinggi", "rendah"],
    "pasca": ["variabel", "pengelompokan", "kel_a", "kel_b", "n_a", "n_b", "med_a", "med_b", "u", "p_mw", "r_rb", "p_bh",
              "signifikan"],
    "kecocokan_sampel": ["dimensi", "kategori", "kuota", "amatan", "persen_kuota", "persen_amatan", "harapan", "residu",
                         "chi2", "df", "p_chi"],
    "nonrespons": ["bagian", "n_resp", "n_item", "nr_rata", "nr_maks", "item_maks"],
    "margin_error": ["tingkat", "jenis_tingkat", "populasi", "target", "n_final", "margin_final", "memenuhi", "n_perlu", "n_kuota",
                     "margin_kuota", "n_target", "margin_target", "deff_bobot", "m_desa", "deff", "n_eff", "margin_eff", "memenuhi_eff"],
}
TIGA_DESIMAL = {"w", "ad", "ad_krit", "miring", "kurtosis", "u", "r_rb", "t", "d", "h", "eps2", "f", "residu", "chi2", "margin_final", "margin_kuota", "margin_target", "margin_eff", "deff", "deff_bobot", "m_desa", "n_eff"}


def teks(kunci, bahasa):
    return P[kunci][bahasa == "en"]


def baca(path, sheet, bahasa="id"):
    """Sheet uji_statistik.xlsx dengan kolom dikembalikan ke kunci internal (KOL)."""
    balik = {teks(k, bahasa): k for ks in KOL.values() for k in ks}
    return pd.read_excel(path, sheet).rename(columns=balik)


def nama_var(form, v, bahasa):
    return NAMA[v][bahasa == "en"] if v in NAMA else label_tanya(form, v, bahasa).rstrip(".")


def variabel(rt, cek, form):
    """Satu baris per responden final: kolom pengelompokan dan semua variabel numerik yang ada."""
    num = [q for q, i in form["tanya"].items() if i["tipe"] in ("integer", "decimal") and not i["repeat"] and q in rt]
    d = rt[[c for c in ("_id", *GRUP) if c in rt]].copy()
    for q in num:
        d[q] = pd.to_numeric(rt[q], errors="coerce")
    adapt = [q for q in analysis.pilih_satu(rt, form) if q.startswith("b_adapt_")]
    if adapt:
        d["strategi"] = sum((rt[q] == "ya").astype(int) for q in adapt).where(rt[adapt].notna().any(axis=1))
    d["skor_dampak"] = skor_dampak(rt)
    if "_id" in d and {"_id", "durasi_menit", "kelengkapan"} <= set(cek.columns):
        c = cek[cek["status"] == "final"] if "status" in cek else cek
        d = d.merge(c[["_id", "durasi_menit", "kelengkapan"]].assign(kelengkapan=lambda x: x["kelengkapan"] * 100),
                    on="_id", how="left")
    return d


def _vars(d):
    return [c for c in d.columns if c not in GRUP and c != "_id" and d[c].notna().sum() >= MIN_G]


def _diskrit(x):
    return bool((x == x.round()).all() and x.nunique() <= DISKRIT_MAKS)


def _coba(f):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return f()
    except ValueError:
        return None


def _normal(x):
    """Normal bila Shapiro-Wilk p >= 0.05 dan |kemiringan| < 1; kelompok tanpa variasi dianggap tidak normal."""
    if len(x) < MIN_G or len(np.unique(x)) < 3:
        return False
    return bool(stats.shapiro(x).pvalue >= ALFA and abs(stats.skew(x, bias=False)) < 1)


def normalitas(d, form, bahasa):
    """Sheet distribusi: deskriptif, bentuk, tiga uji normalitas, dan putusan per variabel."""
    baris = []
    for v in _vars(d):
        x = d[v].dropna().to_numpy(float)
        n, s = len(x), pd.Series(x)
        r = {"variabel": nama_var(form, v, bahasa), "kode": v, "jenis": teks("diskrit" if _diskrit(s) else "kontinu", bahasa),
             "n": n, "rata": s.mean(), "median": s.median(), "sd": s.std(), "iqr": s.quantile(.75) - s.quantile(.25),
             "min": s.min(), "max": s.max(), "miring": s.skew(), "kurtosis": s.kurt()}
        ok = s.nunique() >= 3
        if ok:
            sw = stats.shapiro(x)
            r.update(w=sw.statistic, p_sw=sw.pvalue)
        if ok and n >= 8:
            r["p_k2"] = stats.normaltest(x).pvalue
            r["ad"] = stats.anderson(x, dist="norm", method="interpolate").statistic
            r["ad_krit"] = 0.752 / (1 + 0.75 / n + 2.25 / n ** 2)  # nilai kritis 5%, rata-rata dan SD ditaksir (Stephens)
        r["putusan"] = teks("tak_uji" if not ok else "normal" if _normal(x) else "tidak_normal", bahasa)
        r["catatan"] = teks("cat_diskrit", bahasa) if _diskrit(s) else ""
        baris.append(r)
    return pd.DataFrame(baris, columns=KOL["distribusi"])


def _label_kel(form, g, k, bahasa):
    return f"Track {k}" if g == "track" else label_pilihan(form, g, k, bahasa) if g == "d_jenis_kelamin" else str(k)


def _urut(g, ks):
    return [k for k in URUT_KAB if k in ks] + sorted(set(ks) - set(URUT_KAB)) if g == "kabupaten" else sorted(ks)


def _banding(arr, label, bahasa):
    """Semua uji untuk satu variabel x pengelompokan; arr = nilai per kelompok (n >= MIN_G), label searah."""
    k, n = len(arr), sum(map(len, arr))
    r = {"k": k, "n": n, "p_lev": (_coba(lambda: stats.levene(*arr).pvalue))}
    kw = _coba(lambda: stats.kruskal(*arr))
    if kw:
        r["eps2"] = kw.statistic * (n + 1) / (n * n - 1)
    rank = np.split(stats.rankdata(np.concatenate(arr)), np.cumsum([len(a) for a in arr])[:-1])
    m = [x.mean() for x in rank]
    r["tinggi"], r["rendah"] = label[int(np.argmax(m))], label[int(np.argmin(m))]
    normal = all(_normal(a) for a in arr)
    if k == 2:
        a, b = arr
        mw = _coba(lambda: stats.mannwhitneyu(a, b, alternative="two-sided"))
        if mw:
            r.update(u=mw.statistic, p_mw=mw.pvalue, r_rb=2 * mw.statistic / (len(a) * len(b)) - 1)
        wt = _coba(lambda: stats.ttest_ind(a, b, equal_var=False))
        if wt:
            r.update(t=wt.statistic, p_welch=wt.pvalue)
        sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (n - 2))
        r["d"] = (a.mean() - b.mean()) / sp if sp > 0 else np.nan
        uji, alasan, p = ("u_welch", "a_dua_normal", r.get("p_welch")) if normal else ("u_mw", "a_tak_normal", r.get("p_mw"))
    else:
        if kw:
            r.update(h=kw.statistic, p_kw=kw.pvalue)
        an = _coba(lambda: stats.f_oneway(*arr))
        if an:
            r.update(f=an.statistic, p_anova=an.pvalue)
        if normal and r["p_lev"] is not None and r["p_lev"] >= ALFA:
            uji, alasan, p = "u_anova", "a_semua_normal", r.get("p_anova")
        else:
            uji, alasan, p = "u_kw", "a_lain", r.get("p_kw")
    r["uji_utama"] = f"{teks(uji, bahasa)}: {teks(alasan, bahasa)}"
    r["p_utama"] = np.nan if p is None else p
    return r


def _bh(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    if ok.any():
        out[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return out


def uji_beda(d, form, bahasa):
    """(uji_beda, pasca): tiap variabel x pengelompokan, BH atas semua uji utama; pasca bagi yang signifikan dengan k >= 3."""
    baris, bahan = [], []
    for v in _vars(d):
        for g in [g for g in GRUP if g in d]:
            x = d[[v, g]].dropna()
            ks = _urut(g, [k for k, s in x.groupby(g) if len(s) >= MIN_G])
            if len(ks) < 2:
                continue
            arr = [x.loc[x[g] == k, v].to_numpy(float) for k in ks]
            label = [_label_kel(form, g, k, bahasa) for k in ks]
            r = _banding(arr, label, bahasa)
            r.update(variabel=nama_var(form, v, bahasa), kode=v, pengelompokan=T_SILANG[bahasa]["pot_pendek"][g],
                     kelompok="; ".join(f"{b} ({len(a)})" for b, a in zip(label, arr)))
            baris.append(r)
            bahan.append((arr, label))
    df = pd.DataFrame(baris, columns=KOL["uji_beda"])
    df["p_bh"] = _bh(df["p_utama"])
    df["signifikan"] = np.where(df["p_bh"] < ALFA, teks("ya", bahasa), teks("tidak", bahasa))
    pasca = []
    for (_, r), (arr, label) in zip(df.iterrows(), bahan):
        if r["k"] < 3 or not r["p_bh"] < ALFA:
            continue
        pr = []
        for i, j in combinations(range(len(arr)), 2):
            mw = _coba(lambda: stats.mannwhitneyu(arr[i], arr[j], alternative="two-sided"))
            pr.append({"variabel": r["variabel"], "pengelompokan": r["pengelompokan"], "kel_a": label[i], "kel_b": label[j],
                       "n_a": len(arr[i]), "n_b": len(arr[j]), "med_a": np.median(arr[i]), "med_b": np.median(arr[j]),
                       "u": mw.statistic if mw else np.nan, "p_mw": mw.pvalue if mw else np.nan,
                       "r_rb": 2 * mw.statistic / (len(arr[i]) * len(arr[j])) - 1 if mw else np.nan})
        p = pd.DataFrame(pr)
        p["p_bh"] = _bh(p["p_mw"])
        pasca.append(p)
    pasca = pd.concat(pasca, ignore_index=True) if pasca else pd.DataFrame(columns=KOL["pasca"])
    pasca["signifikan"] = np.where(pasca["p_bh"] < ALFA, teks("ya", bahasa), teks("tidak", bahasa))
    return df, pasca[KOL["pasca"]]


def kecocokan(cek, form, bahasa):
    """Chi-kuadrat kecocokan responden final terhadap proporsi kuota (kuota_400) menurut track, jenis kelamin, kecamatan."""
    f = cek[cek["status"] == "final"] if "status" in cek else cek
    kuota = periksa.kuota_sel()
    baris = []
    for dim, kol, nama in (("d_track", "track", None), ("d_jk", "jenis_kelamin", "d_jenis_kelamin"), ("d_kec", "kecamatan", None)):
        if kol not in f:
            continue
        target = kuota.groupby(kol, sort=False)["kuota_400"].sum()
        obs = f[kol].value_counts().reindex(target.index, fill_value=0)
        if obs.sum() == 0 or len(target) < 2:
            continue
        harap = target / target.sum() * obs.sum()
        chi, p = stats.chisquare(obs, harap)
        for k in target.index:
            baris.append({"dimensi": teks(dim, bahasa), "kategori": _label_kel(form, nama or kol, k, bahasa),
                          "kuota": int(target[k]), "amatan": int(obs[k]), "persen_kuota": target[k] / target.sum() * 100,
                          "persen_amatan": obs[k] / obs.sum() * 100, "harapan": harap[k],
                          "residu": (obs[k] - harap[k]) / np.sqrt(harap[k]), "chi2": chi, "df": len(target) - 1, "p_chi": p})
    return pd.DataFrame(baris, columns=KOL["kecocokan_sampel"])


def nonrespons(rt, form, bahasa):
    """Nonrespons item per bagian kuesioner, dari responden yang menjawab minimal satu item di bagian itu.

    Item dengan syarat tampil (kolom relevant di form) tidak dihitung, karena kosongnya sah.
    shortcut: syarat tampil bagian tidak dibaca, hanya "ada yang menjawab"; upgrade bila bagian punya sub-alur.
    """
    t = form["tanya"]
    f = pd.read_excel(FORM, "survey").dropna(subset=["type"])
    bersyarat = set(f.loc[f["relevant"].notna(), "name"])
    qs = [q for q, i in t.items() if q in rt and q not in bersyarat and not i["repeat"]
          and i["tipe"] in ("select_one", "select_multiple", "integer", "decimal")]
    ada = periksa._isi(rt[qs])
    baris = []
    for g in dict.fromkeys(t[q]["grup"] for q in qs):
        gq = [q for q in qs if t[q]["grup"] == g]
        jawab = ada[gq].any(axis=1)
        if not jawab.any():
            continue
        nr = (1 - ada.loc[jawab, gq].mean()) * 100
        baris.append({"bagian": g.removeprefix("grp_").replace("_", " ").capitalize(), "n_resp": int(jawab.sum()),
                      "n_item": len(gq), "nr_rata": nr.mean(), "nr_maks": nr.max(),
                      "item_maks": textwrap.shorten(nama_var(form, nr.idxmax(), bahasa), 70, placeholder="...")})
    df = pd.DataFrame(baris, columns=KOL["nonrespons"])
    if len(df):
        w = df["n_item"]
        df.loc[len(df)] = {"bagian": teks("semua", bahasa), "n_resp": len(rt), "n_item": w.sum(),
                           "nr_rata": (df["nr_rata"] * w).sum() / w.sum(), "nr_maks": df["nr_maks"].max(),
                           "item_maks": df.loc[df["nr_maks"].idxmax(), "item_maks"]}
    return df


def _margin(n, N, deff=1.0):
    """Margin of error (persen) e = sqrt(DEFF/n - 1/N), rumus desain sampel; DEFF 1 tanpa bobot. NaN bila n <= 0."""
    return np.sqrt(max(deff / n - 1 / N, 0)) * 100 if n > 0 else np.nan


def _deff_bobot(n_lok):
    """DEFF Kish dari bobot populasi N_k / n_k per lokasi: n x jumlah(N_k^2 / n_k) / (jumlah N_k)^2; 1 untuk satu lokasi.

    Sama dengan v7: Bontoa 200, Biringkanaya 115, Tallo 105 memberi DEFF 1.65 dan margin gabungan 6.27%.
    """
    n_lok = pd.Series(n_lok, dtype=float)
    n_lok = n_lok[n_lok > 0]
    if len(n_lok) < 2:
        return 1.0
    N = n_lok.index.map(POP).to_numpy(float)
    return float(n_lok.sum() * (N ** 2 / n_lok.to_numpy()).sum() / N.sum() ** 2)


def margin_error(cek, bahasa):
    """Margin of error capaian per tingkat (gabungan, lokasi, kabupaten/kota) terhadap target, pada kuota penuh, dan dengan DEFF."""
    f = cek[cek["status"] == "final"] if "status" in cek else cek
    kuota = periksa.kuota_sel()
    if not {"kecamatan", "desa_baku"} <= set(f.columns):
        return pd.DataFrame(columns=KOL["margin_error"])
    per = kuota.groupby("kecamatan", sort=False).agg(kab=("kabupaten", "first"), k420=("kuota_420", "sum"), k400=("kuota_400", "sum"))
    tingkat = [("gabungan", teks("gabungan", bahasa), "gabungan", list(per.index))]
    tingkat += [(k, k, "lokasi", [k]) for k in per.index]
    tingkat += [(k, k, "kab", list(per.index[per["kab"] == k])) for k in dict.fromkeys(per["kab"])]
    baris = []
    for kunci, nama, jenis, kec in tingkat:
        N, ada = POPULASI[kunci], f[f["kecamatan"].isin(kec)]
        n, desa = len(ada), ada["desa_baku"].nunique()
        # bobot populasi antar lokasi (v7): angka gabungan dan Kota Makassar (dua lokasi) dihitung dengan DEFF Kish
        dw = _deff_bobot(ada["kecamatan"].value_counts())
        m = n / desa if desa else np.nan
        deff = 1 + (m - 1) * ICC if desa else np.nan
        n_eff = n / (deff * dw) if desa else np.nan
        t, e, e_eff = TARGET_MARGIN[jenis], _margin(n, N, dw), _margin(n_eff, N) if desa else np.nan
        baris.append({"tingkat": nama, "jenis_tingkat": teks(jenis, bahasa), "populasi": N, "target": t, "n_final": n,
                      "margin_final": e, "memenuhi": teks("ya" if e <= t else "tidak", bahasa),
                      "n_perlu": int(np.ceil(dw / ((t / 100) ** 2 + 1 / N))), "n_kuota": int(per.loc[kec, "k420"].sum()),
                      "margin_kuota": _margin(per.loc[kec, "k420"].sum(), N, _deff_bobot(per.loc[kec, "k420"])),
                      "n_target": int(per.loc[kec, "k400"].sum()),
                      "margin_target": _margin(per.loc[kec, "k400"].sum(), N, _deff_bobot(per.loc[kec, "k400"])),
                      "deff_bobot": dw, "m_desa": m, "deff": deff, "n_eff": n_eff,
                      "margin_eff": e_eff, "memenuhi_eff": teks("ya" if e_eff <= t else "tidak", bahasa)})
    return pd.DataFrame(baris, columns=KOL["margin_error"])


# ---------- gambar ----------

def _tampil(x, diskrit):
    """(nilai yang digambar, jumlah dibuang): variabel kontinu dengan ekor ekstrem dipotong di persentil 99."""
    q1, q3, p99 = np.percentile(x, [25, 75, 99])
    if not diskrit and x.max() > q3 + 5 * (q3 - q1) and x.max() > p99:
        return x[x <= p99], int((x > p99).sum())
    return x, 0


def _fmt(bahasa):
    sep = "." if bahasa == "id" else ","
    return FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", sep) if abs(v) >= 10000 else f"{v:g}")


def _panel(ax, d, v, form, bahasa, qq):
    x = d[v].dropna().to_numpy(float)
    s = pd.Series(x)
    diskrit = _diskrit(s)
    xc, dibuang = _tampil(x, diskrit)
    ok = s.nunique() >= 3
    putusan = teks("tak_uji" if not ok else "normal" if _normal(x) else "tidak_normal", bahasa)
    if qq:
        (osm, osr), (a, b, _) = stats.probplot(xc, dist="norm")
        ax.scatter(osm, osr, s=9, color=KATEGORI[0], alpha=0.7, linewidths=0, zorder=3)
        ax.plot(osm[[0, -1]], b + a * osm[[0, -1]], color=KATEGORI[1], lw=1.6, zorder=4)
        ax.set_ylim(osr.min() - 0.06 * np.ptp(osr), osr.max() + 0.06 * np.ptp(osr))
    else:
        bins = np.arange(xc.min() - 0.5, xc.max() + 1.5) if diskrit and np.ptp(xc) <= 40 else np.histogram_bin_edges(xc, "auto")
        bins = bins if 6 <= len(bins) - 1 <= 30 else np.linspace(xc.min(), xc.max() + 1e-9, min(max(len(bins) - 1, 6), 30) + 1)
        ax.hist(xc, bins=bins, color=KATEGORI[0], edgecolor=LATAR, linewidth=0.8, zorder=2)
        if x.std() > 0:
            g = np.linspace(bins[0], bins[-1], 200)
            ax.plot(g, len(xc) * (bins[1] - bins[0]) * stats.norm.pdf(g, x.mean(), x.std(ddof=1)), color=KATEGORI[1], lw=1.8,
                    zorder=3)
        ax.set_xlim(bins[0], bins[-1])
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=diskrit))
    (ax.yaxis if qq else ax.xaxis).set_major_formatter(_fmt(bahasa))
    ax.set_title("\n".join(textwrap.wrap(nama_var(form, v, bahasa), 34)), fontsize=10, pad=18)
    ax.text(0, 1.02, teks("g_info", bahasa).format(n=len(x), s=round(s.skew(), 1) + 0.0, v=putusan), transform=ax.transAxes,
            fontsize=8, color=TINTA2, va="bottom")
    if dibuang:
        ax.text(0.02 if qq else 0.98, 0.96, teks("g_dipotong", bahasa).format(k=dibuang), transform=ax.transAxes, fontsize=8,
                color=TINTA2, ha="left" if qq else "right", va="top")
    ax.set_axisbelow(True)
    ax.grid(axis="x", visible=False)


def _potong(n):
    m = -(-n // MAKS_PANEL)
    per = -(-n // m)
    return [(i, min(i + per, n)) for i in range(0, n, per)]


def gambar_sebaran(d, form, bahasa, folder, qq, catatan=None):
    """Small multiple histogram (qq=False) atau plot Q-Q (qq=True); lebih dari 9 variabel dibagi ke beberapa gambar."""
    vs = _vars(d)
    hasil, bagian = [], _potong(len(vs)) if vs else []
    for i, (a, b) in enumerate(bagian, 1):
        sub = vs[a:b]
        kol = min(3, len(sub))
        baris = -(-len(sub) // kol)
        fig, axs = plt.subplots(baris, kol, figsize=(4.0 * kol, 3.4 * baris + 0.6), squeeze=False)
        for ax, v in zip(axs.ravel(), sub):
            _panel(ax, d, v, form, bahasa, qq)
        for ax in axs.ravel()[len(sub):]:
            ax.set_visible(False)
        for r in range(baris):
            for c in range(kol):
                ax = axs[r, c]
                if not ax.get_visible():
                    continue
                if c == 0:
                    ax.set_ylabel(teks("g_amati" if qq else "g_jumlah", bahasa), fontsize=9)
                if qq and (r == baris - 1 or not axs[r + 1, c].get_visible()):
                    ax.set_xlabel(teks("g_teori", bahasa), fontsize=9)
        judul = teks("g_judul_qq" if qq else "g_judul_dist", bahasa).format(n=len(d), i=i, m=len(bagian))
        handles = [Line2D([], [], marker="o", ls="", color=KATEGORI[0], label=teks("g_amati", bahasa)),
                   Line2D([], [], color=KATEGORI[1], lw=1.6, label="Q-Q")] if qq else \
            [Patch(fc=KATEGORI[0], label=teks("g_hist", bahasa)), Line2D([], [], color=KATEGORI[1], lw=1.8, label=teks("g_normal", bahasa))]
        _bingkai(fig, judul, teks("g_cat_qq" if qq else "g_cat_dist", bahasa), handles)
        hasil.append(simpan(fig, Path(folder) / f"{'qq' if qq else 'distribusi'}{'' if i == 1 else f'_{i}'}.png", catatan))
    return hasil


def gambar_beda(df, n_resp, bahasa, folder, catatan=None):
    """Peta panas variabel x pengelompokan: epsilon kuadrat, bintang untuk p BH < 0.05 dan < 0.01."""
    if df.empty:
        return []
    vs = list(dict.fromkeys(df["kode"]))
    gs = list(dict.fromkeys(df["pengelompokan"]))
    nama = dict(zip(df["kode"], df["variabel"]))
    e = np.full((len(vs), len(gs)), np.nan)
    bh = np.full_like(e, np.nan)
    for _, r in df.iterrows():
        e[vs.index(r["kode"]), gs.index(r["pengelompokan"])] = r["eps2"]
        bh[vs.index(r["kode"]), gs.index(r["pengelompokan"])] = r["p_bh"]
    vmax = max(0.15, np.nanmax(e)) if np.isfinite(e).any() else 0.15
    fig, ax = plt.subplots(figsize=(1.9 * len(gs) + 4.6, 0.46 * len(vs) + 1.6))
    im = ax.pcolormesh(np.ma.masked_invalid(e), cmap=SEKUENSIAL, vmin=0, vmax=vmax, edgecolors=LATAR, linewidth=2)
    ax.set_facecolor(GRID)
    for i in range(len(vs)):
        for j in range(len(gs)):
            if np.isnan(e[i, j]):
                ax.text(j + 0.5, i + 0.5, "-", ha="center", va="center", color=SUMBU, fontsize=9)
                continue
            bintang = "**" if bh[i, j] < 0.01 else "*" if bh[i, j] < ALFA else ""
            ax.text(j + 0.5, i + 0.5, f"{e[i, j]:.2f}{bintang}", ha="center", va="center", fontsize=9,
                    color=tinta_di_atas(SEKUENSIAL(e[i, j] / vmax)))
    ax.set_xticks(np.arange(len(gs)) + 0.5, ["\n".join(textwrap.wrap(g, 14)) for g in gs])
    ax.set_yticks(np.arange(len(vs)) + 0.5, [nama[v] for v in vs])
    ax.invert_yaxis()
    ax.xaxis.tick_top()
    ax.grid(False)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02, label=teks("g_bar", bahasa))
    _bingkai(fig, teks("g_judul_beda", bahasa).format(n=n_resp),
             teks("g_cat_beda", bahasa).format(m=int(df["p_utama"].notna().sum()), g=MIN_G), None)
    return [simpan(fig, Path(folder) / "uji_beda.png", catatan)]


def gambar_margin(me, bahasa, folder, catatan=None):
    """Titik horizontal margin capaian per tingkat dengan garis target; titik berongga = kuota penuh, belah ketupat = dengan DEFF."""
    if me.empty:
        return []
    y = np.array([0, 1.6, 2.6, 3.6, 5.2, 6.2, 7.2])[:len(me)]
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(me) + 2.6))
    for jenis, (a, b) in {j: (y[g.index.min()] - 0.45, y[g.index.max()] + 0.45) for j, g in me.groupby("jenis_tingkat")}.items():
        t = me.loc[me["jenis_tingkat"] == jenis, "target"].iloc[0]
        ax.plot([t, t], [a, b], color=SUMBU, lw=1.2, ls=(0, (4, 3)), zorder=1)
    for t, a in me.groupby("target")["jenis_tingkat"].apply(lambda s: s.index.min()).items():
        ax.text(t + 0.15, y[a] - 0.5, teks("g_target", bahasa).format(t=t), fontsize=8.5, color=TINTA2, va="center")
    ax.scatter(me["margin_kuota"], y, s=60, facecolors=LATAR, edgecolors=SUMBU, linewidths=1.4, zorder=3)
    ax.scatter(me["margin_eff"], y, s=55, marker="D", color=KATEGORI[1], zorder=4)
    ax.scatter(me["margin_final"], y, s=85, color=KATEGORI[0], zorder=5)
    for yi, e, t in zip(y, me["margin_final"], me["target"]):
        ax.text(e, yi + 0.27, f"{e:.1f}%", ha="center", va="top", fontsize=9, color=TINTA, fontweight="bold", zorder=6,
                bbox={"fc": LATAR, "ec": "none", "pad": 1})
    ax.set_yticks(y, [f"{r.tingkat}\nn = {r.n_final}" for r in me.itertuples()])
    ax.invert_yaxis()
    ax.set_xlim(0, max(np.nanmax(me[["margin_final", "margin_eff", "margin_kuota"]].to_numpy()), 10) * 1.12)
    ax.set_xlabel(teks("g_margin", bahasa))
    ax.set_axisbelow(True)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    handles = [Line2D([], [], marker="o", ls="", color=KATEGORI[0], ms=8, label=teks("g_cap", bahasa)),
               Line2D([], [], marker="D", ls="", color=KATEGORI[1], ms=7, label=teks("g_deff", bahasa)),
               Line2D([], [], marker="o", ls="", mfc=LATAR, mec=SUMBU, mew=1.4, ms=8, label=teks("g_kuota", bahasa))]
    _bingkai(fig, teks("g_judul_margin", bahasa).format(n=int(me["n_final"].iloc[0])),
             teks("g_cat_margin", bahasa).format(icc=ICC), handles)
    return [simpan(fig, Path(folder) / "margin_error.png", catatan)]


def _format(path):
    """Statistik uji dan ukuran efek ditampilkan 3 desimal (tulis_excel hanya 1 desimal untuk kolom selain p)."""
    wb = load_workbook(path)
    for bahasa in ("id", "en"):
        pakai = {teks(k, bahasa) for k in TIGA_DESIMAL}
        for ws in wb:
            for kol in ws.iter_cols(min_row=1):
                if kol[0].value in pakai:
                    for c in kol[1:]:
                        c.number_format = "0.000"
    wb.save(path)


def semua(rt, cek, form, bahasa, folder, catatan=None):
    """Tulis uji_statistik.xlsx dan PNG (distribusi, qq, uji_beda) ke folder; kembalikan daftar path."""
    folder = Path(folder)
    d = variabel(rt, cek, form)
    beda, pasca = uji_beda(d, form, bahasa)
    me = margin_error(cek, bahasa)
    tabel = {"distribusi": normalitas(d, form, bahasa), "uji_beda": beda, "pasca": pasca,
             "kecocokan_sampel": kecocokan(cek, form, bahasa), "margin_error": me, "nonrespons": nonrespons(rt, form, bahasa)}
    tabel = {k: v.rename(columns={c: teks(c, bahasa) for c in KOL[k]}) for k, v in tabel.items()}
    xlsx = tulis_excel(tabel, folder / "uji_statistik.xlsx")
    _format(xlsx)
    return [xlsx, *gambar_sebaran(d, form, bahasa, folder, False, catatan), *gambar_sebaran(d, form, bahasa, folder, True, catatan),
            *gambar_beda(beda, len(d), bahasa, folder, catatan), *gambar_margin(me, bahasa, folder, catatan)]
