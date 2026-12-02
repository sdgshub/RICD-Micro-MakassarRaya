"""Grafik lanjutan multivariat: radar, PCA, MCA, mosaik, Likert divergen, ridgeline, violin, koordinat paralel,
slope, Lorenz, treemap, dan chord. Satu fungsi satu PNG; data terlalu sedikit menghasilkan None. Tanpa data pribadi."""
import textwrap
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch, Rectangle, Wedge
from matplotlib.path import Path as Jalur
from matplotlib.ticker import FuncFormatter
from scipy.stats import chi2_contingency, gaussian_kde

from .config import INDIKATOR_UTAMA, POSITIF
from .form import TEKS, label_pilihan, label_tanya, urutan
from .gaya import GRID, KATEGORI, LATAR, NETRAL, SUMBU, TINTA, TINTA2, plt, simpan, tinta_di_atas
from .lanjutan_grafik import MIN_RT, _adaptasi, _bungkus, _label_geser, _satuan, _tolak
from .sintesis import ADAPTASI, KECIL, MIN_DESA, MIN_N, MIN_SEL, _TEMA_EN, _desa, _ind, _kab_urut, _matriks, _nama_kab

MIN_PCA = 3    # jawaban minimum per desa agar persen satu indikator dihitung
MIN_KAT = 5    # responden minimum per kategori MCA
TOP_RADAR = 8
TOP_CHORD = 12
TOP_TEMA = 8
KOTAK = dict(boxstyle="round,pad=0.12", fc=LATAR, ec="none", alpha=0.8)  # label tetap terbaca di atas garis dan panah
# jawaban ordinal: (indeks jawaban netral, arah). arah -1: jawaban setelah netral berada di kiri (lebih buruk), +1: di kanan
LIKERT = {"b_pendapatan_rt": (0, -1), "b_hasil_panen_hilang": (0, -1), "b_bantuan_cukup": (1, 1)}
TIPE = ("pindah", "pergi", "ingin", "tidak")
RESIDU = (-4, -2, 2, 4)

_T = {
    "id": {
        "kecil": "n kecil", "ya": "ya", "tidak": "tidak", "rp": "Rp",
        "radar_kab": "Profil {k} indikator utama menurut kabupaten/kota\nPersen rumah tangga positif pada tiap indikator, n = {n} rumah tangga",
        "radar_trk": "Profil {k} indikator utama menurut track sampel\nPersen rumah tangga positif pada tiap indikator, n = {n} rumah tangga",
        "radar_ad": "Praktik adaptasi menurut kabupaten/kota\nPersen rumah tangga terdampak yang memakai praktik, {k} praktik terbanyak, n = {n} rumah tangga",
        "grup": {"air": "air", "pangan": "pangan", "pendapatan": "pendapatan"},
        "pca": "PCA desa pada persen positif {k} indikator\n{d} desa, n = {n} responden; lingkaran kosong = desa dengan n < " + str(KECIL),
        "pc": "PC{i} ({v:.1f}% ragam)", "muatan": "Muatan indikator (panah)", "desa_kecil": "Desa dengan n < " + str(KECIL),
        "mca": "MCA {q} indikator biner, rumah tangga terdampak\nn = {n} rumah tangga yang menjawab semua indikator",
        "dim": "Dimensi {i} ({v:.1f}% inersia)", "kat_aktif": "Kategori indikator (aktif)",
        "kat_kab": "Kabupaten/kota (tambahan)", "kat_trk": "Track sampel (tambahan)",
        "tipe": {"pindah": "Seluruh RT pernah pindah", "pergi": "Ada anggota pergi", "ingin": "Ingin pindah, belum pindah",
                 "tidak": "Tidak ada mobilitas"},
        "mos": "Mosaik kabupaten/kota menurut tipe mobilitas rumah tangga\nn = {n} rumah tangga; lebar = porsi rumah tangga, tinggi = porsi dalam wilayah",
        "mos_y": "Porsi dalam kabupaten/kota (%)",
        "residu": ["Residu baku < -4", "-4 sampai -2", "-2 sampai 2 (selisih kecil)", "2 sampai 4", "> 4"],
        "harap": "Frekuensi harapan < 5",
        "lik": "Jawaban ordinal menurut kabupaten/kota, batang dipusatkan pada jawaban netral\nn = {n} rumah tangga yang menjawab",
        "lik_x": "Persen responden yang menjawab (%)",
        "usia": "Usia responden (tahun)", "lama": "Lama tinggal di desa (tahun)", "median": "Median",
        "ridge": "Sebaran usia dan lama tinggal menurut kabupaten/kota\nn = {n} responden",
        "violin": "Biaya air per bulan menurut kabupaten/kota dan track (skala log)\nn = {n} rumah tangga dengan biaya air di atas nol",
        "biaya": "Biaya air per bulan (Rp, skala log)",
        "lorenz": "Kurva Lorenz pengeluaran air per bulan menurut kabupaten/kota\nn = {n} rumah tangga dengan biaya air terisi",
        "lor_x": "Kumulatif rumah tangga (%)", "lor_y": "Kumulatif pengeluaran air (%)", "setara": "Pemerataan sempurna",
        "lor_leg": "{k} (Gini = {g:.2f}, n = {n}{kecil})",
        "par": "Koordinat paralel {d} desa pada {k} indikator\nn = {n} responden; garis tipis = desa, garis tebal = rata-rata desa dalam wilayah",
        "par_y": "Persen positif (%)", "garis_desa": "Desa", "garis_kab": "{k} ({d} desa)",
        "slope": "Track A dan Track B pada indikator utama\nPersen rumah tangga positif, n = {a} (Track A), n = {b} (Track B)",
        "lebih": "Lebih tinggi di Track {x}", "mirip": "Selisih kurang dari 2 poin",
        "tree": "Treemap tema dan kode KII/FGD\nn = {n} penerapan kode pada {s} sesi; luas = jumlah penerapan kode",
        "lain": "Tema lain",
        "chord": "Ko-okurensi {k} kode teratas\nn = {n} segmen yang memuat paling sedikit dua kode ini; lebar pita = jumlah segmen bersama;\n"
                 "berwarna = {m} pasangan terkuat, abu-abu = pasangan lain",
    },
    "en": {
        "kecil": "small n", "ya": "yes", "tidak": "no", "rp": "IDR",
        "radar_kab": "Profile of {k} main indicators by regency/city\nPercent of households positive on each indicator, n = {n} households",
        "radar_trk": "Profile of {k} main indicators by sample track\nPercent of households positive on each indicator, n = {n} households",
        "radar_ad": "Coping practices by regency/city\nPercent of affected households using the practice, top {k} practices, n = {n} households",
        "grup": {"air": "water", "pangan": "food", "pendapatan": "income"},
        "pca": "PCA of villages on percent positive of {k} indicators\n{d} villages, n = {n} respondents; hollow circle = village with n < " + str(KECIL),
        "pc": "PC{i} ({v:.1f}% variance)", "muatan": "Indicator loadings (arrows)", "desa_kecil": "Village with n < " + str(KECIL),
        "mca": "MCA of {q} binary indicators, affected households\nn = {n} households answering every indicator",
        "dim": "Dimension {i} ({v:.1f}% inertia)", "kat_aktif": "Indicator categories (active)",
        "kat_kab": "Regency/city (supplementary)", "kat_trk": "Sample track (supplementary)",
        "tipe": {"pindah": "Whole household moved", "pergi": "Member left", "ingin": "Wanted to move, has not",
                 "tidak": "No mobility"},
        "mos": "Mosaic of regency/city by household mobility type\nn = {n} households; width = share of households, height = share within area",
        "mos_y": "Share within regency/city (%)",
        "residu": ["Standardised residual < -4", "-4 to -2", "-2 to 2 (small difference)", "2 to 4", "> 4"],
        "harap": "Expected count < 5",
        "lik": "Ordinal answers by regency/city, bars centred on the neutral answer\nn = {n} households answering",
        "lik_x": "Percent of respondents answering (%)",
        "usia": "Respondent age (years)", "lama": "Years living in the village", "median": "Median",
        "ridge": "Distribution of age and years in village by regency/city\nn = {n} respondents",
        "violin": "Monthly water cost by regency/city and track (log scale)\nn = {n} households with water cost above zero",
        "biaya": "Monthly water cost (IDR, log scale)",
        "lorenz": "Lorenz curve of monthly water spending by regency/city\nn = {n} households with water cost reported",
        "lor_x": "Cumulative households (%)", "lor_y": "Cumulative water spending (%)", "setara": "Perfect equality",
        "lor_leg": "{k} (Gini = {g:.2f}, n = {n}{kecil})",
        "par": "Parallel coordinates of {d} villages on {k} indicators\nn = {n} respondents; thin line = village, thick line = village mean within area",
        "par_y": "Percent positive (%)", "garis_desa": "Village", "garis_kab": "{k} ({d} villages)",
        "slope": "Track A and Track B on main indicators\nPercent of households positive, n = {a} (Track A), n = {b} (Track B)",
        "lebih": "Higher in Track {x}", "mirip": "Difference under 2 points",
        "tree": "Treemap of KII/FGD themes and codes\nn = {n} code applications in {s} sessions; area = number of code applications",
        "lain": "Other themes",
        "chord": "Co-occurrence of the top {k} codes\nn = {n} segments carrying at least two of these codes; ribbon width = shared segments;\n"
                 "colored = {m} strongest pairs, grey = other pairs",
    },
}


def _kab(rt):
    """Urutan wilayah, nama panjang (dengan kecamatan), dan warna tetap tiap wilayah."""
    urut = _kab_urut(rt["kabupaten"].dropna().unique()) if "kabupaten" in rt else []
    return urut, _nama_kab(rt, urut), dict(zip(urut, KATEGORI))


def _leg(nama, n, t):
    return f"{nama} (n = {n}{', ' + t['kecil'] if n < KECIL else ''})"


def _campur(warna, a):
    """Warna dicampur putih; a = bobot warna asli."""
    return tuple(a * c + 1 - a for c in to_rgb(warna))


TERKUAT = 15  # pita berwarna; sisanya abu-abu supaya pola utama terbaca
PALET12 = [*KATEGORI, *(_campur(w, 0.55) for w in KATEGORI[:4])]  # satu warna tiap kode di chord


def _espasi(y, gap):
    """Geser nilai y seperlunya agar semua berjarak minimal gap, sedekat mungkin dengan nilai asal."""
    y = np.asarray(y, float)
    o = np.argsort(y)
    z = y[o].copy()
    for _ in range(300):
        sel = np.diff(z) - gap
        if (sel >= -1e-9).all():
            break
        for i in np.where(sel < 0)[0]:
            z[i] -= -sel[i] / 2
            z[i + 1] += -sel[i] / 2
    out = np.empty_like(z)
    out[o] = z
    return out


def _gap(fig, ax, rentang, pt=11):
    """Jarak antarbaris label (satuan data) untuk teks setinggi pt titik."""
    return rentang * pt / 72 / (ax.get_position().height * fig.get_figheight())


# ---------- 1-2. radar ----------

def indikator(rt, kunci, urut, maks=TOP_RADAR):
    """(persen positif, jumlah jawaban) indikator utama x kelompok; hanya indikator yang terjawab di semua kelompok."""
    qs = [q for q in INDIKATOR_UTAMA if q in rt]
    if not qs or len(urut) < 2:
        return None
    p, n = _matriks(rt, kunci, qs, urut)
    ok = p.notna().all(axis=1) & (p.max(axis=1) >= 5)
    p, n = p[ok].head(maks), n[ok].head(maks)
    return (p, n) if len(p) >= 6 else None


def _radar(p, label, nama, warna, judul, path, catatan):
    """Satu poligon tipis per kolom p pada skala 0 sampai 100 yang sama."""
    k = len(p)
    sudut = np.linspace(0, 2 * np.pi, k, endpoint=False)
    s2 = np.r_[sudut, sudut[0]]
    fig = plt.figure(figsize=(8.6, 7.8))
    ax = fig.add_subplot(111, projection="polar")
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_ylim(0, 100)
    ax.set_yticks(range(25, 101, 25), [f"{v}%" for v in range(25, 101, 25)], fontsize=8, color=SUMBU)
    ax.set_xticks(sudut, [_bungkus(x, 22) for x in label], fontsize=9)
    ax.tick_params(axis="x", pad=20)
    ax.spines["polar"].set_color(GRID)
    for g, w in zip(p.columns, warna):
        v = np.r_[p[g].to_numpy(), p[g].iloc[0]]
        ax.fill(s2, v, color=w, alpha=0.1, lw=0)
        ax.plot(s2, v, color=w, lw=1.3, marker="o", ms=3.5, label=nama[g])
    ax.set_title(judul, loc="left", pad=40)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=min(len(p.columns), 2))
    return simpan(fig, path, catatan)


def radar_kabupaten(rt, form, bahasa, folder, catatan=None):
    urut, nama, warna = _kab(rt)
    h = indikator(rt, rt["kabupaten"], urut) if urut else None
    if h is None:
        return None
    p, t, ns = h[0], _T[bahasa], rt["kabupaten"].value_counts()
    return _radar(p, [_ind(form, q, bahasa) for q in p.index], {g: _leg(nama[g], ns[g], t) for g in p.columns},
                  [warna[g] for g in p.columns], t["radar_kab"].format(k=len(p), n=int(ns[urut].sum())),
                  Path(folder) / "radar_kabupaten.png", catatan)


def radar_track(rt, form, bahasa, folder, catatan=None):
    urut = [x for x in ("A", "B") if "track" in rt and (rt["track"] == x).any()]
    h = indikator(rt, rt["track"], urut) if urut else None
    if h is None:
        return None
    p, t, ns = h[0], _T[bahasa], rt["track"].value_counts()
    return _radar(p, [_ind(form, q, bahasa) for q in p.index],
                  {x: _leg(f"{TEKS[bahasa]['track']} {x}", ns[x], t) for x in urut}, KATEGORI[:2],
                  t["radar_trk"].format(k=len(p), n=int(ns[urut].sum())), Path(folder) / "radar_track.png", catatan)


def adaptasi_kabupaten_data(rt, form):
    """Persen rumah tangga terdampak yang memakai praktik (praktik x kabupaten/kota, TOP_RADAR terbanyak) dan jumlah RT."""
    y = _adaptasi(rt, form)
    if len(y) < MIN_RT or "kabupaten" not in rt:
        return None
    kab = rt.loc[y.index, "kabupaten"]
    urut = [k for k in _kab_urut(kab.dropna().unique()) if (kab == k).sum() >= MIN_SEL]
    top = y.mean().sort_values(ascending=False, kind="stable").index[:TOP_RADAR]
    if len(urut) < 2 or len(top) < 6:
        return None
    return pd.DataFrame({k: y.loc[kab == k, top].mean() * 100 for k in urut}), kab.value_counts()[urut]


def radar_adaptasi(rt, form, bahasa, folder, catatan=None):
    h = adaptasi_kabupaten_data(rt, form)
    if h is None:
        return None
    p, ns = h
    t, (_, nama, warna) = _T[bahasa], _kab(rt)
    grup = lambda q: next(t["grup"][g] for g, qs in ADAPTASI.items() if q in qs)  # noqa: E731
    label = [f"{textwrap.shorten(label_tanya(form, q, bahasa).rstrip('.'), 44, placeholder='...')} [{grup(q)}]" for q in p.index]
    return _radar(p, label, {g: _leg(nama[g], ns[g], t) for g in p.columns}, [warna[g] for g in p.columns],
                  t["radar_ad"].format(k=len(p), n=int(ns.sum())), Path(folder) / "radar_adaptasi.png", catatan)


# ---------- 3. PCA desa ----------

def matriks_desa(rt):
    """(persen positif desa x indikator, jumlah responden desa, kabupaten desa); desa dengan responden < MIN_DESA dibuang,
    persen kosong bila jawaban < MIN_PCA, indikator dengan desa terisi < 80% atau tanpa ragam dibuang."""
    if "kabupaten" not in rt or "a_desa" not in rt:
        return None
    desa = _desa(rt)
    n = desa.value_counts()
    ada = list(n[n >= MIN_DESA].index)
    qs = [q for q in INDIKATOR_UTAMA if q in rt]

    def persen(d, q):
        s = rt.loc[desa == d, q].dropna()
        return 100 * s.isin(POSITIF.get(q, {"ya"})).mean() if len(s) >= MIN_PCA else np.nan

    X = pd.DataFrame({q: {d: persen(d, q) for d in ada} for q in qs}, index=ada)
    X = X.loc[:, (X.notna().mean() >= 0.8) & (X.std() > 0)] if len(ada) else X
    if len(ada) < 5 or X.shape[1] < 3:
        return None
    kab = rt.groupby(desa)["kabupaten"].agg(lambda s: s.mode().iloc[0])
    return X, n[ada], kab[ada]


def pca(X):
    """PCA pada nilai yang dibakukan (NaN diisi rata-rata kolom): skor baris, muatan (vektor eigen), persen ragam."""
    X = np.asarray(X, float)
    X = np.where(np.isnan(X), np.nanmean(X, axis=0), X)
    Z = (X - X.mean(0)) / X.std(0)
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    return U * s, Vt.T, 100 * s ** 2 / (s ** 2).sum()


def pca_desa(rt, form, bahasa, folder, catatan=None):
    h = matriks_desa(rt)
    if h is None:
        return None
    X, n, kab = h
    skor, muat, v = pca(X.to_numpy())
    t, (_, _, warna) = _T[bahasa], _kab(rt)
    fig, ax = plt.subplots(figsize=(11, 8.6))
    ax.axhline(0, color=SUMBU, lw=0.6)
    ax.axvline(0, color=SUMBU, lw=0.6)
    ujung = muat[:, :2] * 0.85 * np.abs(skor[:, :2]).max() / np.abs(muat[:, :2]).max()
    for a, b in ujung:
        ax.annotate("", xy=(a, b), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=SUMBU, lw=0.8, alpha=0.6, mutation_scale=9))
    for i, d in enumerate(X.index):
        w = warna[kab[d]]
        ax.scatter(*skor[i, :2], s=80, facecolor=LATAR if n[d] < KECIL else w, edgecolor=w, linewidths=1.8, zorder=3)
    lim = 1.3 * np.abs(np.r_[skor[:, :2], ujung]).max()
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    titik = np.r_[skor[:, :2], ujung]
    lab = _label_geser(ax, titik, [*X.index, *(_ind(form, q, bahasa) for q in X.columns)], fontsize=8.5, ha="center", va="center", bbox=KOTAK)
    for l in lab[len(X):]:
        l.set_color(TINTA2)
        l.set_style("italic")
    _tolak(fig, ax, lab, titik, np.r_[np.full(len(X), 5.5), np.full(X.shape[1], 3.0)] * fig.dpi / 72)
    ax.set_xlabel(t["pc"].format(i=1, v=v[0]))
    ax.set_ylabel(t["pc"].format(i=2, v=v[1]))
    ax.set_title(t["pca"].format(k=X.shape[1], d=len(X), n=int(n.sum())))
    pegang = [Line2D([], [], marker="o", ls="", color=warna[k], ms=8, label=k) for k in warna if (kab == k).any()]
    if (n < KECIL).any():
        pegang.append(Line2D([], [], marker="o", ls="", mfc=LATAR, mec=SUMBU, mew=1.6, ms=8, label=t["desa_kecil"]))
    pegang.append(Line2D([], [], color=SUMBU, lw=1, label=t["muatan"]))
    ax.legend(handles=pegang, loc="upper left", bbox_to_anchor=(1.01, 1))
    return simpan(fig, Path(folder) / "pca_desa.png", catatan)


# ---------- 4. MCA ----------

def data_mca(rt):
    """(matriks indikator Z, kategori tambahan S) rumah tangga terdampak yang menjawab lengkap; indikator biner positif atau
    tidak, kolom Z = (indikator, 1 atau 0). None bila terlalu sedikit."""
    if "q_pernah_terdampak" not in rt:
        return None
    pop = rt[rt["q_pernah_terdampak"] == "ya"]
    qs = [q for q in INDIKATOR_UTAMA if q in pop and q != "q_pernah_terdampak" and pop[q].notna().mean() >= 0.9]
    if not qs or len(pop) < MIN_N:
        return None
    B = pd.DataFrame({q: pop[q].isin(POSITIF.get(q, {"ya"})).astype(int).where(pop[q].notna()) for q in qs}).dropna()
    B = B.loc[:, (B.sum() >= MIN_KAT) & (len(B) - B.sum() >= MIN_KAT)]
    if len(B) < MIN_N or B.shape[1] < 3:
        return None
    Z = pd.concat({q: pd.DataFrame({1: B[q], 0: 1 - B[q]}) for q in B}, axis=1)
    S = pd.concat({v: pd.get_dummies(pop.loc[B.index, v]).astype(int) for v in ("kabupaten", "track") if v in pop}, axis=1)
    return Z, S


def mca(Z, S=None):
    """MCA lewat SVD matriks indikator Z (n x J, tiap peubah satu blok 0/1, jumlah baris tetap): koordinat utama kategori,
    koordinat baris, persen inersia tiap dimensi (J - Q dimensi), dan koordinat kategori tambahan S."""
    Z = np.asarray(Z, float)
    P = Z / Z.sum()
    r, c = P.sum(1), P.sum(0)
    U, s, Vt = np.linalg.svd((P - np.outer(r, c)) / np.sqrt(np.outer(r, c)), full_matrices=False)
    k = int(round(Z.shape[1] - Z.sum(1)[0]))
    U, s, V = U[:, :k], s[:k], Vt[:k].T
    kolom, baris = V / np.sqrt(c)[:, None] * s, U / np.sqrt(r)[:, None] * s
    tambahan = None if S is None else (np.asarray(S, float).T @ baris) / np.asarray(S, float).sum(0)[:, None] / s
    return kolom, baris, 100 * s ** 2 / (s ** 2).sum(), tambahan


def mca_grafik(rt, form, bahasa, folder, catatan=None):
    h = data_mca(rt)
    if h is None:
        return None
    Z, S = h
    kol, _, ine, sup = mca(Z.to_numpy(), S.to_numpy())
    t, (urut, _, _) = _T[bahasa], _kab(rt)
    nama = [f"{_ind(form, q, bahasa)}: {t['ya'] if v else t['tidak']}" for q, v in Z.columns]
    nama_s = [f"{TEKS[bahasa]['track']} {v}" if q == "track" else v for q, v in S.columns]
    kab_s = np.array([q == "kabupaten" for q, _ in S.columns])
    fig, ax = plt.subplots(figsize=(9.6, 7.6))
    ax.axhline(0, color=SUMBU, lw=0.6)
    ax.axvline(0, color=SUMBU, lw=0.6)
    ax.scatter(kol[:, 0], kol[:, 1], s=55, color=KATEGORI[0], zorder=3, label=t["kat_aktif"])
    ax.scatter(sup[kab_s, 0], sup[kab_s, 1], s=75, marker="s", color=KATEGORI[1], zorder=3, label=t["kat_kab"])
    ax.scatter(sup[~kab_s, 0], sup[~kab_s, 1], s=85, marker="D", color=KATEGORI[2], zorder=3, label=t["kat_trk"])
    titik = np.r_[kol[:, :2], sup[:, :2]]
    lim = 1.25 * np.abs(titik).max()
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    lab = _label_geser(ax, titik, [*nama, *nama_s], fontsize=8.5, ha="center", va="center", bbox=KOTAK)
    _tolak(fig, ax, lab, titik, np.full(len(titik), 8.0) * fig.dpi / 72)
    ax.set_xlabel(t["dim"].format(i=1, v=ine[0]))
    ax.set_ylabel(t["dim"].format(i=2, v=ine[1]))
    ax.set_title(t["mca"].format(q=Z.shape[1] // 2, n=len(Z)))
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    return simpan(fig, Path(folder) / "mca.png", catatan)


# ---------- 5. mosaik ----------

def tipe_mobilitas(rt):
    """Tipe mobilitas rumah tangga menurut prioritas: pindah seluruh RT, ada anggota pergi, ingin pindah, tidak ada."""
    ya = lambda q: (rt[q] == "ya") if q in rt else pd.Series(False, index=rt.index)  # noqa: E731
    return pd.Series(np.select([ya("c_pindah_6h"), ya("c_ada_pergi"), ya("c_ingin_pindah")], TIPE[:3], "tidak"), index=rt.index)


def tabel_mosaik(rt):
    """(tabel wilayah x tipe, residu baku Pearson, frekuensi harapan, chi-kuadrat p); None bila kurang dari 2x2."""
    urut = _kab_urut(rt["kabupaten"].dropna().unique()) if "kabupaten" in rt else []
    if len(urut) < 2 or len(rt) < MIN_N:
        return None
    tab = pd.crosstab(rt["kabupaten"], tipe_mobilitas(rt)).reindex(index=urut, columns=list(TIPE)).fillna(0).astype(int)
    tab = tab.loc[:, tab.sum() > 0]
    if tab.shape[1] < 2:
        return None
    harap = np.outer(tab.sum(axis=1), tab.sum(axis=0)) / tab.to_numpy().sum()
    return tab, (tab.to_numpy() - harap) / np.sqrt(harap), harap, chi2_contingency(tab.to_numpy(), correction=False)[1]


def mosaik(rt, form, bahasa, folder, catatan=None):
    h = tabel_mosaik(rt)
    if h is None:
        return None
    tab, res, harap, _ = h
    t, (_, nama, _) = _T[bahasa], _kab(rt)
    warna = [KATEGORI[1], _campur(KATEGORI[1], 0.4), "#eeeeea", _campur(KATEGORI[0], 0.4), KATEGORI[0]]
    N, jarak = tab.to_numpy().sum(), 0.012
    lebar = tab.sum(axis=1).to_numpy() / N * (1 - jarak * (len(tab) - 1))
    fig, ax = plt.subplots(figsize=(10, 6.6))
    x, pusat = 0.0, []
    for i in range(len(tab)):
        y = 0.0
        for j in range(tab.shape[1]):
            tinggi = tab.iat[i, j] / tab.iloc[i].sum()
            r = np.searchsorted(RESIDU, res[i, j], side="right")
            ax.add_patch(Rectangle((x, y), lebar[i], tinggi, fc=warna[r], ec=LATAR, lw=1.5, hatch="///" if harap[i, j] < 5 else None))
            if tinggi >= 0.05 and lebar[i] >= 0.09:
                ax.text(x + lebar[i] / 2, y + tinggi / 2, f"{tinggi * 100:.0f}%" + (f"\nn = {tab.iat[i, j]}" if tinggi >= 0.12 else ""),
                        ha="center", va="center", fontsize=8.5, color=tinta_di_atas(warna[r]))
            y += tinggi
        pusat.append(x + lebar[i] / 2)
        x += lebar[i] + jarak
    x -= jarak
    pot = np.cumsum(tab.iloc[-1].to_numpy() / tab.iloc[-1].sum())
    tengah = pot - tab.iloc[-1].to_numpy() / tab.iloc[-1].sum() / 2
    ax.set_xlim(0, x)
    ax.set_ylim(0, 1)
    ya = _espasi(tengah, _gap(fig, ax, 1.0, 10))
    for j, c in enumerate(tab.columns):
        ax.annotate(_bungkus(t["tipe"][c], 20), xy=(x, tengah[j]), xytext=(x * 1.02, ya[j]), ha="left", va="center", fontsize=9,
                    annotation_clip=False, arrowprops=dict(arrowstyle="-", color=SUMBU, lw=0.5, shrinkA=0, shrinkB=1))
    ax.set_xticks(pusat, [f"{_bungkus(nama[k], 22)}\nn = {tab.loc[k].sum()}" for k in tab.index])
    ax.set_yticks(np.linspace(0, 1, 6), [f"{v}" for v in range(0, 101, 20)])
    ax.set_ylabel(t["mos_y"])
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(t["mos"].format(n=int(N)))
    pegang = [Patch(fc=w, ec=SUMBU, lw=0.5, label=e) for w, e in zip(warna, t["residu"])]
    if (harap < 5).any():
        pegang.append(Patch(fc=LATAR, ec=SUMBU, hatch="///", lw=0.5, label=t["harap"]))
    ax.legend(handles=pegang, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
    return simpan(fig, Path(folder) / "mosaik.png", catatan)


# ---------- 6. Likert divergen ----------

def sisi_likert(levels, netral, arah):
    """(kiri, netral, kanan): jawaban kiri dan kanan berurutan dari terdekat ke terjauh dari titik netral."""
    sebelum, sesudah = levels[:netral][::-1], levels[netral + 1:]
    return (sesudah, levels[netral], sebelum) if arah < 0 else (sebelum, levels[netral], sesudah)


def likert_divergen(rt, form, bahasa, folder, catatan=None):
    urut, nama, _ = _kab(rt)
    panel = []
    for q in LIKERT:
        if q in rt and urut:
            n = {g: int(rt.loc[rt["kabupaten"] == g, q].notna().sum()) for g in urut}
            if any(v >= MIN_SEL for v in n.values()):
                panel.append((q, [g for g in urut if n[g] >= MIN_SEL], n))
    if not panel:
        return None
    t = _T[bahasa]
    fig, axes = plt.subplots(len(panel), 1, figsize=(10, 3.3 * len(panel)))
    batas = 0
    axes_ = np.atleast_1d(axes)
    for ax, (q, grup, n) in zip(axes_, panel):
        kiri, netral, kanan = sisi_likert(urutan(form, q), *LIKERT[q])
        wk = [_campur(KATEGORI[1], a) for a in np.linspace(0.45, 1, max(len(kiri), 1))][:len(kiri)]
        wn = [_campur(KATEGORI[0], a) for a in np.linspace(0.45, 1, max(len(kanan), 1))][:len(kanan)]
        pangsa = {g: rt.loc[rt["kabupaten"] == g, q].value_counts(normalize=True).mul(100) for g in grup}
        for i, g in enumerate(grup):
            s = lambda v: float(pangsa[g].get(v, 0))  # noqa: E731
            ax.barh(i, s(netral), left=-s(netral) / 2, color=NETRAL, height=0.62)
            for arah, lv, wr in ((-1, kiri, wk), (1, kanan, wn)):
                x = arah * s(netral) / 2
                for v, w in zip(lv, wr):
                    ax.barh(i, arah * s(v), left=x, color=w, height=0.62, ec=LATAR, lw=0.6)
                    if s(v) >= 7:
                        ax.text(x + arah * s(v) / 2, i, f"{s(v):.0f}", ha="center", va="center", fontsize=8.5, color=tinta_di_atas(w))
                    x += arah * s(v)
                batas = max(batas, abs(x))
            if s(netral) >= 7:
                ax.text(0, i, f"{s(netral):.0f}", ha="center", va="center", fontsize=8.5, color=TINTA)
        ax.set_yticks(range(len(grup)), [f"{_bungkus(nama[g], 24)}\nn = {n[g]}" + (f" ({t['kecil']})" if n[g] < KECIL else "") for g in grup])
        ax.invert_yaxis()
        ax.axvline(0, color=SUMBU, lw=0.6)
        ax.grid(axis="y", visible=False)
        ax.set_title(_bungkus(label_tanya(form, q, bahasa).rstrip("."), 100), fontsize=10)
        pegang = [(wk[::-1] + [NETRAL] + wn), kiri[::-1] + [netral] + kanan]
        ax.legend(handles=[Patch(fc=w, label=_bungkus(label_pilihan(form, q, v, bahasa), 26)) for w, v in zip(*pegang)],
                  loc="upper center", bbox_to_anchor=(0.5, -0.42 if ax is axes_[-1] else -0.2), ncol=len(pegang[0]), fontsize=8.5, handlelength=1.2)
    for ax in axes_:
        ax.set_xlim(-batas - 3, batas + 3)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):.0f}"))
    axes_[-1].set_xlabel(t["lik_x"])
    fig.suptitle(t["lik"].format(n=int(max(sum(n[g] for g in gr) for _, gr, n in panel))), x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.subplots_adjust(hspace=1.0, top=0.9 if len(panel) > 1 else 0.8)
    return simpan(fig, Path(folder) / "likert_divergen.png", catatan)


# ---------- 7. ridgeline dan violin ----------

def ridgeline(rt, form, bahasa, folder, catatan=None):
    urut, nama, warna = _kab(rt)
    kol = [("d_usia", "usia"), ("d_lama_tinggal", "lama")]
    if not urut or not all(c in rt for c, _ in kol):
        return None
    t = _T[bahasa]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), sharey=True)
    ada = []
    for ax, (c, kunci) in zip(axes, kol):
        d = {g: rt.loc[rt["kabupaten"] == g, c].dropna().to_numpy(float) for g in urut}
        d = {g: v for g, v in d.items() if len(v) >= MIN_SEL and np.ptp(v) > 0}
        if len(d) < 2:
            return None
        x = np.linspace(min(v.min() for v in d.values()), max(v.max() for v in d.values()), 250)
        dens = {g: gaussian_kde(v)(x) for g, v in d.items()}
        skala = 1.35 / max(v.max() for v in dens.values())
        for i, g in enumerate(d):
            dasar = len(d) - 1 - i
            ax.fill_between(x, dasar, dasar + dens[g] * skala, color=warna[g], alpha=0.85, ec=LATAR, lw=1, zorder=2 + i)
            m = np.median(d[g])
            ax.plot([m, m], [dasar, dasar + np.interp(m, x, dens[g]) * skala], color=TINTA, lw=1.2, zorder=3 + i)
        ax.set_yticks(range(len(d)), [f"n = {len(v)}" + (f" ({t['kecil']})" if len(v) < KECIL else "") for v in d.values()][::-1])
        ax.set_xlabel(t[kunci])
        ax.grid(axis="y", visible=False)
        ax.set_ylim(-0.1, len(d) + 0.9)
        ada = list(d)
    pegang = [Patch(fc=warna[g], alpha=0.85, label=nama[g]) for g in urut if g in ada]
    fig.legend(handles=[*pegang, Line2D([], [], color=TINTA, lw=1.2, label=t["median"])], loc="upper left", bbox_to_anchor=(0.01, 0.9), ncol=4)
    n = int(rt.loc[rt["kabupaten"].isin(ada), ["d_usia", "d_lama_tinggal"]].dropna(how="all").shape[0])
    fig.suptitle(t["ridge"].format(n=n), x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.subplots_adjust(top=0.8)
    return simpan(fig, Path(folder) / "ridgeline.png", catatan)


def _rp(v, bahasa):
    s = f"{v:,.0f}"
    return ("Rp " if bahasa == "id" else "IDR ") + (s.replace(",", ".") if bahasa == "id" else s)


def violin(rt, form, bahasa, folder, catatan=None):
    urut, nama, _ = _kab(rt)
    if not urut or "b_biaya_air" not in rt or "track" not in rt:
        return None
    biaya = rt["b_biaya_air"].where(rt["b_biaya_air"] > 0)
    t = _T[bahasa]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_yscale("log")
    pos, tik, n_tot, rng = 0.0, [], 0, np.random.default_rng(0)
    for g in urut:
        mulai = pos
        for k, trk in enumerate("AB"):
            v = biaya[(rt["kabupaten"] == g) & (rt["track"] == trk)].dropna().to_numpy(float)
            x = mulai + (k - 0.5) * 0.42
            n_tot += len(v)
            ax.scatter(x + rng.uniform(-0.05, 0.05, len(v)), v, s=7, color=KATEGORI[k], alpha=0.6, zorder=3)
            if len(v) >= MIN_SEL and np.ptp(v) > 0:
                lv = np.log10(v)
                yy = np.linspace(lv.min(), lv.max(), 120)
                d = gaussian_kde(lv)(yy)
                w = 0.19 * d / d.max()
                ax.fill_betweenx(10 ** yy, x - w, x + w, color=KATEGORI[k], alpha=0.35, ec=KATEGORI[k], lw=1)
                ax.boxplot(v, positions=[x], widths=0.07, showfliers=False, patch_artist=True, manage_ticks=False,
                           boxprops=dict(fc=LATAR, ec=TINTA2), medianprops=dict(color=TINTA, lw=1.4),
                           whiskerprops=dict(color=TINTA2), capprops=dict(color=TINTA2))
            tik.append((x, f"{trk}\nn = {len(v)}" + (f"\n({t['kecil']})" if len(v) < KECIL else "")))
        ax.annotate(_bungkus(nama[g], 22), xy=(mulai, 0), xycoords=("data", "axes fraction"), xytext=(0, -62),
                    textcoords="offset points", ha="center", va="top", fontsize=9.5, fontweight="bold")
        pos += 1.4
    if n_tot < MIN_N:
        plt.close(fig)
        return None
    ax.set_xticks([x for x, _ in tik], [s for _, s in tik], fontsize=8.5)
    ax.set_xlim(-0.7, pos - 0.7)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _rp(v, bahasa)))
    ax.grid(axis="x", visible=False)
    ax.set_ylabel(t["biaya"])
    ax.set_title(t["violin"].format(n=n_tot))
    ax.legend(handles=[Patch(fc=KATEGORI[k], alpha=0.5, label=f"{TEKS[bahasa]['track']} {x}") for k, x in enumerate("AB")], loc="upper right")
    return simpan(fig, Path(folder) / "violin.png", catatan)


# ---------- 10. Lorenz ----------

def gini(x):
    """Koefisien Gini sampel dari nilai tak negatif; nan bila kosong atau total nol."""
    x = np.sort(np.asarray(x, float))
    n = len(x)
    return float("nan") if n == 0 or x.sum() <= 0 else 2 * (np.arange(1, n + 1) * x).sum() / (n * x.sum()) - (n + 1) / n


def lorenz(x):
    """Titik kurva Lorenz (porsi kumulatif nilai, mulai dari 0) untuk nilai x tak negatif."""
    x = np.sort(np.asarray(x, float))
    return np.r_[0, np.cumsum(x) / x.sum()]


def lorenz_air(rt, form, bahasa, folder, catatan=None):
    urut, nama, warna = _kab(rt)
    if not urut or "b_biaya_air" not in rt:
        return None
    d = {g: rt.loc[rt["kabupaten"] == g, "b_biaya_air"].dropna().to_numpy(float) for g in urut}
    d = {g: v for g, v in d.items() if len(v) >= MIN_SEL and v.sum() > 0}
    if len(d) < 2:
        return None
    t = _T[bahasa]
    fig, ax = plt.subplots(figsize=(7.4, 7))
    ax.plot([0, 100], [0, 100], color=SUMBU, lw=1, ls="--", label=t["setara"])
    for g, v in d.items():
        ax.plot(np.linspace(0, 100, len(v) + 1), lorenz(v) * 100, color=warna[g], lw=1.8,
                label=t["lor_leg"].format(k=g, g=gini(v), n=len(v), kecil=", " + t["kecil"] if len(v) < KECIL else ""))
    ax.set_aspect("equal")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel(t["lor_x"])
    ax.set_ylabel(t["lor_y"])
    ax.set_title(t["lorenz"].format(n=sum(len(v) for v in d.values())))
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.98))
    return simpan(fig, Path(folder) / "lorenz_air.png", catatan)


# ---------- 8. koordinat paralel ----------

def paralel_desa(rt, form, bahasa, folder, catatan=None):
    h = matriks_desa(rt)
    if h is None:
        return None
    X, n, kab = h
    t, (_, _, warna) = _T[bahasa], _kab(rt)
    k = X.shape[1]
    fig, ax = plt.subplots(figsize=(1.35 * k + 3, 6.2))
    for x in range(k):
        ax.axvline(x, color=GRID, lw=1, zorder=0)
    for d in X.index:
        ax.plot(range(k), X.loc[d], color=warna[kab[d]], lw=1, alpha=0.5, ls="--" if n[d] < KECIL else "-", marker="o", ms=3)
    rata = X.groupby(kab).mean()
    for g in rata.index:
        ax.plot(range(k), rata.loc[g], color=warna[g], lw=3.2, zorder=3)
    ax.set_xticks(range(k), [_bungkus(_ind(form, q, bahasa), 14) for q in X.columns], fontsize=8.5)
    ax.xaxis.tick_top()
    ax.set_ylim(-3, 103)
    ax.set_xlim(-0.2, k - 0.8)
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.set_ylabel(t["par_y"])
    ax.set_title(t["par"].format(d=len(X), k=k, n=int(n.sum())), pad=44)
    pegang = [Line2D([], [], color=warna[g], lw=3.2, label=t["garis_kab"].format(k=g, d=int((kab == g).sum()))) for g in rata.index]
    pegang.append(Line2D([], [], color=SUMBU, lw=1, label=t["garis_desa"]))
    if (n < KECIL).any():
        pegang.append(Line2D([], [], color=SUMBU, lw=1, ls="--", label=t["desa_kecil"]))
    ax.legend(handles=pegang, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=3)
    return simpan(fig, Path(folder) / "paralel_desa.png", catatan)


# ---------- 9. slope ----------

def data_slope(rt):
    """(persen positif, jumlah jawaban) indikator x track A/B untuk indikator yang terjawab di kedua track; None bila < 3."""
    if "track" not in rt or not {"A", "B"} <= set(rt["track"].dropna()):
        return None
    qs = [q for q in INDIKATOR_UTAMA if q in rt]
    p, n = _matriks(rt, rt["track"], qs, ["A", "B"])
    ok = p.notna().all(axis=1)
    return (p[ok], n[ok]) if ok.sum() >= 3 else None


def slope_track(rt, form, bahasa, folder, catatan=None):
    h = data_slope(rt)
    if h is None:
        return None
    p, _ = h
    t, tr = _T[bahasa], rt["track"].value_counts()
    fig, ax = plt.subplots(figsize=(10.5, 6.6))
    ax.set_xlim(-1.45, 2.45)
    ax.set_ylim(-4, np.ceil(p.to_numpy().max() / 10) * 10 + 8)
    gap = _gap(fig, ax, np.ptp(ax.get_ylim()), 10.5)
    ya, yb = _espasi(p["A"], gap), _espasi(p["B"], gap)
    for i, q in enumerate(p.index):
        a, b = p.loc[q, "A"], p.loc[q, "B"]
        w = NETRAL if abs(a - b) < 2 else KATEGORI[0] if a > b else KATEGORI[1]
        ax.plot([0, 1], [a, b], color=w, lw=2, marker="o", ms=5, solid_capstyle="round")
        ax.annotate(f"{_ind(form, q, bahasa)}  {a:.0f}%", xy=(0, a), xytext=(-0.07, ya[i]), ha="right", va="center", fontsize=9,
                    arrowprops=dict(arrowstyle="-", color=SUMBU, lw=0.4, shrinkA=0, shrinkB=3))
        ax.annotate(f"{b:.0f}%  {_ind(form, q, bahasa)}", xy=(1, b), xytext=(1.07, yb[i]), ha="left", va="center", fontsize=9,
                    arrowprops=dict(arrowstyle="-", color=SUMBU, lw=0.4, shrinkA=0, shrinkB=3))
    for x, trk in ((0, "A"), (1, "B")):
        ax.text(x, ax.get_ylim()[1], f"{TEKS[bahasa]['track']} {trk}\nn = {tr[trk]}", ha="center", va="bottom", fontweight="bold", fontsize=10)
    ax.axis("off")
    pegang = [Line2D([], [], color=KATEGORI[0], lw=2, label=t["lebih"].format(x="A")),
              Line2D([], [], color=KATEGORI[1], lw=2, label=t["lebih"].format(x="B"))]
    if (abs(p["A"] - p["B"]) < 2).any():
        pegang.append(Line2D([], [], color=NETRAL, lw=2, label=t["mirip"]))
    ax.legend(handles=pegang, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3)
    fig.suptitle(t["slope"].format(a=tr["A"], b=tr["B"]), x=0.01, ha="left", fontsize=11, fontweight="bold", y=1.0)
    return simpan(fig, Path(folder) / "slope_track.png", catatan)


# ---------- 11. treemap ----------

def squarify(nilai, x, y, w, h):
    """Tata letak treemap squarified (Bruls dkk.): kotak (x, y, lebar, tinggi) tiap nilai positif, luas sebanding nilai.
    Urutkan nilai menurun agar kotak mendekati persegi."""
    luas = np.asarray(nilai, float) * w * h / np.sum(nilai)
    kotak, i = [], 0

    def terburuk(r, sisi):
        s = r.sum()
        return max(sisi ** 2 * r.max() / s ** 2, s ** 2 / (sisi ** 2 * r.min()))

    while i < len(luas):
        sisi, j = min(w, h), i + 1
        while j < len(luas) and terburuk(luas[i:j + 1], sisi) <= terburuk(luas[i:j], sisi):
            j += 1
        baris = luas[i:j]
        s = baris.sum()
        if w >= h:
            lebar, yy = s / h, y
            for a in baris:
                kotak.append((x, yy, lebar, a / lebar))
                yy += a / lebar
            x, w = x + lebar, w - lebar
        else:
            tinggi, xx = s / w, x
            for a in baris:
                kotak.append((xx, y, a / tinggi, tinggi))
                xx += a / tinggi
            y, h = y + tinggi, h - tinggi
        i = j
    return kotak


def _isi(ax, teks, kotak, px, warna, ukuran=(9, 8, 7, 6, 5.5), maks_baris=3, **kw):
    """Tulis teks di tengah kotak (satuan data) bila muat dalam piksel; mengembalikan True bila tertulis."""
    x, y, w, h = kotak
    for u in ukuran:
        huruf = 0.56 * u * 100 / 72  # lebar rata-rata satu huruf dalam piksel (dpi 100)
        baris = textwrap.wrap(teks, max(int((w * px[0] - 4) / huruf), 1))
        if len(baris) <= maks_baris and max(map(len, baris)) * huruf <= w * px[0] - 4 \
                and len(baris) * 1.25 * u * 100 / 72 <= h * px[1] - 3:
            ax.text(x + w / 2, y + h / 2, "\n".join(baris), ha="center", va="center", fontsize=u, color=warna, **kw)
            return True
    return False


def treemap_tema(segmen, bahasa, folder, catatan=None):
    if segmen is None or not {"tema", "kode", "sesi"} <= set(segmen.columns):
        return None
    d = segmen.dropna(subset=["tema", "kode"])
    if len(d) < MIN_N:
        return None
    t, en = _T[bahasa], bahasa == "en"
    tot = d["tema"].value_counts()
    warna = {g: (KATEGORI[i] if i < TOP_TEMA else NETRAL) for i, g in enumerate(tot.index)}
    W, H = 16.0, 8.6
    fig, ax = plt.subplots(figsize=(16, 8.6))
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    px = (ax.get_window_extent().width / W, ax.get_window_extent().height / H)
    for (g, n), (x, y, w, h) in zip(tot.items(), squarify(tot.to_numpy(), 0, 0, W, H)):
        nama = _TEMA_EN.get(g, g) if en else g
        ax.add_patch(Rectangle((x, y), w, h, fc=_campur(warna[g], 0.22), ec=LATAR, lw=2.5))
        kepala = 0.5 if h > 1.3 and w > 1.6 else 0.0
        if kepala:
            _isi(ax, f"{nama} ({n})", (x, y, w, kepala), px, TINTA, ukuran=(9.5, 8.5, 7.5), maks_baris=1, fontweight="bold")
        kode = d.loc[d["tema"] == g, "kode"].value_counts()
        pad = 0.06
        for (c, m), (a_, b_, cw, ch) in zip(kode.items(), squarify(kode.to_numpy(), x + pad, y + kepala + pad, w - 2 * pad, h - kepala - 2 * pad)):
            ax.add_patch(Rectangle((a_, b_), cw, ch, fc=warna[g], ec=LATAR, lw=1))
            _isi(ax, f"{c} ({m})", (a_, b_, cw, ch), px, tinta_di_atas(warna[g]), ukuran=(9, 8, 7, 6))
    pegang = [Patch(fc=warna[g], label=f"{_TEMA_EN.get(g, g) if en else g} ({n})") for g, n in tot.head(TOP_TEMA).items()]
    if len(tot) > TOP_TEMA:
        pegang.append(Patch(fc=NETRAL, label=f"{t['lain']} ({int(tot.iloc[TOP_TEMA:].sum())})"))
    ax.set_title(t["tree"].format(n=len(d), s=d["sesi"].nunique()))
    ax.legend(handles=pegang, loc="upper left", bbox_to_anchor=(1.01, 1))
    return simpan(fig, Path(folder) / "treemap_tema.png", catatan)


# ---------- 12. chord ----------

def pasangan_kode(segmen, top=TOP_CHORD):
    """(kode teratas, Counter pasangan kode -> jumlah segmen bersama, jumlah segmen dengan >= 2 kode teratas)."""
    if segmen is None or not {"sesi", "kutipan", "kode"} <= set(segmen.columns):
        return None
    kode = list(segmen.dropna(subset=["kode"])["kode"].value_counts().index[:top])
    sat = _satuan(segmen, set(kode))
    sat = sat[sat.map(len) >= 2]
    pas = Counter(c for u in sat for c in combinations(sorted(u), 2))
    return (kode, pas, len(sat)) if len(sat) >= MIN_N and len(pas) >= 3 else None


def chord_kode(segmen, bahasa, folder, catatan=None):
    h = pasangan_kode(segmen)
    if h is None:
        return None
    kode, pas, n = h
    t = _T[bahasa]
    tema = segmen.dropna(subset=["kode", "tema"]).groupby("kode")["tema"].agg(lambda s: s.mode().iloc[0])
    frek = segmen["kode"].value_counts()
    kode = [c for c in kode if any(c in p for p in pas)]
    kode.sort(key=lambda c: (str(tema.get(c, "")), -frek[c]))
    k = len(kode)
    peta = {}
    for c in kode:
        peta.setdefault(tema.get(c, "?"), PALET12[len(peta) % len(PALET12)])
    kuat = {c: sum(w for p, w in pas.items() if c in p) for c in kode}
    gap = 0.07
    satuan = (2 * np.pi - k * gap) / sum(kuat.values())
    awal, a = {}, 0.0
    for c in kode:
        awal[c] = a
        a += kuat[c] * satuan + gap
    fig, ax = plt.subplots(figsize=(11, 9))
    ax.set_aspect("equal")
    ax.set_xlim(-1.9, 1.9)
    ax.set_ylim(-1.55, 1.55)
    ax.axis("off")
    titik = lambda th, r=1.0: (r * np.cos(th), r * np.sin(th))  # noqa: E731
    pakai = {c: awal[c] for c in kode}
    slot = {}
    for i, c in enumerate(kode):
        for j in sorted((j for j, d in enumerate(kode) if tuple(sorted((c, d))) in pas), key=lambda j: -((j - i) % k)):
            w = pas[tuple(sorted((c, kode[j])))] * satuan
            slot[(c, kode[j])] = (pakai[c], pakai[c] + w)
            pakai[c] += w
    batas = sorted(pas.values(), reverse=True)[min(TERKUAT, len(pas)) - 1]
    for (c, d), w in sorted(pas.items(), key=lambda x: x[1]):  # pita kuat digambar terakhir, di atas
        (s0, s1), (t0, t1) = slot[(c, d)], slot[(d, c)]
        kuat_ = w >= batas
        lengkung = lambda a0, a1: [titik(th, 0.96) for th in np.linspace(a0, a1, 8)]  # noqa: E731
        v = [*lengkung(s0, s1), (0, 0), titik(t0, 0.96), *lengkung(t0, t1)[1:], (0, 0), titik(s0, 0.96)]
        kd = [Jalur.MOVETO] + [Jalur.LINETO] * 7 + [Jalur.CURVE3, Jalur.CURVE3] + [Jalur.LINETO] * 7 + [Jalur.CURVE3, Jalur.CURVE3]
        ax.add_patch(PathPatch(Jalur(v + [v[0]], kd + [Jalur.CLOSEPOLY]), fc=peta[tema.get(c if kuat[c] >= kuat[d] else d, "?")] if kuat_ else NETRAL,
                               alpha=0.6 if kuat_ else 0.15, ec="none", zorder=1))
    for c in kode:
        a0, a1 = awal[c], awal[c] + kuat[c] * satuan
        ax.add_patch(Wedge((0, 0), 1.0, np.degrees(a0), np.degrees(a1), width=0.05, fc=peta[tema.get(c, "?")], ec="none", zorder=2))
        th = (a0 + a1) / 2
        kiri = np.cos(th) < 0
        ax.text(*titik(th, 1.04), c, ha="right" if kiri else "left", va="center", fontsize=9, rotation=np.degrees(th) + (180 if kiri else 0),
                rotation_mode="anchor", color=TINTA)
    ax.set_title(t["chord"].format(k=k, n=n, m=min(TERKUAT, len(pas))))
    return simpan(fig, Path(folder) / "chord_kode.png", catatan)


def semua(rt, pergi, segmen, form, bahasa, folder, catatan=None):
    """Seluruh grafik lanjutan multivariat ke `folder`; yang datanya terlalu sedikit dilewati. Mengembalikan daftar path."""
    Path(folder).mkdir(parents=True, exist_ok=True)
    a = (rt, form, bahasa, folder, catatan)
    hasil = [radar_kabupaten(*a), radar_track(*a), radar_adaptasi(*a), pca_desa(*a), mca_grafik(*a), mosaik(*a), likert_divergen(*a),
             ridgeline(*a), violin(*a), paralel_desa(*a), slope_track(*a), lorenz_air(*a),
             treemap_tema(segmen, bahasa, folder, catatan), chord_kode(segmen, bahasa, folder, catatan)]
    return [p for p in hasil if p]
