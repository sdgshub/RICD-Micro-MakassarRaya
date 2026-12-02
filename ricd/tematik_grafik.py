"""Grafik tematik dari segmen berkode: kode teratas, tema x kabupaten, KII vs FGD, ko-okurensi, saturasi, tema x sesi, kata teratas dan khas."""
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from .gaya import KATEGORI, LATAR, NETRAL, SEKUENSIAL, TINTA, TINTA2, plt, simpan, tinta_di_atas
from .qualitative import frekuensi_kata, kata, kookurensi_kode

JENIS = ["KII", "FGD"]
TXT = {
    "id": {"segmen": "segmen berkode", "sesi": "sesi", "semua": "Semua tema",
           "kode_judul": "Kode teratas: {k} kode dengan segmen berkode terbanyak\nn = {n} segmen berkode dari {s} sesi",
           "kode_label": "{n} segmen, {s} sesi", "kode_sumbu": "Jumlah segmen berkode",
           "tema_judul": "Tema menurut kabupaten/kota: persen segmen tiap tema (tiap baris = 100%)\nn = {n} segmen berkode",
           "jenis_judul": "{k} kode teratas menurut jenis sesi: porsi segmen KII dan FGD\nn = {n} segmen berkode",
           "jenis_sumbu": "Persen dari seluruh segmen jenis sesi tersebut", "jenis_leg": "{j} ({s} sesi, n = {n} segmen)",
           "koo_judul": "Ko-okurensi {k} kode teratas: jumlah segmen yang memuat kedua kode\nn = {n} segmen",
           "sat_judul": "Saturasi tematik: jumlah kode berbeda kumulatif saat sesi ditambahkan\nn = {k} kode dari {n} segmen berkode, {s} sesi; urutan sesi = urutan berkas kodifikasi",
           "sat_sumbu": "Kode berbeda kumulatif", "sat_baru": "+{n} baru",
           "tt_judul": "Tema teratas: jumlah segmen dan porsi sesi yang menyentuh tema\nn = {n} segmen berkode dari {s} sesi",
           "tt_label": "{n} segmen, {k} dari {s} sesi ({p:.0f}%)", "tt_sumbu": "Jumlah segmen berkode",
           "kk_judul": "Kode teratas menurut kabupaten/kota: {k} kode dengan porsi segmen terbesar di tiap wilayah\nn = {n} segmen berkode",
           "kk_panel": "{kab} (n = {n} segmen, {s} sesi)", "kk_sumbu": "Persen dari segmen kabupaten/kota tersebut",
           "ts_judul": "Tema menurut sesi: persen segmen tiap tema (tiap baris = 100%)\nn = {n} segmen berkode",
           "kt_judul": "{k} kata teratas dalam kutipan, tanpa kata henti dan nama\nn = {n} segmen berkode",
           "kt_sumbu": "Jumlah kemunculan kata",
           "kh_judul": "Kata khas tiap kabupaten/kota: log-odds berbobot dengan prior Dirichlet informatif (Monroe dkk.)\nn = {n} segmen berkode; pembanding = kabupaten/kota lain",
           "kh_panel": "{kab} (n = {n} segmen, {s} sesi)", "kh_sumbu": "Skor z log-odds berbobot (makin tinggi, makin khas)",
           "pk_judul": "{k} kata teratas menurut {m} tema teratas: persen kutipan tema yang memuat kata\nn = {n} segmen berkode"},
    "en": {"segmen": "coded segments", "sesi": "sessions", "semua": "All themes",
           "kode_judul": "Top codes: the {k} codes with most coded segments\nn = {n} coded segments from {s} sessions",
           "kode_label": "{n} segments, {s} sessions", "kode_sumbu": "Number of coded segments",
           "tema_judul": "Themes by regency/city: percent of each theme's segments (each row = 100%)\nn = {n} coded segments",
           "jenis_judul": "Top {k} codes by session type: share of KII and FGD segments\nn = {n} coded segments",
           "jenis_sumbu": "Percent of all segments of that session type", "jenis_leg": "{j} ({s} sessions, n = {n} segments)",
           "koo_judul": "Co-occurrence of the {k} top codes: segments carrying both codes\nn = {n} segments",
           "sat_judul": "Thematic saturation: cumulative distinct codes as sessions are added\nn = {k} codes from {n} coded segments, {s} sessions; session order = order of the coding files",
           "sat_sumbu": "Cumulative distinct codes", "sat_baru": "+{n} new",
           "tt_judul": "Top themes: number of segments and share of sessions touching the theme\nn = {n} coded segments from {s} sessions",
           "tt_label": "{n} segments, {k} of {s} sessions ({p:.0f}%)", "tt_sumbu": "Number of coded segments",
           "kk_judul": "Top codes by regency/city: the {k} codes with the largest segment share in each area\nn = {n} coded segments",
           "kk_panel": "{kab} (n = {n} segments, {s} sessions)", "kk_sumbu": "Percent of that regency/city's segments",
           "ts_judul": "Themes by session: percent of each theme's segments (each row = 100%)\nn = {n} coded segments",
           "kt_judul": "Top {k} words in quotes, after stopwords and names\nn = {n} coded segments",
           "kt_sumbu": "Times the word appears",
           "kh_judul": "Distinctive words by regency/city: weighted log-odds with informative Dirichlet prior (Monroe et al.)\nn = {n} coded segments; comparison = the other regencies/cities",
           "kh_panel": "{kab} (n = {n} segments, {s} sessions)", "kh_sumbu": "Weighted log-odds z-score (higher = more distinctive)",
           "pk_judul": "Top {k} words by top {m} themes: percent of the theme's quotes containing the word\nn = {n} coded segments"},
}


def _judul(ax, teks):
    ax.set_title(teks, loc="left")


def _peta(ax, nilai, baris, kolom, fmt):
    """Peta panas beranotasi; sel NaN dibiarkan kosong."""
    maks = np.nanmax(nilai)
    ax.imshow(nilai, cmap=SEKUENSIAL, vmin=0, vmax=maks, aspect="auto")
    for (i, j), v in np.ndenumerate(nilai):
        if np.isfinite(v):
            ax.text(j, i, fmt(v), ha="center", va="center", fontsize=8, color=tinta_di_atas(SEKUENSIAL(v / maks)))
    ax.set_xticks(range(len(kolom)), kolom)
    ax.set_yticks(range(len(baris)), baris)
    ax.tick_params(length=0, labelsize=9)
    ax.grid(False)
    ax.set_xticks(np.arange(-0.5, len(kolom)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(baris)), minor=True)
    ax.grid(which="minor", color=LATAR, linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    for sisi in ax.spines.values():
        sisi.set_visible(False)


def _kode_teratas(seg, t):
    top = seg.groupby("kode").agg(n=("kutipan", "size"), s=("sesi", "nunique")).sort_values("n", ascending=False, kind="stable").head(15)
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(top) + 1.8))
    y = np.arange(len(top))
    ax.barh(y, top["n"], color=KATEGORI[0], height=0.65)
    for yi, (n, s) in zip(y, top.to_numpy()):
        ax.text(n + top["n"].max() * 0.01, yi, t["kode_label"].format(n=n, s=s), va="center", fontsize=8.5, color=TINTA2)
    ax.set_yticks(y, top.index)
    ax.invert_yaxis()
    ax.set_xlim(0, top["n"].max() * 1.32)
    ax.set_xlabel(t["kode_sumbu"])
    ax.set_axisbelow(True)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    _judul(ax, t["kode_judul"].format(k=len(top), n=len(seg), s=seg["sesi"].nunique()))
    return fig


def _tema_kabupaten(seg, t):
    s = seg.dropna(subset=["tema", "kabupaten"])
    m = pd.crosstab(s["tema"], s["kabupaten"])
    if m.empty:
        return None
    m = m.loc[m.sum(axis=1).sort_values(ascending=False, kind="stable").index, m.sum().sort_values(ascending=False, kind="stable").index]
    m.loc[t["semua"]] = m.sum()
    total = m.sum(axis=1)
    persen = 100 * m.div(total, axis=0)
    fig, ax = plt.subplots(figsize=(7.2, 0.32 * len(m) + 2.2))
    _peta(ax, persen.to_numpy(), [f"{r} (n = {total[r]})" for r in m.index], [f"{c}\n(n = {m[c].iloc[-1]})" for c in m.columns], lambda v: f"{v:.0f}%")
    ax.axhline(len(m) - 1.5, color=TINTA, linewidth=1)
    _judul(ax, t["tema_judul"].format(n=len(s)))
    return fig


def _kode_jenis(seg, t):
    if not set(JENIS) <= set(seg["jenis"]):
        return None
    s = seg[seg["jenis"].isin(JENIS)]
    n = s["jenis"].value_counts()
    top = s["kode"].value_counts().index[:12]
    persen = 100 * pd.crosstab(s["kode"], s["jenis"]).loc[top, JENIS] / n[JENIS]
    fig, ax = plt.subplots(figsize=(7.5, 0.36 * len(top) + 2))
    y = np.arange(len(top))
    ax.hlines(y, persen.min(axis=1), persen.max(axis=1), color=NETRAL, linewidth=3, zorder=1)
    for j, jenis in enumerate(JENIS):
        ax.scatter(persen[jenis], y, s=55, color=KATEGORI[j], edgecolor=LATAR, zorder=2,
                   label=t["jenis_leg"].format(j=jenis, s=s.loc[s["jenis"] == jenis, "sesi"].nunique(), n=n[jenis]))
    maks = persen.to_numpy().max()
    for yi, (rendah, tinggi) in zip(y, np.sort(persen.to_numpy(), axis=1)):
        ax.text(rendah - maks * 0.025, yi, f"{rendah:.1f}%", ha="right", va="center", fontsize=8.5, color=TINTA2)
        ax.text(tinggi + maks * 0.025, yi, f"{tinggi:.1f}%", ha="left", va="center", fontsize=8.5, color=TINTA2)
    ax.set_xlim(-maks * 0.14, maks * 1.14)
    ax.set_xticks([x for x in ax.get_xticks() if 0 <= x <= maks * 1.14])
    ax.set_yticks(y, top)
    ax.invert_yaxis()
    ax.set_xlabel(t["jenis_sumbu"])
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    _judul(ax, t["jenis_judul"].format(k=len(top), n=len(s)))
    return fig


def _kookurensi(seg, t):
    m = kookurensi_kode(seg).iloc[:15, :15]
    if len(m) < 3 or (m.to_numpy().sum() - np.trace(m)) == 0:
        return None
    v, d = m.to_numpy().astype(float), np.diag(m).astype(float)
    jarak = 1 - v / (d[:, None] + d[None, :] - v)
    np.fill_diagonal(jarak, 0)
    urut = leaves_list(linkage(squareform(jarak, checks=False), "average", optimal_ordering=True))
    m = m.iloc[urut, urut]
    v = m.to_numpy().astype(float)
    v[np.triu_indices_from(v)] = np.nan
    n = seg[seg["kode"].isin(m.index)].groupby(["sesi", "kutipan"]).ngroups
    fig, ax = plt.subplots(figsize=(0.5 * len(m) + 3.2, 0.5 * len(m) + 2.2))
    _peta(ax, v[1:, :-1], list(m.index[1:]), list(m.index[:-1]), lambda x: f"{x:g}" if x else "")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    _judul(ax, t["koo_judul"].format(k=len(m), n=n))
    return fig


def _unik(seg, *kolom):
    """Satu baris per segmen (sesi + kutipan), atau per segmen x kolom; satu segmen bisa membawa beberapa kode."""
    return seg.drop_duplicates(["sesi", "kutipan", *kolom])


def _nama(seg):
    """Token yang tampak nama diri: berhuruf kapital di tengah kalimat lebih sering daripada huruf kecil (singkatan HURUF BESAR tetap),
    ditambah kata dari nama sesi/kabupaten. Data tidak menandai pembicara, jadi ini heuristik; kata yang lolos tetap dari daftar frekuensi tanpa STOPWORDS."""
    kap, kecil = Counter(), Counter()
    for teks in seg["kutipan"].dropna().drop_duplicates():
        for m in re.finditer(r"[^\W\d_]{3,}", teks):
            w, awal = m.group(), re.search(r"(?:^|[.?!\u2026\"'(\[\u2013-])\s*$", teks[:m.start()])
            if w.islower():
                kecil[w] += 1
            elif w[0].isupper() and not w.isupper() and not awal:
                kap[w.lower()] += 1
    nama = {w for w, k in kap.items() if k >= kecil[w]}
    return nama | {w for x in [*seg["sesi"].unique(), *seg["kabupaten"].dropna().unique()] for w in re.findall(r"[^\W\d_]{3,}", x.lower())}


def _frek(seg, top=10**6):
    """Frekuensi kata kutipan (satu per segmen) tanpa STOPWORDS dan tanpa token nama; kolom kata, frekuensi."""
    f = frekuensi_kata(_unik(seg)["kutipan"], top)
    return f[~f["kata"].isin(_nama(seg))].reset_index(drop=True)


def _kata_segmen(teks):
    return set(kata(teks))


def _kecil(panel, judul, sumbu, fmt, kolom):
    """Batang mendatar kecil, satu panel per kelompok (judul panel -> Series berurut); sumbu x bersama."""
    baris = -(-len(panel) // kolom)
    tinggi = max(len(v) for v in panel.values())
    fig, axs = plt.subplots(baris, kolom, sharex=True, squeeze=False, layout="constrained", figsize=(3.9 * kolom + 0.6, baris * (0.27 * tinggi + 0.9) + 1.4))
    maks = max(v.max() for v in panel.values())
    for ax, (jd, v) in zip(axs.flat, panel.items()):
        y = np.arange(len(v))
        ax.barh(y, v.to_numpy(), color=KATEGORI[0], height=0.65)
        for yi, x in zip(y, v):
            ax.text(x + maks * 0.015, yi, fmt(x), va="center", fontsize=8.5, color=TINTA2)
        ax.set_yticks(y, v.index)
        ax.invert_yaxis()
        ax.set_xlim(0, maks * 1.2)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.set_axisbelow(True)
        ax.set_title(jd, fontsize=9.5)
    for ax in axs.flat[len(panel):]:
        ax.set_visible(False)
    fig.supxlabel(sumbu, fontsize=10, color=TINTA2)
    fig.suptitle(judul, x=0.005, ha="left", fontsize=11, fontweight="bold")
    return fig


def _saturasi(seg, t):
    urut = list(dict.fromkeys(seg["sesi"]))  # urutan muncul = urutan berkas kodifikasi; data tidak memuat tanggal sesi
    if len(urut) < 3:
        return None
    lihat, baru = set(), []
    for sesi in urut:
        k = set(seg.loc[seg["sesi"] == sesi, "kode"])
        baru.append(len(k - lihat))
        lihat |= k
    kum = np.cumsum(baru)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(range(len(urut)), kum, color=KATEGORI[0], marker="o", linewidth=2, markersize=6)
    for i, (y, b) in enumerate(zip(kum, baru)):
        ax.annotate(t["sat_baru"].format(n=b), (i, y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.5, color=TINTA2)
    ax.set_xticks(range(len(urut)), [f"{i + 1}. {u}" for i, u in enumerate(urut)], rotation=30, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.4, len(urut) - 0.6)
    ax.set_ylim(0, kum[-1] * 1.15)
    ax.set_ylabel(t["sat_sumbu"])
    ax.grid(axis="x", visible=False)
    _judul(ax, t["sat_judul"].format(k=kum[-1], n=len(_unik(seg)), s=len(urut)))
    return fig


def _tema_teratas(seg, t):
    s = _unik(seg.dropna(subset=["tema"]), "tema")
    ns = s["sesi"].nunique()
    top = s.groupby("tema").agg(n=("kutipan", "size"), k=("sesi", "nunique")).sort_values("n", ascending=False, kind="stable")
    if len(top) < 2:
        return None
    fig, ax = plt.subplots(figsize=(7.8, 0.32 * len(top) + 1.8))
    y = np.arange(len(top))
    ax.barh(y, top["n"], color=KATEGORI[0], height=0.65)
    for yi, (n, k) in zip(y, top.to_numpy()):
        ax.text(n + top["n"].max() * 0.01, yi, t["tt_label"].format(n=n, k=k, s=ns, p=100 * k / ns), va="center", fontsize=8.5, color=TINTA2)
    ax.set_yticks(y, top.index)
    ax.invert_yaxis()
    ax.set_xlim(0, top["n"].max() * 1.4)
    ax.set_xlabel(t["tt_sumbu"])
    ax.set_axisbelow(True)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    _judul(ax, t["tt_judul"].format(n=len(_unik(s)), s=ns))
    return fig


def _kode_kabupaten(seg, t):
    s = seg.dropna(subset=["kabupaten"])
    n = _unik(s).groupby("kabupaten").size().sort_values(ascending=False, kind="stable")
    if len(n) < 2:
        return None
    panel = {t["kk_panel"].format(kab=kab, n=n[kab], s=s.loc[s["kabupaten"] == kab, "sesi"].nunique()):
             (100 * s[s["kabupaten"] == kab].groupby("kode").size().sort_values(ascending=False, kind="stable").head(8) / n[kab]) for kab in n.index}
    return _kecil(panel, t["kk_judul"].format(k=8, n=n.sum()), t["kk_sumbu"], lambda v: f"{v:.1f}%", len(n))


def _tema_sesi(seg, t):
    s = _unik(seg.dropna(subset=["tema"]), "tema")
    m = pd.crosstab(s["tema"], s["sesi"])
    if m.shape[1] < 2 or len(m) < 2:
        return None
    m = m.loc[m.sum(axis=1).sort_values(ascending=False, kind="stable").index, list(dict.fromkeys(seg["sesi"]))]
    persen, kol = 100 * m.div(m.sum(axis=1), axis=0), _unik(s).groupby("sesi").size()
    fig, ax = plt.subplots(figsize=(1.15 * m.shape[1] + 3.6, 0.32 * len(m) + 2.4))
    _peta(ax, persen.to_numpy(), [f"{r} (n = {n})" for r, n in m.sum(axis=1).items()], [f"{c}\n(n = {kol[c]})" for c in m.columns], lambda v: f"{v:.0f}%")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    _judul(ax, t["ts_judul"].format(n=len(_unik(s))))
    return fig


def _kata_teratas(seg, t):
    f = _frek(seg).head(25)
    if len(f) < 5:
        return None
    fig, ax = plt.subplots(figsize=(6.8, 0.27 * len(f) + 1.8))
    y = np.arange(len(f))
    ax.barh(y, f["frekuensi"], color=KATEGORI[0], height=0.65)
    for yi, n in zip(y, f["frekuensi"]):
        ax.text(n + f["frekuensi"].max() * 0.01, yi, str(n), va="center", fontsize=8.5, color=TINTA2)
    ax.set_yticks(y, f["kata"])
    ax.invert_yaxis()
    ax.set_xlim(0, f["frekuensi"].max() * 1.1)
    ax.set_xlabel(t["kt_sumbu"])
    ax.set_axisbelow(True)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    _judul(ax, t["kt_judul"].format(k=len(f), n=len(_unik(seg))))
    return fig


def _logodds_z(hit, a0=500):
    """Skor z log-odds berbobot (Monroe dkk. 2008) tiap kolom lawan jumlah kolom lain; prior Dirichlet informatif a0 * frekuensi korpus (a0 = kekuatan prior)."""
    tot = hit.sum(axis=1)
    a = a0 * tot / tot.sum()
    z = {}
    for g in hit.columns:
        y1, y2 = hit[g], tot - hit[g]
        l1 = np.log((y1 + a) / (y1.sum() + a0 - y1 - a))
        l2 = np.log((y2 + a) / (y2.sum() + a0 - y2 - a))
        z[g] = (l1 - l2) / np.sqrt(1 / (y1 + a) + 1 / (y2 + a))
    return pd.DataFrame(z)


def _kata_khas(seg, t):
    s = seg.dropna(subset=["kabupaten"])
    n = _unik(s).groupby("kabupaten").size().sort_values(ascending=False, kind="stable")
    if len(n) < 2:
        return None
    hit = pd.concat({kab: _frek(s[s["kabupaten"] == kab]).set_index("kata")["frekuensi"] for kab in n.index}, axis=1).fillna(0)
    hit = hit[hit.sum(axis=1) >= 5]
    if len(hit) < 8:
        return None
    z = _logodds_z(hit)
    panel = {t["kh_panel"].format(kab=kab, n=n[kab], s=s.loc[s["kabupaten"] == kab, "sesi"].nunique()): z[kab].nlargest(8) for kab in n.index}
    return _kecil(panel, t["kh_judul"].format(n=n.sum()), t["kh_sumbu"], lambda v: f"{v:.1f}", len(n))


def _kata_tema(seg, t):
    kata = _frek(seg).head(15)["kata"].tolist()
    s = _unik(seg.dropna(subset=["tema"]), "tema")
    top = s["tema"].value_counts().head(10)
    if len(kata) < 5 or len(top) < 2:
        return None
    ada = s["kutipan"].map(_kata_segmen)
    persen = pd.DataFrame({w: [100 * ada[s["tema"] == tm].map(lambda x: w in x).mean() for tm in top.index] for w in kata}, index=top.index)
    fig, ax = plt.subplots(figsize=(0.5 * len(kata) + 3.8, 0.34 * len(top) + 2.6))
    _peta(ax, persen.to_numpy(), [f"{r} (n = {n})" for r, n in top.items()], kata, lambda v: f"{v:.0f}%")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    _judul(ax, t["pk_judul"].format(k=len(kata), m=len(top), n=len(_unik(s))))
    return fig


def semua(segmen, bahasa, folder, catatan=None):
    """Tulis grafik tematik (PNG) ke folder dan kembalikan daftar path; [] bila segmen kosong. Grafik yang datanya tidak cukup dilewati."""
    if segmen.empty:
        return []
    t, folder = TXT[bahasa], Path(folder)
    hasil = []
    for nama, buat in (("kode_teratas", _kode_teratas), ("tema_kabupaten", _tema_kabupaten), ("kode_jenis", _kode_jenis), ("kookurensi", _kookurensi),
                        ("saturasi", _saturasi), ("tema_teratas", _tema_teratas), ("kode_per_kabupaten", _kode_kabupaten), ("tema_sesi", _tema_sesi),
                        ("kata_teratas", _kata_teratas), ("kata_khas", _kata_khas), ("peta_kata_tema", _kata_tema)):
        fig = buat(segmen, t)
        if fig is not None:
            hasil.append(simpan(fig, folder / f"{nama}.png", catatan))
    return hasil
