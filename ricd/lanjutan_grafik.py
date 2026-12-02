"""Grafik lanjutan statis: alur mobilitas, adaptasi, korelasi indikator, jaringan dan sentralitas kode, triangulasi."""
import textwrap
from collections import Counter
from itertools import combinations
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.text import Text

from .analysis import persen_positif
from .config import INDIKATOR_UTAMA, POSITIF, TRIANGULASI
from .form import TEKS, label_pilihan, label_tanya, urutan
from .gaya import KATEGORI, LATAR, NETRAL, SUMBU, TINTA, TINTA2, plt, simpan, tinta_di_atas
from .lanjutan import _T as _TL
from .lanjutan import _graf, _hitung
from .tematik_grafik import _peta

MIN_RT = 10  # rumah tangga terdampak minimal agar grafik adaptasi dan korelasi dibuat
TOP_JARINGAN = 25
M = 3  # jarak aman antarlabel dalam piksel
DIV = LinearSegmentedColormap.from_list("ricd_div", [KATEGORI[1], "#e9e8e4", KATEGORI[0]])  # tengah abu = tidak ada hubungan

_T = {
    "id": {"alur": "Alur mobilitas: track, grup sampel, peran kekeringan, dan tujuan\nn = {r} rumah tangga, {m} anggota yang pergi",
           "rt": "rumah tangga", "ang": "anggota yang pergi",
           "alasan": "Peran kekeringan dalam keputusan anggota rumah tangga pergi\nn = {n} anggota yang pergi",
           "tujuan": "Tujuan anggota rumah tangga yang pergi\nn = {n} anggota yang pergi",
           "persen_ang": "Persen anggota yang pergi (%)", "leg_track": "{t} (n = {n} anggota)",
           "kab": "Strategi adaptasi menurut kabupaten/kota\nPersen rumah tangga terdampak yang menjawab ya, n = {n}",
           "semua": "Semua", "kolom_n": "{k}\nn = {n}",
           "trk": "Strategi adaptasi menurut track (garis = selang kepercayaan Wilson 95%)\nn = {n} rumah tangga terdampak",
           "leg_rt": "{t} (n = {n} rumah tangga)", "persen_rt": "Persen rumah tangga terdampak yang menjawab ya (%)",
           "komb": "{k} kombinasi strategi adaptasi yang paling sering dipakai bersama\nn = {n} rumah tangga terdampak yang memakai minimal satu strategi",
           "jml_rt": "Jumlah rumah tangga",
           "kor": "Korelasi phi antarindikator utama survei (separuh bawah)\nn = {n} rumah tangga; angka kecil = n pasangan; n/a = salah satu indikator tidak bervariasi",
           "kor_sumbu": "Koefisien phi",
           "jar": "Jaringan ko-okurensi {k} kode teratas, komunitas Louvain\nn = {n} segmen berkode; ukuran simpul = jumlah segmen",
           "kom": "Komunitas {i} ({k} kode)",
           "sen": "Sentralitas {k} kode teratas menurut derajat berbobot\nn = {n} segmen berkode",
           "deg": "Derajat berbobot", "bet": "Betweenness",
           "tri": "Triangulasi: persen positif survei lawan segmen KII dan FGD per pasangan kode dan indikator\nn = {r} rumah tangga, {s} segmen berkode",
           "tri_x": "Persen positif indikator survei (%)", "tri_y": "Segmen berkode KII dan FGD"},
    "en": {"alur": "Mobility flow: track, sample group, role of drought, and destination\nn = {r} households, {m} members who left",
           "rt": "households", "ang": "members who left",
           "alasan": "Role of drought in the decision of household members to leave\nn = {n} members who left",
           "tujuan": "Destination of household members who left\nn = {n} members who left",
           "persen_ang": "Percent of members who left (%)", "leg_track": "{t} (n = {n} members)",
           "kab": "Adaptation strategies by regency/city\nPercent of affected households answering yes, n = {n}",
           "semua": "All", "kolom_n": "{k}\nn = {n}",
           "trk": "Adaptation strategies by track (whiskers = Wilson 95% confidence interval)\nn = {n} affected households",
           "leg_rt": "{t} (n = {n} households)", "persen_rt": "Percent of affected households answering yes (%)",
           "komb": "The {k} adaptation strategy combinations used together most often\nn = {n} affected households using at least one strategy",
           "jml_rt": "Number of households",
           "kor": "Phi correlation between main survey indicators (lower half)\nn = {n} households; small number = n of the pair; n/a = one indicator does not vary",
           "kor_sumbu": "Phi coefficient",
           "jar": "Co-occurrence network of the top {k} codes, Louvain communities\nn = {n} coded segments; node size = number of segments",
           "kom": "Community {i} ({k} codes)",
           "sen": "Centrality of the top {k} codes by weighted degree\nn = {n} coded segments",
           "deg": "Weighted degree", "bet": "Betweenness",
           "tri": "Triangulation: survey percent positive against KII and FGD segments per code and indicator pair\nn = {r} households, {s} coded segments",
           "tri_x": "Survey indicator percent positive (%)", "tri_y": "KII and FGD coded segments"},
}


def _bungkus(teks, lebar):
    return "\n".join(textwrap.wrap(str(teks), lebar))


def _wilson(k, n, z=1.96):
    """Selang kepercayaan Wilson (persen) untuk proporsi k dari n."""
    p = k / n
    d = 1 + z * z / n
    tengah = (p + z * z / (2 * n)) / d
    sisi = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (tengah - sisi), 100 * (tengah + sisi)


def _tolak(fig, ax, teks, titik, jari):
    """Tempatkan label satu per satu di posisi terdekat dari jangkarnya yang bebas dari label lain, titik (jari = radius piksel) dan tepi sumbu."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    c = ax.transData.transform(np.asarray(titik))
    area = ax.get_window_extent()
    kotak = [(x - j - M, y - j - M, x + j + M, y + j + M) for (x, y), j in zip(c, jari)]
    geser = sorted(((dx, dy) for dx in range(-300, 301, 6) for dy in range(-200, 201, 6)), key=lambda d: d[0] ** 2 + d[1] ** 2)
    for t in teks:
        e, p = Text.get_window_extent(t, r), np.array(ax.transData.transform(t.get_position()))
        for dx, dy in geser:
            b = (e.x0 + dx - M, e.y0 + dy - M, e.x1 + dx + M, e.y1 + dy + M)
            if (b[0] >= area.x0 and b[1] >= area.y0 and b[2] <= area.x1 and b[3] <= area.y1
                    and not any(b[0] < o[2] and o[0] < b[2] and b[1] < o[3] and o[1] < b[3] for o in kotak)):
                break
        else:
            dx, dy, b = 0, 0, (e.x0, e.y0, e.x1, e.y1)
        kotak.append(b)
        t.set_position(inv.transform(p + (dx, dy)))


def _label_geser(ax, titik, label, **kw):
    """Label di dekat titik, dengan garis penghubung tipis yang muncul saat label bergeser."""
    return [ax.annotate(l, xy=xy, xytext=xy, textcoords="data", color=TINTA, **kw,
                        arrowprops=dict(arrowstyle="-", color=SUMBU, lw=0.5, shrinkA=0, shrinkB=2))
            for xy, l in zip(titik, label)]


# 1. alur mobilitas

def alur_mobilitas(rt, pergi, form, bahasa, folder, catatan=None):
    """Alluvial statis track -> grup sampel -> peran kekeringan -> tujuan (data sama dengan sankey_survei.html)."""
    T, t, tl = TEKS[bahasa], _T[bahasa], _TL[bahasa]
    if not {"_id", "q_grup_sampel", "track"} <= set(rt.columns) or not {"_id", "c_alasan_kering", "c_tujuan"} <= set(pergi.columns):
        return None
    anggota = pergi.merge(rt[["_id", "q_grup_sampel"]], on="_id")
    pasang = [_hitung(rt, "track", "q_grup_sampel"), _hitung(anggota, "q_grup_sampel", "c_alasan_kering"),
              _hitung(pergi, "c_alasan_kering", "c_tujuan")]
    if any(p.empty for p in pasang):
        return None
    urut = [["A", "B"], urutan(form, "q_grup_sampel"), urutan(form, "c_alasan_kering"), urutan(form, "c_tujuan")]
    kol = [(T["track"], t["rt"], lambda v: f"{T['track']} {v}"),
           (tl["grup"], t["rt"], lambda v: label_pilihan(form, "q_grup_sampel", v, bahasa)),
           (tl["alasan"], t["ang"], lambda v: label_pilihan(form, "c_alasan_kering", v, bahasa)),
           (tl["tujuan"], t["ang"], lambda v: label_pilihan(form, "c_tujuan", v, bahasa))]
    pasang = [p.assign(s=p["s"].astype(str), t=p["t"].astype(str)) for p in pasang]
    rank = lambda i, v: (urut[i].index(v) if v in urut[i] else 99, v)
    simpul = []  # per kolom: {nilai: tinggi}
    for i in range(4):
        masuk = pasang[i - 1].groupby("t")["n"].sum() if i else pd.Series(dtype=int)
        keluar = pasang[i].groupby("s")["n"].sum() if i < 3 else pd.Series(dtype=int)
        h = masuk.combine(keluar, max, fill_value=0)
        simpul.append({v: float(h[v]) for v in sorted(h.index, key=lambda v: rank(i, v))})
    jarak = 0.05 * max(sum(s.values()) for s in simpul)
    tinggi = [sum(s.values()) + jarak * (len(s) - 1) for s in simpul]
    y0 = []  # atas tiap simpul
    for s, tg in zip(simpul, tinggi):
        y, pos = (max(tinggi) - tg) / 2, {}
        for v, h in s.items():
            pos[v] = y
            y += h + jarak
        y0.append(pos)
    fig, ax = plt.subplots(figsize=(13, 7.6))
    ax.set_axis_off()
    lebar = 0.04
    for i, p in enumerate(pasang):
        keluar, masuk = dict(y0[i]), dict(y0[i + 1])
        pos_k, pos_m = {}, {}
        for r in sorted(p.itertuples(), key=lambda r: (rank(i, r.s), rank(i + 1, r.t))):
            pos_k[r.s, r.t] = keluar[r.s]
            keluar[r.s] += r.n
        for r in sorted(p.itertuples(), key=lambda r: (rank(i + 1, r.t), rank(i, r.s))):
            pos_m[r.s, r.t] = masuk[r.t]
            masuk[r.t] += r.n
        for r in p.itertuples():
            a, b = pos_k[r.s, r.t], pos_m[r.s, r.t]
            x = np.linspace(0, 1, 40)
            sm = 3 * x**2 - 2 * x**3
            ax.fill_between(i + lebar + (1 - lebar) * x, a + (b - a) * sm, a + r.n + (b - a) * sm, color=SUMBU, alpha=0.3, lw=0)
    for i, s in enumerate(simpul):
        masuk = pasang[i - 1].groupby("t")["n"].sum() if i else pasang[0].groupby("s")["n"].sum()
        ys, lab = [], []
        for v, h in s.items():
            ax.fill_between([i, i + lebar], y0[i][v], y0[i][v] + h, color=KATEGORI[i], lw=0)
            ys.append(y0[i][v] + h / 2)
            lab.append(f"{_bungkus(kol[i][2](v), 26)} ({int(masuk.get(v, 0))})")
        lay = np.array(ys)
        for j in range(1, len(lay)):  # label turun bila terlalu rapat
            lay[j] = max(lay[j], lay[j - 1] + 0.075 * max(tinggi) * (1 + lab[j - 1].count("\n") * 0.5))
        for yy, l in zip(lay, lab):
            ax.text(i + lebar + 0.012, yy, l, va="center", ha="left", fontsize=8.5, color=TINTA,
                    bbox=dict(boxstyle="round,pad=0.15", fc=LATAR, ec="none", alpha=0.85))
        ax.text(i, -0.04 * max(tinggi), f"{kol[i][0]}\n({kol[i][1]})", ha="left", va="bottom", fontsize=9.5,
                fontweight="bold", color=TINTA2)
    ax.set_xlim(-0.03, 3.95)
    ax.set_ylim(max(tinggi) * 1.01, -0.14 * max(tinggi))
    ax.set_title(t["alur"].format(r=int(pasang[0]["n"].sum()), m=int(pasang[2]["n"].sum())), loc="left")
    return simpan(fig, Path(folder) / "alur_mobilitas.png", "; ".join(filter(None, [catatan, tl["catatan_survei"]])))


# 2. alasan dan tujuan pergi

def _batang_pergi(rt, pergi, form, bahasa, folder, q, kunci, nama, catatan):
    t = _T[bahasa]
    if q not in pergi.columns or pergi[q].notna().sum() == 0:
        return None
    d = pergi.dropna(subset=[q])
    if "track" in rt.columns and "_id" in rt.columns:
        d = d.merge(rt[["_id", "track"]], on="_id", how="left")
    else:
        d = d.assign(track=np.nan)
    kode = [k for k in urutan(form, q) if k in set(d[q])] + sorted(set(d[q]) - set(urutan(form, q)))
    trk = [x for x in ("A", "B") if (d["track"] == x).any()]
    grup = [(f"{TEKS[bahasa]['track']} {x}", d[d["track"] == x]) for x in trk] if len(trk) > 1 else [(None, d)]
    fig, ax = plt.subplots(figsize=(8.6, 0.55 * len(kode) * len(grup) + 2))
    y = np.arange(len(kode))[::-1].astype(float)
    tinggi = 0.7 / len(grup)
    maks = 0
    for g, (nm, dd) in enumerate(grup):
        n = dd[q].value_counts().reindex(kode, fill_value=0)
        pct = n / n.sum() * 100
        yy = y + (len(grup) - 1) / 2 * tinggi - g * tinggi
        ax.barh(yy, pct, height=tinggi * 0.92, color=KATEGORI[g], label=t["leg_track"].format(t=nm, n=len(dd)) if nm else None)
        for a, b, c in zip(yy, pct, n):
            ax.text(b + 0.8, a, f"{b:.0f}% (n = {c})", va="center", fontsize=8.5, color=TINTA2)
        maks = max(maks, pct.max())
    ax.set_yticks(y, [label_pilihan(form, q, k, bahasa) for k in kode])
    ax.set_xlim(0, maks * 1.28 + 5)
    ax.set_xlabel(t["persen_ang"])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_title(t[kunci].format(n=len(d)), loc="left")
    ax.set_xticks([x for x in ax.get_xticks() if x <= 100])
    if len(grup) > 1:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    return simpan(fig, Path(folder) / nama, catatan)


# 3-5. adaptasi

def _adaptasi(rt, form):
    """Matriks 0/1/NaN strategi b_adapt_* (kolom = kode) hanya untuk rumah tangga terdampak yang menjawab."""
    qs = [q for q, i in form["tanya"].items() if q.startswith("b_adapt_") and i["tipe"] == "select_one" and q in rt.columns]
    if not qs:
        return pd.DataFrame()
    y = rt[qs].eq("ya").astype(float).where(rt[qs].notna())
    return y[y.notna().any(axis=1)]


def _urut_total(y):
    return y.mean().sort_values(ascending=False, kind="stable").index


def adaptasi_kabupaten(rt, form, bahasa, folder, catatan=None):
    t = _T[bahasa]
    y = _adaptasi(rt, form)
    if len(y) < MIN_RT or "kabupaten" not in rt.columns:
        return None
    kab = rt.loc[y.index, "kabupaten"]
    grup = [(t["semua"], y)] + [(k, y[kab == k]) for k in sorted(kab.dropna().unique())]
    urut = _urut_total(y)
    nilai = np.array([[g[q].mean() * 100 if g[q].notna().any() else np.nan for _, g in grup] for q in urut])
    fig, ax = plt.subplots(figsize=(7.4, 0.5 * len(urut) + 2.2))
    _peta(ax, nilai, [_bungkus(label_tanya(form, q, bahasa).rstrip("."), 46) for q in urut],
          [t["kolom_n"].format(k=k, n=len(g)) for k, g in grup], lambda v: f"{v:.0f}%")
    ax.xaxis.tick_top()
    ax.set_title(t["kab"].format(n=len(y)), loc="left", pad=44)
    return simpan(fig, Path(folder) / "adaptasi_kabupaten.png", catatan)


def adaptasi_track(rt, form, bahasa, folder, catatan=None):
    t = _T[bahasa]
    y = _adaptasi(rt, form)
    if len(y) < MIN_RT or "track" not in rt.columns:
        return None
    trk = rt.loc[y.index, "track"]
    ada = [x for x in ("A", "B") if (trk == x).any()]
    if len(ada) < 2:
        return None
    urut = list(_urut_total(y))
    pos = np.arange(len(urut))[::-1].astype(float)
    fig, ax = plt.subplots(figsize=(8.6, 0.5 * len(urut) + 2.2))
    st = {x: [(y.loc[trk == x, q].sum(), y.loc[trk == x, q].notna().sum()) for q in urut] for x in ada}
    ax.hlines(pos, [100 * k / n for k, n in st["A"]], [100 * k / n for k, n in st["B"]], color=SUMBU, lw=1, zorder=1)
    for g, x in enumerate(ada):
        yy = pos + (0.13 if g == 0 else -0.13)
        ci = np.array([_wilson(k, n) for k, n in st[x]])
        ax.hlines(yy, ci[:, 0], ci[:, 1], color=KATEGORI[g], lw=1.6, alpha=0.55, zorder=2)
        ax.scatter([100 * k / n for k, n in st[x]], yy, s=34, color=KATEGORI[g], zorder=3,
                   label=t["leg_rt"].format(t=f"{TEKS[bahasa]['track']} {x}", n=int((trk == x).sum())))
    ax.set_yticks(pos, [_bungkus(label_tanya(form, q, bahasa).rstrip("."), 50) for q in urut])
    ax.set_xlim(-3, 100)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel(t["persen_rt"])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_title(t["trk"].format(n=len(y)), loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2)
    return simpan(fig, Path(folder) / "adaptasi_track.png", catatan)


def kombinasi_adaptasi(rt, form, bahasa, folder, catatan=None, top=12):
    """UpSet: batang jumlah rumah tangga per kombinasi, titik menandai strategi yang ikut dalam kombinasi."""
    t = _T[bahasa]
    y = _adaptasi(rt, form)
    if len(y) < MIN_RT:
        return None
    himp = Counter(frozenset(r.index[r == 1]) for _, r in y.iterrows())
    himp.pop(frozenset(), None)
    kom = sorted(himp.items(), key=lambda kv: (-kv[1], len(kv[0]), sorted(kv[0])))[:top]
    if len(kom) < 2:
        return None
    baris = [q for q in _urut_total(y) if any(q in k for k, _ in kom)]
    fig, (atas, mat) = plt.subplots(2, 1, figsize=(9.2, 0.36 * len(baris) + 4), sharex=True,
                                    gridspec_kw={"height_ratios": [len(baris) * 0.36 / 1.7 + 0.4, len(baris) * 0.36], "hspace": 0.04})
    x = np.arange(len(kom))
    atas.bar(x, [n for _, n in kom], width=0.6, color=KATEGORI[0])
    for xi, (_, n) in zip(x, kom):
        atas.text(xi, n + 0.15, str(n), ha="center", va="bottom", fontsize=9, color=TINTA2)
    atas.set_ylabel(t["jml_rt"])
    atas.set_ylim(0, max(n for _, n in kom) * 1.15)
    atas.grid(axis="x", visible=False)
    atas.tick_params(axis="x", length=0)
    mat.set_ylim(-0.6, len(baris) - 0.4)
    mat.invert_yaxis()
    mat.grid(False)
    mat.scatter(np.repeat(x, len(baris)), np.tile(np.arange(len(baris)), len(kom)), s=46, color=NETRAL, zorder=2)
    for xi, (k, _) in zip(x, kom):
        r = [i for i, q in enumerate(baris) if q in k]
        mat.plot([xi, xi], [min(r), max(r)], color=KATEGORI[0], lw=2, zorder=3)
        mat.scatter([xi] * len(r), r, s=46, color=KATEGORI[0], zorder=4)
    mat.set_yticks(range(len(baris)), [_bungkus(label_tanya(form, q, bahasa).rstrip("."), 52) for q in baris], fontsize=8.5)
    mat.set_xticks([])
    mat.tick_params(length=0)
    for sisi in ("left", "bottom"):
        mat.spines[sisi].set_visible(False)
    atas.set_title(t["komb"].format(k=len(kom), n=len(y) - int(((y == 1).sum(axis=1) == 0).sum())), loc="left")
    return simpan(fig, Path(folder) / "kombinasi_adaptasi.png", catatan)


# 6. korelasi indikator

def korelasi_indikator(rt, form, bahasa, folder, catatan=None):
    t = _T[bahasa]
    qs = [q for q in INDIKATOR_UTAMA if q in rt.columns and rt[q].notna().sum() >= MIN_RT]
    if len(qs) < 3:
        return None
    b = pd.DataFrame({q: rt[q].isin(POSITIF.get(q, {"ya"})).astype(float).where(rt[q].notna()) for q in qs})
    phi = b.corr(min_periods=MIN_RT)  # phi = Pearson pada dua variabel 0/1
    n = b.notna().astype(int).T @ b.notna().astype(int)
    k = len(qs)
    fig, ax = plt.subplots(figsize=(11.5, 7.6))
    m = np.where(np.tril(np.ones((k, k), bool), -1), phi.to_numpy(), np.nan)
    gambar = ax.imshow(m, cmap=DIV, vmin=-1, vmax=1)
    ax.grid(False)
    ax.set_axis_off()
    for i, j in zip(*np.tril_indices(k)):
        v = phi.iat[i, j]
        if i != j:
            ink = tinta_di_atas(DIV((v + 1) / 2)) if np.isfinite(v) else TINTA2
            ax.text(j, i - 0.08, f"{v:.2f}" if np.isfinite(v) else "n/a", ha="center", va="center", fontsize=9, color=ink)
            ax.text(j, i + 0.27, f"n = {n.iat[i, j]}", ha="center", va="center", fontsize=6.5, color=ink)
        else:
            ax.text(j - 0.4, i, _bungkus(textwrap.shorten(label_tanya(form, qs[i], bahasa), 110, placeholder="..."), 40),
                    ha="left", va="center", fontsize=8, color=TINTA)
    ax.set_xticks(np.arange(-0.5, k), minor=True)
    ax.set_yticks(np.arange(-0.5, k), minor=True)
    ax.grid(which="minor", color=LATAR, linewidth=1.5)
    ax.set_xlim(-0.5, k + 3.6)
    cb = fig.colorbar(gambar, ax=ax, shrink=0.5, pad=0.01, aspect=22)
    cb.set_label(t["kor_sumbu"])
    cb.outline.set_visible(False)
    ax.set_title(t["kor"].format(n=len(rt)), loc="left")
    return simpan(fig, Path(folder) / "korelasi_indikator.png", catatan)


# 7-8. jaringan dan sentralitas kode

def _satuan(segmen, kode=None):
    """Himpunan kode per segmen (sesi + kutipan), dibatasi ke `kode` bila diberikan."""
    s = segmen.dropna(subset=["kode"]).groupby(["sesi", "kutipan"], dropna=False)["kode"].agg(set)
    return s.map(lambda u: u & kode) if kode is not None else s


def jaringan_kode(segmen, bahasa, folder, catatan=None):
    t = _T[bahasa]
    if not {"sesi", "kutipan", "kode"} <= set(segmen.columns):
        return None
    frek = segmen.dropna(subset=["kode"]).groupby("kode").size().sort_values(ascending=False, kind="stable")
    top = set(frek.index[:TOP_JARINGAN])
    G = _graf(_satuan(segmen, top))
    if G.number_of_nodes() < 5:
        return None
    kom = sorted(nx.community.louvain_communities(G, weight="weight", seed=42), key=lambda c: (-len(c), sorted(c)))
    peta = {v: i for i, c in enumerate(kom) for v in c}
    pos = nx.spring_layout(G, weight="weight", seed=42, k=2.4 / len(G) ** 0.5, iterations=400)
    fig, ax = plt.subplots(figsize=(13, 10))
    ax.set_axis_off()
    # hanya sisi terkuat yang digambar; komunitas tetap dihitung dari seluruh sisi
    w = sorted((d["weight"] for *_, d in G.edges(data=True)), reverse=True)
    batas = w[min(len(w), 3 * len(G)) - 1]
    kuat = [(a, b, d["weight"]) for a, b, d in G.edges(data=True) if d["weight"] >= batas]
    for a, b, x in kuat:
        ax.plot(*zip(pos[a], pos[b]), color=SUMBU, alpha=0.3, lw=0.5 + 4 * x / max(w), zorder=1, solid_capstyle="round")
    ukuran = np.array([frek[v] for v in G])
    luas = 60 + 700 * ukuran / ukuran.max()
    ax.scatter(*zip(*(pos[v] for v in G)), s=luas, c=[KATEGORI[peta[v] % len(KATEGORI)] for v in G],
               edgecolors=LATAR, linewidths=1.2, zorder=2)
    xy = np.array([pos[v] for v in G])
    ax.set_xlim(xy[:, 0].min() - 0.25, xy[:, 0].max() + 0.25)
    ax.set_ylim(xy[:, 1].min() - 0.2, xy[:, 1].max() + 0.2)
    naik = 0.035 + 0.0001 * luas
    lab = _label_geser(ax, [(x, y) for x, y in xy], list(G), fontsize=7.5, ha="center", va="center",
                       bbox=dict(boxstyle="round,pad=0.12", fc=LATAR, ec="none", alpha=0.8))
    for l, (x, y), d in zip(lab, xy, naik):
        l.set_position((x, y + d))
    _tolak(fig, ax, lab, xy, np.sqrt(luas) / 2 * fig.dpi / 72)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=9, color=KATEGORI[i % len(KATEGORI)],
                              label=t["kom"].format(i=i + 1, k=len(c))) for i, c in enumerate(kom)],
              loc="upper left", bbox_to_anchor=(1, 1))
    ax.set_title(t["jar"].format(k=len(G), n=int(ukuran.sum())), loc="left")
    return simpan(fig, Path(folder) / "jaringan_kode.png", catatan)


def sentralitas(segmen, bahasa, folder, catatan=None, top=15):
    """Derajat berbobot dan betweenness (graf semua kode) untuk kode teratas menurut derajat berbobot."""
    t = _T[bahasa]
    if not {"sesi", "kutipan", "kode"} <= set(segmen.columns):
        return None
    G = _graf(_satuan(segmen))
    if G.number_of_nodes() < 5:
        return None
    for *_, d in G.edges(data=True):
        d["jarak"] = 1 / d["weight"]  # bobot besar = dekat
    d = pd.DataFrame({"deg": dict(G.degree(weight="weight")), "bet": nx.betweenness_centrality(G, weight="jarak")})
    d = d.sort_values("deg", ascending=False, kind="stable").head(top)
    y = np.arange(len(d))[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, sharey=True, figsize=(9.4, 0.36 * len(d) + 2.2))
    for ax, kol, warna in ((a1, "deg", KATEGORI[0]), (a2, "bet", KATEGORI[1])):
        ax.barh(y, d[kol], color=warna, height=0.65)
        for yi, v in zip(y, d[kol]):
            ax.text(v + d[kol].max() * 0.015, yi, f"{v:.0f}" if kol == "deg" else f"{v:.3f}", va="center", fontsize=8, color=TINTA2)
        ax.set_xlim(0, d[kol].max() * 1.18)
        ax.set_xlabel(t[kol])
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    a1.set_yticks(y, d.index)
    fig.suptitle(t["sen"].format(k=len(d), n=int(segmen["kode"].notna().sum())), x=0.01, y=0.995, ha="left", fontsize=11, fontweight="bold")
    fig.subplots_adjust(top=0.9, wspace=0.08)
    return simpan(fig, Path(folder) / "sentralitas.png", catatan)


# 9. triangulasi

def triangulasi_sebar(rt, segmen, form, bahasa, folder, catatan=None):
    t = _T[bahasa]
    if "kode" not in segmen.columns:
        return None
    n_seg = segmen.dropna(subset=["kode"]).groupby("kode").size()
    if n_seg.empty:  # belum ada segmen KII/FGD (mis. awal turlap di wilayah baru)
        return None
    baris = [(kode, q, persen_positif(rt, q), int(n_seg.get(kode, 0))) for kode, qs in TRIANGULASI.items() for q in qs if q in rt.columns]
    baris = [b for b in baris if np.isfinite(b[2])]
    if len(baris) < 3:
        return None
    kodes = list(dict.fromkeys(b[0] for b in baris))
    fig, ax = plt.subplots(figsize=(11, 8))
    for i, kode in enumerate(kodes):
        pts = [(p, s) for k, _, p, s in baris if k == kode]
        ax.scatter(*zip(*pts), s=52, color=KATEGORI[i % len(KATEGORI)], edgecolors=LATAR, linewidths=0.8, zorder=3, label=kode)
    ax.set_xlim(-4, 120)
    ax.set_xticks(range(0, 101, 20))
    ax.set_ylim(-0.05 * n_seg.max(), n_seg.max() * 1.1)
    lab = _label_geser(ax, [(p, s) for _, _, p, s in baris],
                       [_bungkus(textwrap.shorten(label_tanya(form, q, bahasa).rstrip("."), 52, placeholder="..."), 28) for _, q, _, _ in baris],
                       fontsize=7.5, ha="left", va="center", bbox=dict(boxstyle="round,pad=0.1", fc=LATAR, ec="none", alpha=0.8))
    for l, (_, _, p, s) in zip(lab, baris):
        l.set_position((p + 1.2, s))
    _tolak(fig, ax, lab, [(p, s) for _, _, p, s in baris], [5.5 * fig.dpi / 72] * len(baris))
    ax.set_xlabel(t["tri_x"])
    ax.set_ylabel(t["tri_y"])
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), title=TEKS[bahasa]["kode"], alignment="left")
    ax.set_title(t["tri"].format(r=len(rt), s=int(n_seg.sum())), loc="left")
    return simpan(fig, Path(folder) / "triangulasi_sebar.png", catatan)


def semua(rt, pergi, segmen, form, bahasa, folder, catatan=None):
    """Semua grafik lanjutan ke folder; grafik yang datanya terlalu sedikit dilewati. Kembalikan daftar path PNG."""
    f = Path(folder)
    hasil = [alur_mobilitas(rt, pergi, form, bahasa, f, catatan),
             _batang_pergi(rt, pergi, form, bahasa, f, "c_alasan_kering", "alasan", "alasan_pergi.png", catatan),
             _batang_pergi(rt, pergi, form, bahasa, f, "c_tujuan", "tujuan", "tujuan_pergi.png", catatan),
             adaptasi_kabupaten(rt, form, bahasa, f, catatan), adaptasi_track(rt, form, bahasa, f, catatan),
             kombinasi_adaptasi(rt, form, bahasa, f, catatan), korelasi_indikator(rt, form, bahasa, f, catatan),
             jaringan_kode(segmen, bahasa, f, catatan), sentralitas(segmen, bahasa, f, catatan),
             triangulasi_sebar(rt, segmen, form, bahasa, f, catatan)]
    return [p for p in hasil if p]
