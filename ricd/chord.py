"""Chord diagram relasi antaraktor: busur = aktor, pita = relasi (tebal = jumlah penyebutan).

Dibuat dari data/kualitatif/relasi_aktor_kii.csv yang sama dengan stakeholder.py.
Panggil lewat stakeholder.semua() atau langsung: chord.gambar(rel, aktor, folder).
"""
import math
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.patches import FancyArrowPatch
from matplotlib.path import Path as MPath

from .gaya import KATEGORI, TINTA, TINTA2, NETRAL, simpan

# warna per jenis relasi (sama dengan stakeholder.py JENIS)
JENIS_WARNA = {
    "bantuan":           "#2a78d6",
    "infrastruktur":     "#1baf7a",
    "data":              "#6250d6",
    "koordinasi":        "#8a8f98",
    "rujukan":           "#eb6834",
    "anggaran":          "#eda100",
    "regulasi":          "#e34948",
    "pelatihan":         "#008300",
    "penempatan kerja":  "#008300",
}

# dimensi aktor -> warna busur
DIMENSI_WARNA = {
    "Bahaya dan data":          KATEGORI[0],
    "Akses air":                KATEGORI[2],
    "Perlindungan sosial":      KATEGORI[4],
    "Penghidupan dan kerja":    KATEGORI[1],
    "Perencanaan dan anggaran": KATEGORI[3],
    "Komunitas":                KATEGORI[6],
}

# terjemahan untuk versi EN
DIMENSI_EN = {
    "Bahaya dan data":          "Hazard & data",
    "Akses air":                "Water access",
    "Perlindungan sosial":      "Social protection",
    "Penghidupan dan kerja":    "Livelihood & work",
    "Perencanaan dan anggaran": "Planning & budget",
    "Komunitas":                "Community",
}

JENIS_EN = {
    "bantuan":          "aid",
    "infrastruktur":    "infrastructure",
    "data":             "data",
    "koordinasi":       "coordination",
    "rujukan":          "referral",
    "anggaran":         "budget",
    "regulasi":         "regulation",
    "pelatihan":        "training",
    "penempatan kerja": "job placement",
}

AKTOR_EN = {
    "Warga":                    "Community",
    "Dinsos Kab Bandung":       "Social Affairs – Bandung Regency",
    "Disnaker Kab Bandung":     "Manpower – Bandung Regency",
    "Perusahaan/industri":      "Companies/industry",
    "PDAM Tirta Raharja":       "PDAM Tirta Raharja",
    "Dinsos Kota Bandung":      "Social Affairs – Bandung City",
    "Dinas PUTR Kab Bandung":   "PUTR – Bandung Regency",
    "Desa":                     "Village gov't",
    "BPBD Kab Bandung":         "BPBD – Bandung Regency",
    "CSR/swasta":               "CSR/private",
    "Kelurahan":                "Kelurahan",
    "DKPP KBB":                 "DKPP – West Bandung Regency",
    "Tagana":                   "Tagana",
    "Pemerintah pusat":         "Central gov't",
    "Puskesos":                 "Puskesos",
    "BPBD Kab Bandung":         "BPBD – Bandung Regency",
    "Pemkab Bandung":           "Bandung Regency Gov't",
    "Kecamatan":                "Sub-district",
    "BPS":                      "Statistics (BPS)",
    "BPBD Kota Bandung":        "BPBD – Bandung City",
    "BBWS Citarum":             "BBWS Citarum",
    "TNI/Polri":                "Military/Police",
    "BMKG/BRIN":                "BMKG/BRIN",
    "Bupati Bandung":           "Regent of Bandung",
    "Kemensos":                 "Ministry of Social Affairs",
    "BLK/LPK":                  "Vocational Training Center",
    "Pengelola SPAM desa/RW":   "Village water mgmt",
    "Damkar":                   "Fire dept.",
    "BPJS Ketenagakerjaan":     "BPJS Employment",
    "Dinkes":                   "Health Office",
    "Relawan luar daerah":      "Outside volunteers",
    "Disperkim":                "Housing Office",
    "BKK":                      "BKK",
    "Pemda lain":               "Other local gov't",
    "PJT 2":                    "PJT 2",
    "Badan usaha":              "Business entity",
    "Dinas Pertanian":          "Agriculture Office",
    "Dinsos Provinsi Jabar":    "Social Affairs – West Java Prov.",
    "Gubernur Jabar":           "Governor of West Java",
    "PDAM Tirta Wening":        "PDAM Tirta Wening",
    "DKPP Kota Bandung":        "DKPP – Bandung City",
    "Bapperida":                "Bapperida",
    "Destana":                  "Disaster-resilient village",
    "BUMDes":                   "Village enterprise",
    "Kemnaker":                 "Ministry of Manpower",
    "PSM":                      "PSM",
    "TKSK":                     "TKSK",
    "Kampung Siaga Bencana":    "Disaster-alert neighbourhood",
    "BPBD KBB":                 "BPBD – West Bandung Regency",
    "Dinas PUTR KBB":           "PUTR – West Bandung Regency",
    "Pemkab KBB":               "West Bandung Regency Gov't",
    "Petani":                   "Farmers",
    "Satpol PP":                "Civil service police",
    "Lembaga statistik/ke pendudukan": "Statistics/population agency",
    "Perangkat keuangan daerah":       "Regional finance unit",
    "Disnakersos KBB":                 "Manpower & Social – West Bandung",
    "Pemda Jabar":              "West Java Provincial Gov't",
}

SUMBER = "Sumber: notulen dan kodifikasi KII Oktober–November 2026."
SUMBER_EN = "Source: KII notes and coding, October–November 2026."


def _bezier_pita(theta1_start, theta1_end, theta2_start, theta2_end, R=1.0, alpha=0.55):
    """Gambar pita chord sebagai dua kurva Bezier kubik yang terhubung."""
    def _ctrl(a, b, r=0.0):
        mid = (a + b) / 2
        return np.array([r * math.cos(mid), r * math.sin(mid)])

    pts = []
    for a, b in [(theta1_start, theta1_end), (theta2_start, theta2_end)]:
        mid = (a + b) / 2
        pts.append(np.array([R * math.cos(mid), R * math.sin(mid)]))

    p1s = np.array([R * math.cos(theta1_start), R * math.sin(theta1_start)])
    p1e = np.array([R * math.cos(theta1_end),   R * math.sin(theta1_end)])
    p2s = np.array([R * math.cos(theta2_start), R * math.sin(theta2_start)])
    p2e = np.array([R * math.cos(theta2_end),   R * math.sin(theta2_end)])
    c   = np.array([0.0, 0.0])

    verts = [p1s, c * alpha, c * alpha, p2e,
             p2e, p2s, p2s, c * alpha, c * alpha, p1e,
             p1e, p1s, p1s]
    codes = [MPath.MOVETO,
             MPath.CURVE4, MPath.CURVE4, MPath.CURVE4,
             MPath.LINETO,
             MPath.CURVE4, MPath.CURVE4, MPath.CURVE4,
             MPath.LINETO,
             MPath.CURVE4, MPath.CURVE4, MPath.CURVE4,
             MPath.CLOSEPOLY]
    return MPath(verts, codes)


def gambar(rel_df, aktor_df, path, bahasa="id"):
    """Chord diagram dari DataFrame relasi.

    Parameters
    ----------
    rel_df   : DataFrame dengan kolom asal, tujuan, jenis
    aktor_df : DataFrame dengan kolom aktor, dimensi
    path     : Path output PNG
    bahasa   : 'id' atau 'en'
    """
    en = bahasa == "en"

    # -- filter: buang hipotetis, ambil top-N aktor supaya terbaca --------
    rel = rel_df[rel_df["hipotetis"].astype(str).str.lower() != "true"].copy()

    frek = pd.concat([rel["asal"], rel["tujuan"]]).value_counts()
    TOP = 20
    top_aktor = frek.head(TOP).index.tolist()
    rel = rel[rel["asal"].isin(top_aktor) & rel["tujuan"].isin(top_aktor)]

    # matriks bobot: rel[asal][tujuan] = jumlah
    mat = pd.crosstab(rel["asal"], rel["tujuan"]).reindex(index=top_aktor, columns=top_aktor, fill_value=0)

    # urutan: kelompokkan per dimensi
    dim_map = aktor_df.set_index("aktor")["dimensi"].to_dict()
    urutan_dim = list(DIMENSI_WARNA)
    top_aktor.sort(key=lambda a: (urutan_dim.index(dim_map.get(a, urutan_dim[-1])),
                                  -frek.get(a, 0)))
    mat = mat.reindex(index=top_aktor, columns=top_aktor, fill_value=0)

    n = len(top_aktor)
    total = mat.values.sum()
    if total == 0:
        return None

    # -- sudut tiap aktor --------------------------------------------------
    GAP = 0.012        # celah antar busur (radian)
    total_bobot = mat.sum(axis=1) + mat.sum(axis=0)  # in+out per aktor
    total_bobot = total_bobot.reindex(top_aktor).fillna(1).clip(lower=1)
    total_sudut = 2 * math.pi - n * GAP
    sudut_aktor = (total_bobot / total_bobot.sum() * total_sudut).values

    start = []
    cur = math.pi / 2  # mulai dari atas
    for s in sudut_aktor:
        start.append(cur)
        cur += s + GAP
    start = np.array(start)
    end = start + sudut_aktor

    # sub-sudut per pasangan di dalam busur aktor
    # ptr[i] = posisi pointer saat ini di busur aktor i
    ptr = start.copy()
    sub = {}  # sub[(i,j)] = (theta_start, theta_end) di busur i untuk relasi ke j
    for i, ai in enumerate(top_aktor):
        total_i = total_bobot[ai]
        span_i  = sudut_aktor[i]
        for j, aj in enumerate(top_aktor):
            w = mat.loc[ai, aj] + mat.loc[aj, ai]
            if w == 0:
                continue
            frac = (mat.loc[ai, aj] + mat.loc[aj, ai]) / (2 * total_i)
            dtheta = frac * span_i
            sub[(i, j)] = (ptr[i], ptr[i] + dtheta)
            ptr[i] += dtheta

    # -- gambar ------------------------------------------------------------
    R_arc = 1.0
    R_lbl = 1.13
    fig, ax = plt.subplots(figsize=(16, 16), facecolor="white")
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.55, 1.55)

    # pita (chord)
    digambar = set()
    for i, ai in enumerate(top_aktor):
        for j, aj in enumerate(top_aktor):
            if i >= j:
                continue
            if (i, j) in digambar or mat.loc[ai, aj] + mat.loc[aj, ai] == 0:
                continue
            if (i, j) not in sub or (j, i) not in sub:
                continue
            # warna: jenis relasi dominan antara ai dan aj
            sub_rel = rel[((rel["asal"] == ai) & (rel["tujuan"] == aj)) |
                          ((rel["asal"] == aj) & (rel["tujuan"] == ai))]
            jenis_dom = sub_rel["jenis"].mode().iloc[0] if len(sub_rel) else "koordinasi"
            warna_pita = to_rgba(JENIS_WARNA.get(jenis_dom, NETRAL), alpha=0.45)

            path_pita = _bezier_pita(sub[(i, j)][0], sub[(i, j)][1],
                                     sub[(j, i)][0], sub[(j, i)][1], R=R_arc)
            patch = mpatches.PathPatch(path_pita, facecolor=warna_pita,
                                       edgecolor="none", zorder=1)
            ax.add_patch(patch)
            digambar.add((i, j))

    # busur aktor
    for i, ai in enumerate(top_aktor):
        dim = dim_map.get(ai, list(DIMENSI_WARNA)[-1])
        warna = DIMENSI_WARNA.get(dim, "#888888")
        thetas = np.linspace(start[i], end[i], 60)
        xs_out = np.cos(thetas) * (R_arc + 0.045)
        xs_in  = np.cos(thetas) * R_arc
        ys_out = np.sin(thetas) * (R_arc + 0.045)
        ys_in  = np.sin(thetas) * R_arc
        verts = (list(zip(xs_out, ys_out)) +
                 list(zip(xs_in[::-1], ys_in[::-1])))
        poly = plt.Polygon(verts, closed=True, color=warna, zorder=3)
        ax.add_patch(poly)

        # label aktor
        mid_theta = (start[i] + end[i]) / 2
        lx = R_lbl * math.cos(mid_theta)
        ly = R_lbl * math.sin(mid_theta)
        ha = "left" if math.cos(mid_theta) > 0.1 else ("right" if math.cos(mid_theta) < -0.1 else "center")
        nama = ai
        if en:
            nama = AKTOR_EN.get(ai, ai)
        rot = math.degrees(mid_theta)
        if 90 < rot % 360 < 270:
            rot += 180
        ax.text(lx, ly, nama, ha=ha, va="center", fontsize=7.5,
                color=TINTA, rotation=rot, rotation_mode="anchor",
                fontweight="bold" if frek.get(ai, 0) >= 20 else "normal")

    # -- legenda jenis relasi ----------------------------------------------
    items_jenis = [(j if not en else JENIS_EN.get(j, j), c)
                   for j, c in JENIS_WARNA.items() if j != "penempatan kerja"]
    handles = [mpatches.Patch(color=c, alpha=0.7, label=lb) for lb, c in items_jenis]
    ax.legend(handles=handles,
              title="Jenis relasi (warna pita)" if not en else "Relation type (ribbon colour)",
              loc="lower center", bbox_to_anchor=(0.5, -0.04),
              ncol=4, fontsize=9, title_fontsize=10, frameon=False)

    # -- legenda dimensi (busur) -------------------------------------------
    dim_items = [(d if not en else DIMENSI_EN.get(d, d), c)
                 for d, c in DIMENSI_WARNA.items()]
    handles2 = [mpatches.Patch(color=c, label=lb) for lb, c in dim_items]
    ax.legend(handles=handles2,
              title="Dimensi RICD (warna busur)" if not en else "RICD dimension (arc colour)",
              loc="upper center", bbox_to_anchor=(0.5, 1.04),
              ncol=3, fontsize=9, title_fontsize=10, frameon=False)

    # dua legenda → tambahkan manual
    leg1 = ax.get_legend()
    ax.add_artist(leg1)
    ax.legend(handles=handles,
              title="Jenis relasi (warna pita)" if not en else "Relation type (ribbon colour)",
              loc="lower center", bbox_to_anchor=(0.5, -0.04),
              ncol=4, fontsize=9, title_fontsize=10, frameon=False)

    judul = ("Chord diagram relasi antaraktor kunci, Bandung Raya\n"
             "Busur = aktor (warna: dimensi RICD utama); pita = relasi (warna: jenis dominan; tebal: jumlah penyebutan)")
    if en:
        judul = ("Chord diagram of key actor relations, Bandung Raya\n"
                 "Arc = actor (colour: main RICD dimension); ribbon = relation (colour: dominant type; width: frequency)")
    ax.set_title(judul, fontsize=12, fontweight="bold", pad=55, loc="center", color=TINTA)

    sumber = SUMBER_EN if en else SUMBER
    return simpan(fig, path, sumber)

