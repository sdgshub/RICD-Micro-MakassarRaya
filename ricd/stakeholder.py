"""Stakeholder mapping dari KII: peta aktor, peran per dimensi RICD dan fase bencana, jaringan relasi, dan kerangka kausal.

Masukan di data/kualitatif/ (tidak di-commit, sama seperti Kodifikasi*.xlsx):
- aktor_kii.csv        peran aktor, tingkat, peran utama (dimensi), kode dimensi RICD (B/P/V/K), kegiatan per fase
- relasi_aktor_kii.csv relasi antaraktor yang disebut narasumber (dibuat oleh diagram.py di folder KII tambahan)
- alur_teknis_kii.dot  alur permohonan dan penyaluran bantuan (Graphviz)
Gambar Graphviz butuh program `dot`; bila tidak ada, gambar itu dilewati. Label hanya bahasa Indonesia.
"""
import shutil
import subprocess
import textwrap
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from .analysis import persen_positif
from . import label_en
from .config import QUAL_DIRS
from .gaya import KATEGORI, NETRAL, SEKUENSIAL, TINTA, TINTA2, plt, simpan
from .qualitative import heatmap

DIMENSI = ["Bahaya dan data", "Akses air", "Perlindungan sosial", "Penghidupan dan kerja", "Perencanaan dan anggaran", "Komunitas"]
WARNA = dict(zip(DIMENSI, KATEGORI))
RICD = {"B": "Bahaya", "P": "Keterpaparan", "V": "Kerentanan", "K": "Kapasitas"}  # empat dimensi RICD menurut ToR wawancara instansi
TINGKAT = ["Pusat dan provinsi", "Kabupaten/kota", "Kecamatan dan desa", "Komunitas dan swasta"]
JENIS = {"bantuan": "#2a78d6", "infrastruktur": "#1baf7a", "data": "#6250d6", "koordinasi": "#8a8f98", "rujukan": "#eb6834",
         "anggaran": "#eda100", "regulasi": "#e34948", "pelatihan": "#008300", "penempatan kerja": "#008300"}
SUMBER_DAYA = {"regulasi": 3, "anggaran": 3, "infrastruktur": 2, "bantuan": 2, "pelatihan": 2, "penempatan kerja": 2}
FASE = ["pra-bencana", "tanggap darurat", "pasca-bencana", "rutin"]
# kode codebook -> dimensi RICD; shortcut: pemetaan tim, bukan bagian codebook; ubah di sini bila codebook berubah
KODE_RICD = {
    "Bahaya": ["BAHAYA-LAIN", "TEMPORAL", "SPASIAL", "PENYEBAB", "DEF"],
    "Keterpaparan": ["SUMBER-AIR", "PEMBAGIAN-AIR", "BARU-KUALITAS-AIR", "BARU-DAMPAK-PRODUKSI-PDAM", "BARU-CAKUPAN-LAYANAN-AIR",
                     "BARU-KEHILANGAN-AIR"],
    "Kerentanan": ["DAMPAK-PENGHIDUPAN", "DAMPAK-PANGAN", "DAMPAK-KESEHATAN", "KELOMPOK-TERDAMPAK", "RELASI-KUASA",
                   "BARU-PENGANGGURAN", "BARU-GUNCANGAN-EKONOMI"],
    "Kapasitas": ["KELEMBAGAAN", "KEBIJAKAN", "BANTUAN", "PRAKTIK", "PERUBAHAN-PRAKTIK", "PROGRAM-LAIN", "TANTANGAN", "HARAPAN",
                  "BARU-PELATIHAN-KERJA", "BARU-PENEMPATAN-KERJA", "BARU-KAPASITAS-KELEMBAGAAN", "BARU-INOVASI-DIGITAL",
                  "BARU-KESIAPSIAGAAN-WARGA", "BARU-SARANA-PRASARANA"],
    "Mobilitas": ["MOBILITAS"],
}
SUMBER = "Sumber: notulen dan kodifikasi KII Oktober sampai November 2026; sheet KII Excel tim."


def _baca(nama):
    f = next((Path(d) / nama for d in QUAL_DIRS if (Path(d) / nama).exists()), None)
    return f


def muat():
    """(aktor, relasi); None bila berkas belum ada."""
    a, r = _baca("aktor_kii.csv"), _baca("relasi_aktor_kii.csv")
    if not (a and r):
        return None, None
    rel = pd.read_csv(r)
    rel["fase"] = rel["fase"].astype(str).str.lower().map(lambda f: next((x for x in FASE if x in f), "rutin"))
    return pd.read_csv(a, dtype=str).fillna(""), rel


def _dot(sumber, path):
    if not shutil.which("dot"):
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    sumber = label_en.dot(sumber, path)
    for ext in ("png", "svg"):
        subprocess.run(["dot", f"-T{ext}", "-Gdpi=200", "-o", str(path.with_suffix(f".{ext}"))], input=sumber.encode(), check=True)
    return path


def _esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _bungkus(s, n, maks=4):
    return "\n".join(textwrap.wrap(str(s), n)[:maks])


def _label(ax, xy, teks, ukuran=8, warna=TINTA):
    """Label dekat titik tanpa saling menimpa: coba 8 arah, pakai arah pertama yang tidak bertabrakan dengan label
    sebelumnya. Panggil dengan titik terpenting lebih dulu supaya labelnya mendapat posisi terbaik."""
    r = ax.figure.canvas.get_renderer()
    arah = [(6, 5, "left", "bottom"), (6, -5, "left", "top"), (-6, 5, "right", "bottom"), (-6, -5, "right", "top"),
            (0, 9, "center", "bottom"), (0, -9, "center", "top"), (11, 0, "left", "center"), (-11, 0, "right", "center"),
            (14, 14, "left", "bottom"), (-14, -14, "right", "top")]
    kotak = []
    for (x, y), t in zip(xy, teks):
        for dx, dy, ha, va in arah:
            a = ax.annotate(t, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=ukuran, color=warna)
            b = a.get_window_extent(r).expanded(1.04, 1.1)
            if not any(b.overlaps(k) for k in kotak):
                break
            a.remove()
        else:  # semua arah bertabrakan: pakai arah pertama dengan garis penunjuk
            a = ax.annotate(t, (x, y), xytext=(18, 18), textcoords="offset points", fontsize=ukuran, color=warna,
                            arrowprops={"arrowstyle": "-", "color": NETRAL, "lw": 0.6})
            b = a.get_window_extent(r)
        kotak.append(b)


def graf(rel):
    """DiGraph berbobot jumlah penyebutan; atribut jenis = jenis relasi terbanyak."""
    G = nx.DiGraph()
    for (u, v), g in rel.groupby(["asal", "tujuan"]):
        G.add_edge(u, v, weight=len(g), jenis=g["jenis"].mode().iloc[0])
    return G


# ---------- 1. peta berlapis: kartu peran per tingkat ----------

def peta_berlapis(aktor, rel, path, kolom=5):
    """Kartu aktor inti per tingkat: nama, peran yang disebut narasumber, dimensi RICD, dan kaitannya. Relasi antaraktor
    tidak digambar di sini supaya terbaca; lihat gambar jaringan dan actor network."""
    a = aktor[aktor["inti"].eq("ya")]
    W, kiri, lebar, celah = 20.0, 0.3, 3.75, 0.18
    kartu, y = [], 1.3
    for t in TINGKAT:
        g = a[a["tingkat"] == t]
        if g.empty:
            continue
        kartu.append(("pita", t, y))
        y += 0.45
        for i in range(0, len(g), kolom):
            baris = []
            for r in g.iloc[i:i + kolom].itertuples():
                isi = [x for p in r.peran.split("; ") for x in textwrap.wrap("- " + p, 46)]
                ricd = textwrap.wrap("RICD: " + ", ".join(RICD[x] for x in r.ricd.split()), 46)
                kait = textwrap.wrap(r.kaitan_ricd, 50)
                baris.append((r, isi, ricd, kait, 0.42 + 0.19 * (len(isi) + len(ricd) + len(kait)) + 0.12))
            tinggi = max(b[-1] for b in baris)
            for k, (r, isi, ricd, kait, _) in enumerate(baris):
                kartu.append(("kartu", (r, isi, ricd, kait, tinggi), (kiri + k * (lebar + celah), y)))
            y += tinggi + celah
        y += 0.25
    fig, ax = plt.subplots(figsize=(W, y))  # 1 unit sumbu = 1 inci, supaya jarak baris teks tetap
    ax.set_xlim(0, W)
    ax.set_ylim(y, 0)
    ax.axis("off")
    ax.text(kiri, 0.35, "Peta pemangku kepentingan kekeringan dan mobilitas penduduk, Makassar Raya", fontsize=16, fontweight="bold", va="top")
    ax.text(kiri, 0.8, "Peran tiap aktor (dari KII) dan dimensi RICD yang dipengaruhinya. Warna kepala kartu: peran utama.",
            fontsize=11, color=TINTA2, va="top")
    for j, (nama, c) in enumerate(WARNA.items()):
        ax.add_patch(plt.Rectangle((12.9 + (j % 3) * 2.4, 0.22 + (j // 3) * 0.42), 0.32, 0.26, color=c))
        ax.text(13.3 + (j % 3) * 2.4, 0.35 + (j // 3) * 0.42, nama, fontsize=10, va="center")
    for jenis, isi, pos in kartu:
        if jenis == "pita":
            ax.add_patch(plt.Rectangle((0.1, pos - 0.05), W - 0.2, 0.36, color="#EEF0F3"))
            ax.text(kiri, pos + 0.13, isi, fontsize=13, fontweight="bold", va="center", color=TINTA)
            continue
        r, baris, ricd, kait, h = isi
        x0, y0 = pos
        w = WARNA.get(r.dimensi, "#888888")
        ax.add_patch(plt.Rectangle((x0, y0), lebar, h, facecolor="white", edgecolor=w, lw=1.6))
        ax.add_patch(plt.Rectangle((x0, y0), lebar, 0.38, color=w))
        ax.text(x0 + 0.1, y0 + 0.19, r.aktor, color="white", fontsize=11, fontweight="bold", va="center")
        yy = y0 + 0.5
        for t in baris:
            ax.text(x0 + 0.1, yy, t, fontsize=9, va="top", color=TINTA)
            yy += 0.19
        for t in ricd:
            ax.text(x0 + 0.1, yy, t, fontsize=9, va="top", color=w, fontweight="bold")
            yy += 0.19
        for t in kait:
            ax.text(x0 + 0.1, yy, t, fontsize=8.5, va="top", color=TINTA2, style="italic")
            yy += 0.19
    return simpan(fig, path, SUMBER)


# ---------- 2. peta lapis (onion): rumah tangga di pusat, cincin = tingkat, sektor = peran ----------

def peta_lapis(aktor, rel, path):
    deg = pd.concat([rel["asal"], rel["tujuan"]]).value_counts()
    a = aktor[aktor["aktor"].isin(deg.index) | aktor["inti"].eq("ya")].copy()
    a["deg"] = a["aktor"].map(deg).fillna(0)
    jari = {"Komunitas dan swasta": 1.0, "Kecamatan dan desa": 2.0, "Kabupaten/kota": 3.0, "Pusat dan provinsi": 4.0}
    fig, ax = plt.subplots(figsize=(12, 12), layout="constrained")
    ax.set_aspect("equal")
    ax.axis("off")
    for t, r in jari.items():
        ax.add_patch(plt.Circle((0, 0), r + 0.5, fill=False, color="#D5D8DE", lw=1))
        ax.text(0, r + 0.42, t, ha="center", va="top", fontsize=9, color=TINTA2, fontweight="bold")
    ax.add_patch(plt.Circle((0, 0), 0.5, color="#E9ECF0"))
    ax.text(0, 0, "Rumah tangga\nterdampak\nkekeringan", ha="center", va="center", fontsize=9, fontweight="bold", color=TINTA)
    sektor = 2 * np.pi / len(DIMENSI)
    for k, dim in enumerate(DIMENSI):  # garis batas sektor dan nama peran di tepi
        sudut = np.pi / 2 - k * sektor
        ax.plot([0.5 * np.cos(sudut - sektor / 2), 4.5 * np.cos(sudut - sektor / 2)],
                [0.5 * np.sin(sudut - sektor / 2), 4.5 * np.sin(sudut - sektor / 2)], color="#EEF0F3", lw=1, zorder=0)
        ax.text(4.85 * np.cos(sudut), 4.85 * np.sin(sudut), dim, ha="center", va="center", fontsize=10, fontweight="bold",
                color=WARNA[dim])
    for (t, dim), g in a.groupby(["tingkat", "dimensi"]):
        if t not in jari or dim not in DIMENSI:
            continue
        pusat = np.pi / 2 - DIMENSI.index(dim) * sektor
        sebar = np.linspace(-sektor * 0.35, sektor * 0.35, len(g)) if len(g) > 1 else [0]
        for (_, r), d in zip(g.iterrows(), sebar):
            x, y = jari[t] * np.cos(pusat + d), jari[t] * np.sin(pusat + d)
            ax.scatter(x, y, s=60 + 25 * r["deg"], color=WARNA[dim], edgecolor="white", zorder=3)
            ax.text(x, y - 0.13 - 0.004 * r["deg"], _bungkus(r["aktor"], 16, 2), ha="center", va="top", fontsize=7.5, color=TINTA, zorder=4)
    ax.set_xlim(-5.4, 5.4)
    ax.set_ylim(-5.4, 5.4)
    ax.set_title("Peta lapis pemangku kepentingan: tingkat (cincin) dan peran utama (sektor)", loc="left")
    return simpan(fig, path, "Ukuran titik: jumlah relasi yang disebut narasumber. " + SUMBER)


# ---------- 3. matriks peran x dimensi RICD x fase ----------

def matriks_peran(aktor, path):
    fase = ["pra_bencana", "tanggap_darurat", "pasca_bencana"]
    judul = ["Pra-bencana / rutin", "Tanggap darurat", "Pasca-bencana / pemulihan"]
    a = aktor[aktor["matriks"].eq("ya")].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(15, 0.62 * len(a) + 1.8), layout="constrained")
    x0 = 1 + 0.32 * len(RICD)
    ax.set_xlim(0, x0 + len(fase))
    ax.set_ylim(len(a), -1.0)
    ax.axis("off")
    for j, t in enumerate(judul):
        ax.text(x0 + 0.5 + j, -0.45, t, ha="center", va="center", fontsize=10, fontweight="bold")
    for k, nama in enumerate(RICD.values()):
        ax.text(1.16 + 0.32 * k, -0.45, nama, ha="center", va="center", fontsize=8, fontweight="bold", rotation=35)
    for i, r in a.iterrows():
        w = WARNA.get(r["dimensi"], "#888")
        ax.add_patch(plt.Rectangle((0.02, i + 0.06), 0.96, 0.88, color=w))
        ax.text(0.5, i + 0.5, r["aktor"], ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        for k, kode in enumerate(RICD):
            ada = kode in r["ricd"].split()
            ax.plot(1.16 + 0.32 * k, i + 0.5, "o", ms=9 if ada else 4, color=w if ada else "#D5D8DE")
        for j, f in enumerate(fase):
            ax.add_patch(plt.Rectangle((x0 + 0.02 + j, i + 0.06), 0.96, 0.88, color=w, alpha=0.14 if r[f] else 0.03))
            ax.text(x0 + 0.5 + j, i + 0.5, _bungkus(r[f], 46), ha="center", va="center", fontsize=7.5, color=TINTA)
    ax.set_title("Kaitan aktor dengan dimensi RICD dan perannya menurut fase bencana kekeringan", loc="left", fontsize=12)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in WARNA.values()], list(WARNA), loc="outside upper right", ncol=3,
               fontsize=8, title="Warna: peran utama aktor")
    return simpan(fig, path, "Titik besar: aktor memengaruhi atau menyediakan data untuk dimensi itu (interpretasi tim). " + SUMBER)


# ---------- 4. peta pengaruh dan keterlibatan (proksi dari relasi) ----------

def pengaruh_keterlibatan(aktor, rel, path):
    """x = keterlibatan (jumlah relasi masuk dan keluar); y = kendali sumber daya (skor relasi keluar bertipe regulasi,
    anggaran, infrastruktur, bantuan, pelatihan, dibagi jumlah relasi aktor). Garis kuadran di median aktor inti."""
    terlibat = pd.concat([rel["asal"], rel["tujuan"]]).value_counts()
    kendali = rel.assign(s=rel["jenis"].map(SUMBER_DAYA).fillna(0)).groupby("asal")["s"].sum().reindex(terlibat.index, fill_value=0)
    d = pd.DataFrame({"x": terlibat, "y": kendali / terlibat})
    d = d[d["x"] >= 3]
    dim = aktor.set_index("aktor")["dimensi"]
    fig, ax = plt.subplots(figsize=(12, 8.5), layout="constrained")
    mx, my = d["x"].median(), d["y"].median()
    ax.axvline(mx, color=NETRAL, lw=1, ls="--")
    ax.axhline(my, color=NETRAL, lw=1, ls="--")
    for tx, ty, t in ((0.99, 0.98, "Pengaruh tinggi, keterlibatan tinggi:\nlibatkan erat"),
                      (0.01, 0.98, "Pengaruh tinggi, keterlibatan rendah:\njaga dukungan"),
                      (0.99, 0.02, "Pengaruh rendah, keterlibatan tinggi:\nberi informasi dan dengarkan"),
                      (0.01, 0.02, "Pengaruh rendah, keterlibatan rendah:\npantau")):
        ax.text(tx, ty, t, transform=ax.transAxes, ha="right" if tx > 0.5 else "left", va="top" if ty > 0.5 else "bottom",
                fontsize=9, color=TINTA2, style="italic")
    for n, r in d.iterrows():
        ax.scatter(r["x"], r["y"], s=50 + 12 * r["x"], color=WARNA.get(dim.get(n), "#999999"), edgecolor="white", zorder=3)
    ax.set_xscale("log")
    ax.set_xticks([3, 5, 10, 20, 40], ["3", "5", "10", "20", "40"])
    ax.minorticks_off()
    ax.set_xlabel("Keterlibatan: jumlah relasi yang disebut narasumber (skala log)")
    ax.set_ylabel("Kendali sumber daya: skor relasi keluar (regulasi, anggaran, infrastruktur, bantuan) per relasi")
    ax.set_title("Peta pengaruh dan keterlibatan pemangku kepentingan (proksi dari relasi KII)", loc="left")
    ax.set_ylim(-0.5, d["y"].max() * 1.15 + 0.2)  # ruang label kuadran di sudut bawah dan atas
    fig.canvas.draw()
    urut = d.sort_values("x", ascending=False)
    _label(ax, list(zip(urut["x"], urut["y"])), list(urut.index), ukuran=9)
    hand = [plt.Line2D([], [], marker="o", ls="", color=c, markersize=8) for c in [*WARNA.values(), "#999999"]]
    fig.legend(hand, [*WARNA, "Lainnya"], loc="outside upper right", ncol=4, fontsize=8)
    return simpan(fig, path, "Aktor dengan minimal 3 relasi. Skor: regulasi dan anggaran 3, infrastruktur, bantuan, pelatihan 2, lainnya 0. "
                             + SUMBER)


# ---------- 5. instansi x dimensi RICD dari segmen berkode ----------

def instansi_ricd(segmen, path):
    peta = {k: d for d, ks in KODE_RICD.items() for k in ks}
    s = segmen[segmen["jenis"].eq("KII")].assign(dim=lambda x: x["kode"].map(peta)).dropna(subset=["dim"])
    if s.empty:
        return None
    m = pd.crosstab(s["sesi"].str.removeprefix("KII-"), s["dim"]).reindex(columns=list(KODE_RICD), fill_value=0)
    n = m.sum(axis=1)
    m = (m.div(n, axis=0) * 100).round(0)
    m.index = [f"{i} (n={k})" for i, k in zip(m.index, n)]
    m.index.name, m.columns.name = "Sesi KII (n = penerapan kode)", "Dimensi RICD"
    return heatmap(m, "Fokus tiap instansi pada dimensi RICD (% penerapan kode dalam sesi KII)", path,
                   "Pemetaan kode ke dimensi RICD: stakeholder.KODE_RICD. " + SUMBER, maks_baris=len(m), rotasi=0)


# ---------- 6. komunitas jaringan dan sentralitas ----------

def jaringan(aktor, rel, path, folder_csv):
    G = graf(rel)
    U = nx.Graph()
    for u, v, w in G.edges(data="weight"):
        U.add_edge(u, v, weight=U.get_edge_data(u, v, {"weight": 0})["weight"] + w)
    kom = nx.community.greedy_modularity_communities(U, weight="weight")
    Q = nx.community.modularity(U, kom, weight="weight")
    nomor = {n: i for i, c in enumerate(kom) for n in c}
    s = pd.DataFrame({"degree": dict(U.degree()), "masuk": dict(G.in_degree()), "keluar": dict(G.out_degree()),
                      "betweenness": nx.betweenness_centrality(U, normalized=True),
                      "eigenvector": nx.eigenvector_centrality(U, max_iter=2000, weight="weight"),
                      "komunitas": pd.Series(nomor) + 1}).sort_values("betweenness", ascending=False)
    folder_csv.mkdir(parents=True, exist_ok=True)
    s.round(3).to_csv(folder_csv / "sentralitas_aktor.csv", index_label="aktor")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(20, 10), layout="constrained", width_ratios=[1.7, 1])
    # tiap komunitas di lingkarannya sendiri; pusat komunitas di lingkaran besar, anggota diurut menurut degree
    pos, R = {}, 3.4
    for i, c in enumerate(kom):
        cx, cy = (R * np.cos(2 * np.pi * i / len(kom) + np.pi / 2), R * np.sin(2 * np.pi * i / len(kom) + np.pi / 2)) if len(kom) > 1 else (0, 0)
        anggota = sorted(c, key=lambda n: -U.degree(n))
        r0 = 0.5 + 0.09 * len(anggota)
        pos[anggota[0]] = (cx, cy)
        for k, n in enumerate(anggota[1:]):
            sud = 2 * np.pi * k / max(len(anggota) - 1, 1)
            pos[n] = (cx + r0 * np.cos(sud), cy + r0 * np.sin(sud))
        ax.text(cx, cy + r0 + 0.45, f"Komunitas {i + 1}", ha="center", fontsize=11, fontweight="bold", color=KATEGORI[i % len(KATEGORI)])
    for u, v, w in U.edges(data="weight"):
        sama = nomor[u] == nomor[v]
        ax.plot(*zip(pos[u], pos[v]), color="#AEB4BE" if sama else "#DDE0E5", lw=0.5 + 0.3 * min(w, 8), zorder=1)
    for n in U.nodes():
        ax.scatter(*pos[n], s=90 + 60 * U.degree(n), color=KATEGORI[nomor[n] % len(KATEGORI)], edgecolor="white", zorder=3)
    ax.set_aspect("equal")
    ax.margins(0.06, 0.1)
    ax.axis("off")
    ax.set_title(f"Komunitas aktor (greedy modularity, Q = {Q:.2f}; {len(kom)} komunitas)\nGaris tua: relasi dalam komunitas; ukuran titik: jumlah relasi",
                 loc="left", pad=28)
    fig.canvas.draw()
    urut = sorted(U.nodes(), key=lambda n: -U.degree(n))
    _label(ax, [pos[n] for n in urut], urut, ukuran=8)
    top = s.head(15).iloc[::-1]
    bx.barh(top.index, top["betweenness"], color=[KATEGORI[(int(k) - 1) % len(KATEGORI)] for k in top["komunitas"]])
    bx.tick_params(axis="y", labelsize=10)
    for y, (b, d) in enumerate(zip(top["betweenness"], top["degree"])):
        bx.text(b, y, f"  {b:.2f} (degree {d})", va="center", fontsize=8, color=TINTA2)
    bx.set_xlim(0, top["betweenness"].max() * 1.45 + 1e-9)
    bx.set_xlabel("Betweenness centrality (dinormalisasi)")
    bx.set_title("Aktor penghubung: 15 teratas", loc="left")
    return simpan(fig, path, f"{G.number_of_nodes()} aktor, {G.number_of_edges()} relasi berarah, {len(rel)} penyebutan; "
                             "warna = komunitas. Relasi hipotetis tidak dihitung. " + SUMBER)


# ---------- 7. actor network instansi kunci ----------

INSTANSI_KUNCI = ("Dinsos Kab Bandung", "Dinsos Kota Bandung", "BPBD Kab Bandung", "Dinas PUTR Kab Bandung", "PDAM Tirta Raharja",
                  "Disnaker Kab Bandung", "DKPP KBB")


def ego(rel, path, pusat=INSTANSI_KUNCI):
    G = graf(rel)
    pusat = [p for p in pusat if p in G]
    if not pusat:
        return None
    kol = 3
    fig, axs = plt.subplots(int(np.ceil(len(pusat) / kol)), kol, figsize=(21, 6.8 * np.ceil(len(pusat) / kol)), layout="constrained")
    for ax, p in zip(np.ravel(axs), pusat):
        tetangga = sorted(set(G.successors(p)) | set(G.predecessors(p)))
        sudut = np.linspace(0, 2 * np.pi, len(tetangga), endpoint=False)
        pos = {p: (0, 0), **{t: (np.cos(a), np.sin(a)) for t, a in zip(tetangga, sudut)}}
        for u, v, d in G.edges(data=True):
            if p in (u, v):
                ax.annotate("", xy=pos[v], xytext=pos[u], arrowprops={"arrowstyle": "-|>", "color": JENIS.get(d["jenis"], NETRAL),
                            "lw": 0.8 + 0.5 * min(d["weight"], 6), "shrinkA": 14, "shrinkB": 14, "connectionstyle": "arc3,rad=0.08"})
        ax.scatter(0, 0, s=900, color=TINTA, zorder=3)
        for k, t in enumerate(tetangga):
            x, y = pos[t]
            ax.scatter(x, y, s=120, color="white", edgecolor=TINTA2, zorder=3)
            jauh = 1.12 + 0.14 * (k % 2)  # selang-seling jarak supaya label bertetangga tidak berdempet
            ax.text(x * jauh, y * jauh, _bungkus(t, 16 if abs(x) < 0.3 else 20, 2), va="center", fontsize=9.5,
                    ha="left" if x > 0.3 else "right" if x < -0.3 else "center")
        ax.set_xlim(-1.8, 1.8)
        ax.set_ylim(-1.45, 1.45)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{p}\n{G.in_degree(p)} relasi masuk, {G.out_degree(p)} keluar", loc="center", fontsize=12, fontweight="bold")
    for ax in np.ravel(axs)[len(pusat):]:
        ax.axis("off")
    hand = [plt.Line2D([], [], color=c, lw=2.5) for k, c in JENIS.items() if k != "penempatan kerja"]
    fig.legend(hand, [k for k in JENIS if k != "penempatan kerja"], loc="outside upper center", ncol=8, fontsize=10,
               title="Actor network instansi kunci: siapa memberi dan menerima apa. Warna = jenis relasi; panah dari pemberi ke penerima",
               title_fontproperties={"weight": "bold", "size": 13}, frameon=False)
    return simpan(fig, path, "Panah dari pemberi ke penerima; tebal = makin sering disebut. " + SUMBER)


# ---------- 8. jenis relasi x fase ----------

def jenis_fase(rel, path):
    m = pd.crosstab(rel["jenis"], rel["fase"]).reindex(columns=[f for f in FASE if f in set(rel["fase"])])
    m.index.name, m.columns.name = "Jenis relasi", "Fase"
    return heatmap(m, "Jenis relasi antaraktor menurut fase bencana (jumlah penyebutan)", path, SUMBER, maks_baris=len(m), rotasi=0)


# ---------- 9-10. alur teknis dan kerangka kausal (Graphviz) ----------

def alur_teknis(path):
    f = _baca("alur_teknis_kii.dot")
    return _dot(f.read_text(encoding="utf-8"), path) if f else None


def kerangka_kausal(rt, path):
    def sv(q):
        return f"survei: {persen_positif(rt, q):.0f}% (n={int(rt[q].notna().sum())})" if q in rt else "survei: tidak ada"
    S = {q: sv(q) for q in ("q_pernah_terdampak", "b_ganti_sumber_air", "b_beli_air", "b_pendapatan_rt", "b_hasil_panen_hilang",
                            "c_ada_pergi", "c_pindah_6h", "c_ingin_pindah", "b_bantuan_cukup")}
    W = WARNA
    g = f"""digraph K {{ rankdir=TB; newrank=true; nodesep=0.6; ranksep=0.45; bgcolor="white"; fontname="Helvetica-Bold"; fontsize=20; labelloc=t;
label="Kerangka kausal kekeringan dan mobilitas penduduk\\nTemuan KII dan triangulasi survei. Abu: rantai dampak rumah tangga.\\nBerwarna: intervensi instansi (kapasitas). Angka: survei rumah tangga final\\n ";
node [shape=box style="rounded,filled" fontname="Helvetica" fontsize=14 penwidth=1.4 fillcolor="#E9ECF0" color="#5B6470" width=4.6 margin="0.2,0.12"]; edge [arrowsize=0.9 penwidth=1.4 fontname="Helvetica" fontsize=12];
h [label="[Bahaya] Kekeringan\\nEl Nino 2019, 2023, 2026; curah hujan rendah\\n{S['q_pernah_terdampak']} pernah terdampak"];
a [label="[Bahaya, keterpaparan] Sumber air menyusut\\nsumur dangkal kering, mata air mengecil,\\nproduksi PDAM turun, air baku keruh saat banjir bandang"];
r [label="[Keterpaparan] Akses air turun\\nambil air lebih jauh, jam alir dibatasi, beli air\\n{S['b_beli_air']} membeli air\\n{S['b_ganti_sumber_air']} ganti sumber air"];
l [label="[Kerentanan] Penghidupan dan pangan tertekan\\nsawah tidak terairi, biaya air naik\\n{S['b_pendapatan_rt']} pendapatan turun\\n{S['b_hasil_panen_hilang']} kehilangan panen >= 1/4"];
m [label="[Mobilitas] Pergi sementara\\nbekerja di luar desa, mis. buruh bangunan\\n{S['c_ada_pergi']} ada anggota pergi"];
i [label="[Imobilitas] Bertahan di tempat\\nwarga tidak meninggalkan rumah, mengajukan bantuan\\n{S['c_pindah_6h']} seluruh rumah tangga pindah\\n{S['c_ingin_pindah']} ingin pindah tapi tidak bisa"];
h -> a -> r -> l; l -> m; l -> i; r -> i [style=dashed];
node [fontsize=13 width=3.6];
x1 [fillcolor="{W['Bahaya dan data']}22" color="{W['Bahaya dan data']}" label="BMKG, BPBD: prediksi,\\nstatus siaga darurat"];
x2 [fillcolor="{W['Akses air']}22" color="{W['Akses air']}" label="BPBD, PUTR, PDAM: dropping air;\\nPUTR membangun SPAM dan sumur;\\nPDAM menambah kapasitas IPA"];
x3 [fillcolor="{W['Perlindungan sosial']}22" color="{W['Perlindungan sosial']}" label="Dinsos: bantuan pangan 3 hari,\\ndapur umum, Tagana, Puskesos\\n{S['b_bantuan_cukup']} bantuan cukup"];
x4 [fillcolor="{W['Penghidupan dan kerja']}22" color="{W['Penghidupan dan kerja']}" label="Disnaker: pelatihan dan penempatan kerja;\\nDinas Pertanian: irigasi tersier, asuransi tani"];
x1 -> h [color="{W['Bahaya dan data']}" label="peringatan"]; x2 -> r [color="{W['Akses air']}" label="memulihkan akses"];
x3 -> i [color="{W['Perlindungan sosial']}" label="menopang bertahan"]; x3 -> l [color="{W['Perlindungan sosial']}"];
x4 -> l [color="{W['Penghidupan dan kerja']}" label="alternatif nafkah"]; x4 -> m [color="{W['Penghidupan dan kerja']}" style=dashed];
{{rank=same; x1; h}} {{rank=same; x2; r}} {{rank=same; x4; l}} {{rank=same; m; i; x3}}
}}"""
    return _dot(g, path)


def semua(rt, segmen, folder, catatan=None):
    """Tulis semua gambar stakeholder ke folder; daftar path yang jadi (yang gagal karena data atau `dot` tidak ada dilewati)."""
    from .chord import gambar as chord_gambar
    aktor, rel = muat()
    folder = Path(folder)
    if aktor is None:
        return []
    # deteksi bahasa dari path folder (output/id vs output/en)
    bahasa = "en" if "en" in Path(folder).parts else "id"
    keluar = [peta_berlapis(aktor, rel, folder / "01_peta_berlapis.png"), peta_lapis(aktor, rel, folder / "02_peta_lapis.png"),
              matriks_peran(aktor, folder / "03_peran_ricd_fase.png"),
              pengaruh_keterlibatan(aktor, rel, folder / "04_pengaruh_keterlibatan.png"),
              instansi_ricd(segmen, folder / "05_instansi_dimensi_ricd.png"), jaringan(aktor, rel, folder / "06_jaringan_komunitas.png", folder),
              ego(rel, folder / "07_actor_network.png"), jenis_fase(rel, folder / "08_jenis_relasi_fase.png"),
              alur_teknis(folder / "09_alur_teknis.png"), kerangka_kausal(rt, folder / "10_kerangka_kausal.png"),
              chord_gambar(rel, aktor, folder / "11_chord_relasi.png", bahasa="id")]
    return [k for k in keluar if k]
