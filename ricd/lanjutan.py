"""Analisis lanjutan: diagram Sankey (plotly), jaringan ko-okurensi (networkx) dan word cloud."""
import textwrap
from collections import Counter
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import plotly.graph_objects as go
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from networkx.algorithms.community import greedy_modularity_communities
from wordcloud import WordCloud

from . import gaya
from . import label_en, qualitative
from .config import STOPWORDS
from .form import TEKS, label_pilihan

# teks antarmuka khusus modul ini (yang umum ada di form.TEKS)
_T = {
    "id": {"sankey_survei": "Alur track, grup sampel, peran kekeringan, dan tujuan anggota yang pergi",
           "sankey_tema": "Alur wilayah, jenis sesi, tema, dan kode kualitatif",
           "catatan_survei": "Tautan track ke grup sampel dihitung per rumah tangga; tautan lainnya per anggota yang pergi.",
           "catatan_tema": "Satuan: segmen berkode. Segmen tanpa tema (kode di luar codebook) tidak ditampilkan.",
           "grup": "Grup sampel", "alasan": "Peran kekeringan", "tujuan": "Tujuan", "jenis": "Jenis sesi",
           "komunitas": "Komunitas", "jaringan_kode": "Jaringan ko-okurensi kode (segmen yang sama)",
           "jaringan_kata": "Jaringan kata yang muncul bersama dalam satu jawaban",
           "kolom": ["simpul", "degree", "degree_berbobot", "betweenness", "komunitas"]},
    "en": {"sankey_survei": "Flow of track, sample group, role of drought, and destination of members who left",
           "sankey_tema": "Flow of area, session type, theme, and qualitative code",
           "catatan_survei": "The track to sample group link counts households; the other links count members who left.",
           "catatan_tema": "Unit: coded segment. Segments without a theme (codes outside the codebook) are not shown.",
           "grup": "Sample group", "alasan": "Role of drought", "tujuan": "Destination", "jenis": "Session type",
           "komunitas": "Community", "jaringan_kode": "Code co-occurrence network (same segment)",
           "jaringan_kata": "Network of words appearing together in one answer",
           "kolom": ["node", "degree", "weighted_degree", "betweenness", "community"]},
}
_KOSONG = ["s", "t", "n"]
_TAUTAN = "rgba(137, 135, 129, 0.35)"  # gaya.SUMBU transparan
# separuh gelap palet biru: warna kata dipilih acak, sehingga ujung pucat (#cde2fb) hampir tak terbaca di latar terang
_BIRU_TUA = LinearSegmentedColormap.from_list("ricd_biru_tua", gaya.BIRU[3:])


def _hitung(df, a, b):
    """Jumlah baris per pasangan (a, b); baris NaN pada salah satunya dibuang."""
    if not {a, b} <= set(df.columns):
        return pd.DataFrame(columns=_KOSONG)
    return df.dropna(subset=[a, b]).groupby([a, b]).size().reset_index().set_axis(_KOSONG, axis=1)


def _bungkus(teks):
    return "<br>".join(textwrap.wrap(str(teks), 26))


def _sankey(pasang, tingkat, judul, path_html, catatan):
    """pasang: [(i, DataFrame s,t,n)] tautan tingkat i ke i+1; tingkat: [(header, fungsi label)]."""
    pasang = [(i, p) for i, p in pasang if len(p)]
    if not pasang:
        return None
    idx, label, warna, s, t, n = {}, [], [], [], [], []

    def simpul(i, v):
        if (i, v) not in idx:
            idx[i, v] = len(label)
            label.append(_bungkus(tingkat[i][1](v)))
            warna.append(gaya.KATEGORI[i % len(gaya.KATEGORI)])
        return idx[i, v]

    for i, p in pasang:
        for a, b, c in p.sort_values(["s", "t"]).itertuples(index=False):
            s.append(simpul(i, a)), t.append(simpul(i + 1, b)), n.append(int(c))
    pakai = sorted({j for i, _ in pasang for j in (i, i + 1)})
    kecil = dict(showarrow=False, xref="paper", yref="paper", font=dict(size=11, color=gaya.TINTA2))
    notasi = [dict(kecil, x=j / (len(tingkat) - 1), y=1.03, yanchor="bottom",
                   xanchor="left" if j == 0 else "right" if j == len(tingkat) - 1 else "center",
                   text=f"<b>{tingkat[j][0]}</b>") for j in pakai]
    notasi.append(dict(kecil, x=0, y=-0.08, xanchor="left", yanchor="top", text=catatan))
    fig = go.Figure(go.Sankey(
        node=dict(label=label, color=warna, pad=14, thickness=16, line=dict(color=gaya.LATAR, width=1)),
        link=dict(source=s, target=t, value=n, color=_TAUTAN),
        textfont=dict(color=gaya.TINTA, size=12)))
    fig.update_layout(title=dict(text=judul, x=0, font=dict(size=16, color=gaya.TINTA)), annotations=notasi,
                      paper_bgcolor=gaya.LATAR, plot_bgcolor=gaya.LATAR, font=dict(color=gaya.TINTA),
                      margin=dict(l=16, r=16, t=100, b=70), height=640)
    path = Path(path_html)
    path.parent.mkdir(parents=True, exist_ok=True)
    label_en.plotly(fig, path)
    fig.write_html(path, include_plotlyjs="cdn")
    return path


def sankey_survei(rt, pergi, form, bahasa, path_html):
    """track -> q_grup_sampel (rumah tangga) -> c_alasan_kering -> c_tujuan (anggota yang pergi). None bila kosong."""
    T, tk = TEKS[bahasa], _T[bahasa]
    # anggota yang pergi mewarisi grup sampel rumah tangganya
    if {"_id", "q_grup_sampel"} <= set(rt.columns) and "_id" in pergi.columns:
        anggota = pergi.merge(rt[["_id", "q_grup_sampel"]], on="_id")
    else:
        anggota = pergi.iloc[0:0]
    tingkat = [(T["track"], lambda v: f"{T['track']} {v}"),
               (tk["grup"], lambda v: label_pilihan(form, "q_grup_sampel", v, bahasa)),
               (tk["alasan"], lambda v: label_pilihan(form, "c_alasan_kering", v, bahasa)),
               (tk["tujuan"], lambda v: label_pilihan(form, "c_tujuan", v, bahasa))]
    pasang = [(0, _hitung(rt, "track", "q_grup_sampel")), (1, _hitung(anggota, "q_grup_sampel", "c_alasan_kering")),
              (2, _hitung(pergi, "c_alasan_kering", "c_tujuan"))]
    return _sankey(pasang, tingkat, tk["sankey_survei"], path_html, tk["catatan_survei"])


def sankey_tema(segmen, bahasa, path_html):
    """kabupaten -> jenis (KII/FGD) -> tema -> kode, satuan segmen berkode. None bila kosong."""
    T, tk = TEKS[bahasa], _T[bahasa]
    kol = ["kabupaten", "jenis", "tema", "kode"]
    d = segmen.dropna(subset=kol) if set(kol) <= set(segmen.columns) else segmen.iloc[0:0]
    tingkat = [(T["kabupaten"], str), (tk["jenis"], str), (T["tema"], str), (T["kode"], str)]
    pasang = [(i, _hitung(d, kol[i], kol[i + 1])) for i in range(3)]
    return _sankey(pasang, tingkat, tk["sankey_tema"], path_html, tk["catatan_tema"])


def _kata(teks):
    return qualitative.kata(teks, 2)


def _graf(satuan, min_bobot=1):
    """Graph berbobot; bobot sisi = jumlah satuan (set item) yang memuat kedua simpul. Simpul tanpa sisi dibuang."""
    frek, pasang = Counter(), Counter()
    for u in satuan:
        frek.update(u)
        pasang.update(combinations(sorted(u), 2))
    G = nx.Graph()
    G.add_weighted_edges_from((a, b, w) for (a, b), w in pasang.items() if w >= min_bobot)
    nx.set_node_attributes(G, {n: frek[n] for n in G}, "frekuensi")
    return G


def _tulis(G, bahasa, folder, nama, judul):
    """PNG + GraphML + CSV sentralitas; kembalikan dict path, atau None bila graf tanpa sisi."""
    if G.number_of_edges() == 0:
        return None
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    # best_n: batasi komunitas ke jumlah warna kategori agar warna tidak berulang
    kom = greedy_modularity_communities(G, weight="weight", best_n=len(gaya.KATEGORI))
    peta = {n: i for i, c in enumerate(kom, 1) for n in c}
    wd = dict(G.degree(weight="weight"))
    for _, _, d in G.edges(data=True):
        d["jarak"] = 1 / d["weight"]  # bobot besar = dekat, untuk betweenness
    bt = nx.betweenness_centrality(G, weight="jarak")
    nx.set_node_attributes(G, peta, "komunitas")
    nx.set_node_attributes(G, wd, "weighted_degree")
    nx.set_node_attributes(G, bt, "betweenness")
    tabel = pd.DataFrame({"degree": dict(G.degree()), "weighted_degree": wd, "betweenness": bt, "komunitas": peta})
    tabel = tabel.rename_axis("simpul").reset_index().sort_values("weighted_degree", ascending=False)
    tabel.columns = _T[bahasa]["kolom"]
    tabel.round({tabel.columns[3]: 4}).to_csv(folder / f"{nama}_sentralitas.csv", index=False)
    nx.write_graphml(G, folder / f"{nama}.graphml")

    w = [d["weight"] for *_, d in G.edges(data=True)]
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_axis_off()
    pos = nx.spring_layout(G, seed=42, k=5 / len(G) ** 0.5, iterations=300)
    nx.draw_networkx_edges(G, pos, ax=ax, width=[0.5 + 5 * x / max(w) for x in w], edge_color=gaya.SUMBU, alpha=0.35)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=[40 + 600 * wd[n] / max(wd.values()) for n in G],
                           node_color=[gaya.KATEGORI[(peta[n] - 1) % len(gaya.KATEGORI)] for n in G],
                           edgecolors=gaya.LATAR, linewidths=1)
    # kotak latar di belakang label menjaga keterbacaan tinta di atas warna simpul gelap
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=6.5, font_color=gaya.TINTA,
                            bbox=dict(boxstyle="round,pad=0.1", fc=gaya.LATAR, ec="none", alpha=0.6))
    ax.set_title(judul, loc="left")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=8, color=gaya.KATEGORI[(i - 1) % len(gaya.KATEGORI)],
                              label=f"{_T[bahasa]['komunitas']} {i}") for i in range(1, len(kom) + 1)],
              loc="upper left", bbox_to_anchor=(1, 1))
    png = gaya.simpan(fig, folder / f"{nama}.png")
    return {"png": png, "graphml": folder / f"{nama}.graphml", "csv": folder / f"{nama}_sentralitas.csv"}


def jaringan_kode(segmen, bahasa, folder):
    """Ko-okurensi kode: dua kode berhubungan bila muncul pada segmen (sesi + kutipan) yang sama."""
    if not {"sesi", "kutipan", "kode"} <= set(segmen.columns):
        return None
    satuan = segmen.dropna(subset=["kode"]).groupby(["sesi", "kutipan"], dropna=False)["kode"].agg(set)
    return _tulis(_graf(satuan), bahasa, folder, "jaringan_kode", _T[bahasa]["jaringan_kode"])


def jaringan_kata(teks_series, bahasa, folder, min_bobot=2, top=60):
    """Kata (setelah STOPWORDS) yang muncul bersama dalam satu jawaban; hanya `top` kata terbanyak."""
    jawaban = [set(_kata(t)) for t in pd.Series(teks_series).dropna()]
    pilih = {w for w, _ in Counter(w for j in jawaban for w in j).most_common(top)}
    return _tulis(_graf([j & pilih for j in jawaban], min_bobot), bahasa, folder, "jaringan_kata",
                  _T[bahasa]["jaringan_kata"])


def word_cloud(teks_series, path, judul=None, catatan=None):
    kata = [w for t in pd.Series(teks_series).dropna() for w in _kata(t)]
    if not kata:
        return None
    wc = WordCloud(width=1600, height=900, stopwords=STOPWORDS, colormap=_BIRU_TUA, background_color=gaya.LATAR,
                   collocations=False, normalize_plurals=False, random_state=1)
    wc.generate_from_frequencies(label_en.kata(wc.process_text(" ".join(kata)), Path(path)))
    fig, ax = plt.subplots(figsize=(10, 5.6))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.04, top=0.93)
    ax.imshow(wc.to_array(), interpolation="bilinear")
    ax.set_axis_off()
    if judul:
        ax.set_title(judul, loc="left")
    return gaya.simpan(fig, Path(path), catatan)
