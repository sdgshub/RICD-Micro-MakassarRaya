"""Narasi bagian stakeholder mapping KII; angka dihitung dari aktor_kii.csv, relasi_aktor_kii.csv, dan segmen berkode."""
import networkx as nx
import pandas as pd

from . import stakeholder as S
from functools import wraps

from .narasi_survei import _aman

P = "08_stakeholder/"
KOSONG = ("*Belum ada KII Makassar Raya yang dikode (aktor_kii.csv dan relasi_aktor_kii.csv di data/kualitatif), "
          "jadi narasi stakeholder belum dapat dihitung.*")


def _perlu_kii(f):
    """Tanpa data aktor KII, narasi tidak ditulis: teks tetap di fungsi bawah berasal dari KII Bandung dan tidak berlaku di sini."""
    @wraps(f)
    def g(D):
        try:
            _data()
        except FileNotFoundError:
            return KOSONG
        return f(D)
    return g


def _data():
    aktor, rel = S.muat()
    if aktor is None:
        raise FileNotFoundError("aktor_kii.csv atau relasi_aktor_kii.csv belum ada di data/kualitatif")
    return aktor, rel


def _daftar(xs):
    xs = list(xs)
    return ", ".join(xs[:-1]) + f", dan {xs[-1]}" if len(xs) > 2 else " dan ".join(xs)


@_aman
@_perlu_kii
def peta_berlapis(D):
    aktor, rel = _data()
    a = aktor[aktor["inti"].eq("ya")]
    j = rel["jenis"].value_counts()
    per = a.groupby("tingkat").size().reindex(S.TINGKAT).dropna().astype(int)
    return (f"Peta memuat {len(a)} aktor inti: " + _daftar(f"{n} di tingkat {t.lower()}" for t, n in per.items()) + ". "
            f"Dari {len(rel)} penyebutan relasi, jenis terbanyak adalah {j.index[0]} ({j.iloc[0]}) dan {j.index[1]} ({j.iloc[1]}). "
            "Setiap kartu memuat peran yang disebut narasumber dan dimensi RICD yang dipengaruhi aktor itu.")


@_aman
@_perlu_kii
def peta_lapis(D):
    aktor, rel = _data()
    deg = pd.concat([rel["asal"], rel["tujuan"]]).value_counts()
    a = aktor[aktor["aktor"].isin(deg.index)].assign(deg=lambda x: x["aktor"].map(deg))
    top = a.groupby("dimensi")["deg"].sum().sort_values(ascending=False)
    return (f"Peran dengan relasi terbanyak adalah {top.index[0].lower()} ({int(top.iloc[0])} relasi), lalu {top.index[1].lower()} "
            f"({int(top.iloc[1])}). Aktor paling sering disebut: " +
            _daftar(f"{n} ({int(d)})" for n, d in deg.head(4).items()) + ".")


@_aman
@_perlu_kii
def matriks_peran(D):
    aktor, _ = _data()
    a = aktor[aktor["matriks"].eq("ya")]
    n = {S.RICD[k]: int(a["ricd"].str.split().map(lambda x: k in x).sum()) for k in S.RICD}
    kosong = [r for r in ("pra_bencana", "tanggap_darurat", "pasca_bencana") if a[r].eq("").all()]
    return ("Dari " + str(len(a)) + " aktor di matriks, jumlah yang terkait tiap dimensi RICD: " +
            _daftar(f"{k.lower()} {v}" for k, v in n.items()) + f". Dimensi paling jarang disentuh: {min(n, key=n.get).lower()}." + (" Fase " + _daftar(kosong) + " belum terisi." if kosong else ""))


@_aman
@_perlu_kii
def pengaruh_keterlibatan(D):
    aktor, rel = _data()
    t = pd.concat([rel["asal"], rel["tujuan"]]).value_counts()
    k = rel.assign(s=rel["jenis"].map(S.SUMBER_DAYA).fillna(0)).groupby("asal")["s"].sum().reindex(t.index, fill_value=0) / t
    d = pd.DataFrame({"x": t, "y": k})
    d = d[d["x"] >= 3]
    kanan = d[(d["x"] > d["x"].median()) & (d["y"] > d["y"].median())].sort_values("x", ascending=False).index
    atas = d[(d["x"] <= d["x"].median()) & (d["y"] > d["y"].median())].sort_values("y", ascending=False).index
    return ("Kuadran kanan atas (keterlibatan dan kendali sumber daya tinggi): " + (_daftar(kanan) or "tidak ada") + ". "
            "Aktor ini paling perlu dilibatkan dalam rekomendasi. Kuadran kiri atas (kendali tinggi, jarang disebut): " +
            (_daftar(atas[:5]) or "tidak ada") + ". Skor adalah proksi dari jenis relasi yang disebut narasumber, bukan ukuran "
            "kewenangan formal.")


@_aman
@_perlu_kii
def instansi_ricd(D):
    peta = {k: d for d, ks in S.KODE_RICD.items() for k in ks}
    s = D.segmen[D.segmen["jenis"].eq("KII")].assign(dim=lambda x: x["kode"].map(peta)).dropna(subset=["dim"])
    m = pd.crosstab(s["sesi"].str.removeprefix("KII-"), s["dim"])
    m = m.div(m.sum(axis=1), axis=0) * 100
    kap = int((m.idxmax(axis=1) == "Kapasitas").sum())
    dom = m.drop(columns="Kapasitas", errors="ignore").idxmax(axis=1)
    return (f"Kapasitas menjadi dimensi terbesar di {kap} dari {len(m)} sesi KII, karena instansi banyak menjelaskan tugas dan "
            "programnya. Di luar kapasitas, fokus tiap instansi: " +
            _daftar(f"{i} pada {d.lower()} ({m.loc[i, d]:.0f}%)" for i, d in dom.items()) + ".")


@_aman
@_perlu_kii
def jaringan(D):
    _, rel = _data()
    G = S.graf(rel).to_undirected()
    kom = nx.community.greedy_modularity_communities(G, weight="weight")
    b = pd.Series(nx.betweenness_centrality(G)).sort_values(ascending=False)
    return (f"Jaringan memuat {G.number_of_nodes()} aktor dan terbagi ke {len(kom)} komunitas (modularity Q = "
            f"{nx.community.modularity(G, kom, weight='weight'):.2f}). Aktor penghubung terkuat: " +
            _daftar(f"{n} ({v:.2f})" for n, v in b.head(4).items()) + "." +
            (" Warga menjadi penghubung utama karena hampir semua instansi menyebut warga sebagai penerima atau pemohon."
             if b.index[0] == "Warga" else ""))


@_aman
@_perlu_kii
def ego(D):
    _, rel = _data()
    G = S.graf(rel)
    p = [x for x in S.INSTANSI_KUNCI if x in G]
    return ("Relasi masuk dan keluar per instansi: " + _daftar(f"{x} {G.in_degree(x)} masuk, {G.out_degree(x)} keluar" for x in p) +
            ". Instansi dengan relasi keluar lebih banyak berperan sebagai pemberi bantuan, data, atau rujukan.")


@_aman
@_perlu_kii
def jenis_fase(D):
    _, rel = _data()
    m = pd.crosstab(rel["jenis"], rel["fase"])
    return ("Jenis relasi terbanyak per fase: " + _daftar(f"{f} {m[f].idxmax()} ({m[f].max()})" for f in m.columns) +
            f". {rel['fase'].eq('rutin').mean() * 100:.0f}% relasi disebut sebagai kegiatan rutin, bukan khusus tanggap darurat.")


@_aman
@_perlu_kii
def alur_teknis(D):
    return ("Permohonan berawal dari desa. Air bersih diminta lewat saluran pengaduan Dinas PUTR atau langsung ke BPBD dan PDAM; "
            "bantuan pangan diajukan ke Dinas Sosial lewat aplikasi atau kecamatan, diverifikasi Tagana, lalu diberikan untuk tiga "
            "hari. Dapur umum dan shelter hanya dibuka setelah SK tanggap darurat Bupati, yang tidak terbit untuk kekeringan 2026.")


@_aman
@_perlu_kii
def kerangka_kausal(D):
    return ("Rantai dampak bergerak dari bahaya ke keterpaparan (akses air) lalu kerentanan (penghidupan), dan berakhir pada "
            "mobilitas sementara atau bertahan di tempat. Intervensi instansi masuk di titik akses air dan penopang bertahan, "
            "sedangkan pelatihan dan penempatan kerja Disnaker tidak disebut narasumber sebagai respons kekeringan.")


BAGIAN = [{
    "judul": "Stakeholder mapping KII",
    "pengantar": ("Bagian ini memetakan instansi dan aktor yang disebut narasumber KII: peran masing-masing, kaitannya dengan "
                  "dimensi RICD (bahaya, keterpaparan, kerentanan, kapasitas), dan relasi antaraktor.\n\n"
                  "Relasi diambil dari lampiran relasi aktor di notulen KII Makassar Raya dan sheet KII Excel tim. Relasi yang hanya "
                  "diduga narasumber tidak dihitung. Peran dan dimensi RICD tiap aktor adalah interpretasi tim dari isi wawancara."),
    "isi": [(P + "01_peta_berlapis.png", "narasi_stakeholder.peta_berlapis"), (P + "02_peta_lapis.png", "narasi_stakeholder.peta_lapis"),
            (P + "03_peran_ricd_fase.png", "narasi_stakeholder.matriks_peran"),
            (P + "04_pengaruh_keterlibatan.png", "narasi_stakeholder.pengaruh_keterlibatan"),
            (P + "05_instansi_dimensi_ricd.png", "narasi_stakeholder.instansi_ricd"),
            (P + "06_jaringan_komunitas.png", "narasi_stakeholder.jaringan"), (P + "07_actor_network.png", "narasi_stakeholder.ego"),
            (P + "08_jenis_relasi_fase.png", "narasi_stakeholder.jenis_fase"), (P + "09_alur_teknis.png", "narasi_stakeholder.alur_teknis"),
            (P + "10_kerangka_kausal.png", "narasi_stakeholder.kerangka_kausal")]}]
