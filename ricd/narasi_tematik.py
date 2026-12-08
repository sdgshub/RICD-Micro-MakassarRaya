"""Narasi berbasis data untuk tiga bagian di ricd/buku.py: analisis tematik KII/FGD, triangulasi, dan analisis lanjutan.

Setiap fungsi menerima D (buku.muat) dan mengembalikan interpretasi Markdown. Angka dihitung saat dijalankan dan
kalimat bercabang menurut nilainya. Data kosong menghasilkan catatan singkat, bukan galat. Tanpa nama responden atau kutipan.
"""
import textwrap
from collections import Counter
from functools import wraps

import networkx as nx
import numpy as np
import pandas as pd

from . import lanjutan, lanjutan_grafik as lg, qualitative as ql, sintesis as sn, tematik_grafik as tg, triangulasi as tri
from .analysis import persen_positif
from .config import INDIKATOR_UTAMA, POSITIF, TRIANGULASI
from .form import label_pilihan, label_tanya
from .silang_lanjut import wilson

KECIL = 20  # n di bawah ini ditandai "n kecil"
SATUAN = "Grafik ini menghitung penerapan kode: segmen yang memuat beberapa kode dihitung beberapa kali."
G, T3, T4, T5 = "03_tematik/grafik/", "04_triangulasi/", "05_lanjutan/sintesis/", "05_lanjutan/grafik/"


class _Kosong(Exception):
    pass


def _butuh(ok, pesan="data belum cukup"):
    if not ok:
        raise _Kosong(pesan)


def _aman(f):
    @wraps(f)
    def g(D):
        try:
            return f(D)
        except _Kosong as e:
            return f"*Narasi belum tersedia: {e}.*"
        except Exception as e:  # narasi tidak boleh menghentikan notebook; jenis galat tetap terlihat, periksa lewat f.__wrapped__
            return f"*Narasi tidak dapat dihitung dari data ini ({type(e).__name__}).*"
    return g


def _teks(cara, *temuan):  # cara tetap di pemanggil sebagai catatan penulis, tidak ditampilkan
    return " ".join(filter(None, temuan))


def _p(x):
    return f"{x:.0f}%"


def _kc(n):
    return ", n kecil" if n < KECIL else ""


def _n(n):
    return f"n = {int(n)}{_kc(n)}"


def _s(D, q):
    """Nama strategi adaptasi atau indikator tanpa akhiran, dipendekkan."""
    return textwrap.shorten(label_tanya(D.form, q, "id").rstrip("."), 60, placeholder="...")


def _g(D, k):
    return sn._T["id"]["grup"].get(str(k)) or sn._grup(D.form, k, "id")


def _dan(xs):
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " dan " + xs[-1]


def _seg(D, *kol):
    s = D.segmen
    _butuh(s is not None and len(s) and set(kol) <= set(s.columns), "segmen KII dan FGD belum ada")
    return s.dropna(subset=list(kol)) if kol else s


def _sesi_kab(s):
    n = s.groupby("kabupaten")["sesi"].nunique().sort_values(ascending=False, kind="stable")
    return _dan(f"{k} {v} sesi" for k, v in n.items())


def _selisih(P, dasar, ambang=KECIL, tot=None):
    """(baris, kolom, selisih) dengan |selisih| terbesar antara P (persen baris) dan dasar (persen keseluruhan); baris dengan total kecil dilewati."""
    ok = P.index if tot is None else tot.index[tot >= ambang]
    st = (P.loc[ok] - dasar).stack()
    if st.empty:
        return None
    (a, b), v = st.abs().idxmax(), st[st.abs().idxmax()]
    return a, b, v


# ---------- bagian 4: analisis tematik KII dan FGD ----------

@_aman
def saturasi(D):
    seg = _seg(D)
    urut = list(dict.fromkeys(seg["sesi"]))
    _butuh(len(urut) >= 3, "kurang dari tiga sesi")
    lihat, baru = set(), []
    for s in urut:
        k = set(seg.loc[seg["sesi"] == s, "kode"])
        baru.append(len(k - lihat))
        lihat |= k
    tot, akhir = len(lihat), baru[-1]
    if akhir >= max(2, 0.05 * tot):
        arah = f"Sesi terakhir masih menambah {akhir} kode baru ({_p(100 * akhir / tot)} dari semua kode), jadi kurva belum mendatar dan saturasi belum dapat dinyatakan."
    else:
        arah = f"Sesi terakhir hanya menambah {akhir} kode baru ({_p(100 * akhir / tot)} dari semua kode), jadi kurva mulai mendatar."
    return _teks("Garis menunjukkan jumlah kode berbeda yang terkumpul setelah tiap sesi ditambahkan. Label +n baru adalah kode yang belum muncul di sesi sebelumnya. "
                 "Kurva yang mendatar berarti sesi tambahan jarang menambah kode baru.",
                 f"Ada {tot} kode berbeda dari {len(urut)} sesi dan {len(tg._unik(seg))} segmen berkode. Sesi pertama sudah memuat {baru[0]} kode ({_p(100 * baru[0] / tot)}).",
                 arah, "Urutan sesi mengikuti urutan berkas, bukan tanggal, dan sesinya sedikit, jadi kurva ini hanya petunjuk kasar." if len(urut) < 10 else "Urutan sesi mengikuti urutan berkas, bukan tanggal.")


@_aman
def tema_teratas(D):
    s = tg._unik(_seg(D, "tema"), "tema")
    ns, u = s["sesi"].nunique(), len(tg._unik(s))
    top = s.groupby("tema").agg(n=("kutipan", "size"), k=("sesi", "nunique")).sort_values("n", ascending=False, kind="stable")
    _butuh(len(top) >= 2, "kurang dari dua tema")
    t1, r1 = next(top.iterrows())
    satu = int((top["k"] == 1).sum())
    return _teks("Batang menunjukkan jumlah segmen berkode yang menyentuh tiap tema. Label menambahkan jumlah sesi yang memuat tema itu. Tema yang muncul di banyak sesi lebih kuat daripada tema yang ramai di satu sesi.",
                 f"Ada {u} segmen bertema dari {ns} sesi. Tema terbanyak adalah {t1} ({r1['n']} segmen, {_p(100 * r1['n'] / u)} dari segmen bertema, {r1['k']} dari {ns} sesi), "
                 f"disusul {_dan(f'{t} ({r.n})' for t, r in top.iloc[1:3].iterrows())}.",
                 f"Satu segmen dapat memuat lebih dari satu tema, jadi persen tidak berjumlah 100. Satuannya segmen, bukan orang.",
                 f"{satu} dari {len(top)} tema hanya muncul di satu sesi." if satu else f"Semua {len(top)} tema muncul di lebih dari satu sesi.")


@_aman
def kode_teratas(D):
    seg = _seg(D)
    top = seg.groupby("kode").agg(n=("kutipan", "size"), s=("sesi", "nunique")).sort_values("n", ascending=False, kind="stable").head(15)
    ns, u = seg["sesi"].nunique(), len(tg._unik(seg))
    satu = top.index[top["s"] == 1]
    a = list(top.iloc[:3].iterrows())
    return _teks("Batang menunjukkan jumlah segmen berkode untuk tiap kode, dengan jumlah sesi yang memuatnya. Kode dari satu sesi saja mencerminkan satu pembicaraan, bukan pola lintas sesi.",
                 f"Ada {len(seg)} penerapan kode dari {u} segmen unik, karena satu segmen dapat memuat beberapa kode. Terdapat {seg['kode'].nunique()} kode dari {ns} sesi.",
                 f"Kode terbanyak: {_dan(f'{k} ({r.n} segmen, {r.s} sesi)' for k, r in a)}. Tiga kode ini memuat {_p(100 * sum(r.n for _, r in a) / len(seg))} dari semua penerapan kode.",
                 f"{len(satu)} dari {len(top)} kode teratas berasal dari satu sesi saja ({_dan(satu[:4])})." if len(satu) else f"Semua {len(top)} kode teratas muncul di lebih dari satu sesi.")


@_aman
def tema_kabupaten(D):
    s = _seg(D, "tema", "kabupaten")
    m = pd.crosstab(s["tema"], s["kabupaten"])
    _butuh(m.shape[1] >= 2 and len(m) >= 2, "kurang dari dua wilayah atau tema")
    tot = m.sum().sort_values(ascending=False, kind="stable")
    dasar = 100 * tot / tot.sum()
    P = 100 * m.div(m.sum(axis=1), axis=0)
    x = _selisih(P, dasar, tot=m.sum(axis=1))
    if x is None:
        sel = f"Tidak ada tema dengan minimal {KECIL} penerapan kode, jadi perbandingan antartema tidak dibuat."
    elif abs(x[2]) < 10:
        sel = f"Sebaran tema antarwilayah mendekati sebaran keseluruhan. Selisih terbesar hanya {abs(x[2]):.0f} poin persentase (tema {x[0]} di {x[1]})."
    else:
        sel = (f"Selisih terbesar ada pada tema {x[0]} ({m.loc[x[0]].sum()} penerapan kode): {_p(P.loc[x[0], x[1]])} berasal dari {x[1]}, "
               f"{'lebih tinggi' if x[2] > 0 else 'lebih rendah'} daripada bagian {x[1]} dalam seluruh penerapan kode ({_p(dasar[x[1]])}).")
    return _teks("Tiap baris adalah satu tema dan berjumlah 100%. Sel menunjukkan bagian penerapan kode tema itu yang berasal dari tiap kabupaten/kota. Baris Semua tema adalah pembanding: "
                 "sel yang jauh dari pembanding menandai tema yang lebih sering atau lebih jarang dibahas di wilayah itu. " + SATUAN,
                 f"Ada {tot.sum()} penerapan kode bertema: {_dan(f'{k} {v} ({_p(100 * v / tot.sum())})' for k, v in tot.items())}.", sel,
                 f"Jumlah sesi berbeda ({_sesi_kab(s)}), jadi selisih jumlah sebagian mencerminkan jumlah sesi, bukan beda bobot tema.")


@_aman
def kode_per_kabupaten(D):
    s = _seg(D, "kabupaten")
    n = tg._unik(s).groupby("kabupaten").size().sort_values(ascending=False, kind="stable")
    _butuh(len(n) >= 2, "kurang dari dua wilayah")
    top = {k: s[s["kabupaten"] == k].groupby("kode").size().sort_values(ascending=False, kind="stable").head(8) for k in n.index}
    umum = set.intersection(*(set(v.index) for v in top.values()))
    khas = {k: sorted(set(v.index) - set().union(*(set(w.index) for kk, w in top.items() if kk != k))) for k, v in top.items()}
    khas = {k: v for k, v in khas.items() if v}
    sesi = s.groupby("kabupaten")["sesi"].nunique()
    return _teks("Tiap panel menampilkan delapan kode dengan bagian terbesar dari segmen kabupaten/kota itu. Persen dihitung dari segmen wilayah itu sendiri, jadi wilayah dengan segmen lebih sedikit tetap dapat dibandingkan.",
                 "Kode teratas tiap wilayah: " + "; ".join(f"{k} ({n[k]} segmen{_kc(n[k])}, {sesi[k]} sesi) {top[k].index[0]} ({_p(100 * top[k].iloc[0] / n[k])})" for k in n.index) + ".",
                 f"{len(umum)} kode masuk delapan teratas di semua wilayah: {_dan(sorted(umum))}." if umum else "Tidak ada kode yang masuk delapan teratas di semua wilayah.",
                 ("Kode yang hanya masuk delapan teratas satu wilayah: " + "; ".join(f"{k} ({_dan(v[:3])})" for k, v in khas.items()) + ".") if khas else "",
                 "Wilayah dengan satu sesi tidak dapat dibedakan dari satu pembicaraan." if (sesi == 1).any() else "")


@_aman
def kode_jenis(D):
    s = _seg(D, "jenis")
    s = s[s["jenis"].isin(tg.JENIS)]
    _butuh(set(tg.JENIS) <= set(s["jenis"]), "jenis sesi KII dan FGD belum lengkap")
    n, ns = s["jenis"].value_counts(), s.groupby("jenis")["sesi"].nunique()
    top = s["kode"].value_counts().index[:12]
    P = 100 * pd.crosstab(s["kode"], s["jenis"]).loc[top, tg.JENIS] / n[tg.JENIS]
    d = (P["KII"] - P["FGD"])
    b, k = d.abs().idxmax(), d.abs().idxmin()
    return _teks("Tiap baris adalah satu kode. Dua titik menunjukkan bagian kode itu dalam seluruh penerapan kode KII dan FGD. Garis yang panjang berarti kode itu lebih menonjol di satu jenis sesi. " + SATUAN,
                 f"KII memuat {n['KII']} penerapan kode dari {ns['KII']} sesi, FGD {n['FGD']} dari {ns['FGD']} sesi. Selisih terbesar ada pada kode {b}: {_p(P.loc[b, 'KII'])} pada KII dan {_p(P.loc[b, 'FGD'])} pada FGD. "
                 f"Selisih terkecil ada pada kode {k} ({abs(d[k]):.1f} poin persentase).",
                 f"Dari {len(top)} kode teratas, {int((d > 0).sum())} lebih tinggi bagiannya pada KII dan {int((d < 0).sum())} pada FGD.",
                 "Kedua jenis sesi berbeda format, jumlah sesi, dan panduan, jadi selisih bukan ukuran bobot yang sebanding penuh.")


@_aman
def tema_sesi(D):
    s = tg._unik(_seg(D, "tema"), "tema")
    m = pd.crosstab(s["tema"], s["sesi"])
    _butuh(m.shape[1] >= 2 and len(m) >= 2, "kurang dari dua sesi atau tema")
    kol = tg._unik(s).groupby("sesi").size()
    dasar = 100 * kol / kol.sum()
    P = 100 * m.div(m.sum(axis=1), axis=0)
    x = _selisih(P, dasar.reindex(P.columns), tot=m.sum(axis=1))
    semua = int((m > 0).all(axis=1).sum())
    sel = ("" if x is None else
           f"Selisih terbesar ada pada tema {x[0]} ({m.loc[x[0]].sum()} segmen): {_p(P.loc[x[0], x[1]])} berasal dari sesi {x[1]}, padahal sesi itu hanya {_p(dasar[x[1]])} dari semua segmen." if abs(x[2]) >= 10
           else f"Sebaran tema antarsesi mendekati ukuran sesi. Selisih terbesar hanya {abs(x[2]):.0f} poin persentase.")
    return _teks("Tiap baris adalah satu tema dan berjumlah 100%. Sel menunjukkan bagian segmen tema itu yang berasal dari tiap sesi. Bandingkan dengan ukuran sesi: sesi yang besar wajar menyumbang bagian besar.",
                 f"Ada {len(tg._unik(s))} segmen bertema dari {m.shape[1]} sesi. Sesi terbesar {kol.idxmax()} ({kol.max()} segmen, {_p(dasar.max())}), terkecil {kol.idxmin()} ({kol.min()} segmen{_kc(kol.min())}).",
                 f"{semua} dari {len(m)} tema muncul di semua sesi.", sel)


@_aman
def kookurensi(D):
    seg = _seg(D)
    m = ql.kookurensi_kode(seg).iloc[:15, :15]
    _butuh(len(m) >= 3, "kurang dari tiga kode")
    v, d = m.to_numpy(), np.diag(m)
    i, j = np.triu_indices(len(m), 1)
    pas = pd.DataFrame({"a": m.index[i], "b": m.columns[j], "n": v[i, j], "p": 100 * v[i, j] / np.minimum(d[i], d[j])})
    pas = pas[pas["n"] > 0].sort_values("n", ascending=False, kind="stable")
    _butuh(len(pas), "tidak ada segmen dengan dua kode")
    mult = 100 * (seg.groupby(["sesi", "kutipan"]).size() > 1).mean()
    return _teks("Segitiga bawah menghitung segmen yang memuat kedua kode pada baris dan kolom. Kode diurutkan menurut kemiripan, jadi kode yang sering muncul bersama berdekatan. Kode yang sering bersama membahas topik yang saling terkait dalam pembicaraan.",
                 f"{_p(mult)} segmen memuat dua kode atau lebih, sehingga ko-okurensi hanya menyangkut bagian itu. Pasangan terbanyak di antara {len(m)} kode teratas: "
                 + "; ".join(f"{r.a} dan {r.b} ({r.n} segmen, {_p(r.p)} dari segmen kode yang lebih jarang)" for r in pas.head(3).itertuples()) + ".",
                 "Ko-okurensi menunjukkan topik yang dibicarakan bersamaan, bukan hubungan sebab akibat.")


@_aman
def kata_teratas(D):
    seg = _seg(D)
    f = tg._frek(seg).head(25)
    _butuh(len(f) >= 5, "kata belum cukup")
    return _teks("Batang menghitung kemunculan kata dalam kutipan, setelah kata henti dan token yang tampak nama diri dibuang. Frekuensi kata menunjukkan topik yang sering dibicarakan, bukan sikap atau tingkat kepentingan.",
                 f"Kata terbanyak: {_dan(f'{w} ({n})' for w, n in f.head(5).itertuples(index=False))}. Frekuensi turun dari {f['frekuensi'].iloc[0]} pada urutan pertama menjadi {f['frekuensi'].iloc[-1]} pada urutan ke-{len(f)}.",
                 f"Kata dihitung dari {len(tg._unik(seg))} segmen unik. Pembuangan nama memakai aturan sederhana, jadi sisa nama diri masih mungkin ada.")


@_aman
def awan_kii(D):
    seg = _seg(D)
    f = tg._frek(seg).head(5)
    _butuh(len(f) >= 5, "kata belum cukup")
    return _teks("", f"Awan kata merangkum kata dalam kutipan KII dan FGD; ukuran huruf mengikuti frekuensi. Kata yang "
                     f"paling menonjol: {_dan(w for w, _ in f.itertuples(index=False))}. Awan kata hanya gambaran cepat; "
                     "angka pastinya ada pada grafik kata teratas.")


@_aman
def awan_survei(D):
    t = ql.teks_terbuka(D.rt, D.form)
    _butuh(len(t) >= 20, "jawaban terbuka belum cukup")
    return _teks("", f"Awan kata ini berasal dari {len(t)} jawaban terbuka survei dari {t['_id'].nunique()} rumah tangga. "
                     "Ukuran huruf mengikuti frekuensi kata, jadi awan kata ini hanya gambaran cepat dari isi jawaban.")


@_aman
def kata_khas(D):
    s = _seg(D, "kabupaten")
    n = tg._unik(s).groupby("kabupaten").size().sort_values(ascending=False, kind="stable")
    _butuh(len(n) >= 2, "kurang dari dua wilayah")
    hit = pd.concat({k: tg._frek(s[s["kabupaten"] == k]).set_index("kata")["frekuensi"] for k in n.index}, axis=1).fillna(0)
    hit = hit[hit.sum(axis=1) >= 5]
    _butuh(len(hit) >= 8, "kata belum cukup")
    z = tg._logodds_z(hit)
    sesi = s.groupby("kabupaten")["sesi"].nunique()
    return _teks("Tiap panel menampilkan kata yang lebih khas di satu kabupaten/kota dibanding wilayah lain, dengan skor z log-odds berbobot. Skor tinggi berarti kata itu relatif lebih sering dipakai di wilayah tersebut. Ini ukuran deskriptif, bukan uji.",
                 "Kata dengan skor tertinggi: " + "; ".join(f"{k} ({n[k]} segmen{_kc(n[k])}): {_dan(z[k].nlargest(5).index)}" for k in n.index) + ".",
                 (f"{_dan(sesi.index[sesi == 1])} hanya diwakili satu sesi, jadi kata khasnya dapat mencerminkan satu pembicaraan." if (sesi == 1).any() else ""),
                 "Kata khas sering berupa istilah lokal atau nama tempat. Baca bersama kodenya sebelum dijadikan kesimpulan.")


@_aman
def peta_kata_tema(D):
    seg = _seg(D)
    kata = tg._frek(seg).head(15)["kata"].tolist()
    s = tg._unik(_seg(D, "tema"), "tema")
    top = s["tema"].value_counts().head(10)
    _butuh(len(kata) >= 5 and len(top) >= 2, "kata atau tema belum cukup")
    ada = s["kutipan"].map(tg._kata_segmen)
    P = pd.DataFrame({w: [100 * ada[s["tema"] == t].map(lambda x: w in x).mean() for t in top.index] for w in kata}, index=top.index)
    besar = P.loc[top.index[top >= KECIL]].stack().sort_values(ascending=False, kind="stable")
    merata = P.mean().idxmax()
    return _teks("Tiap sel menunjukkan persen segmen suatu tema yang memuat kata itu. Sel gelap menandai kata yang menjadi ciri tema. Kata yang gelap di semua baris adalah kata umum yang kurang membedakan tema.",
                 "Pasangan kata dan tema yang paling tinggi: " + "; ".join(f"{w} pada {t} ({_p(v)} dari {top[t]} segmen)" for (t, w), v in besar.head(3).items()) + "." if len(besar) else
                 f"Tidak ada tema dengan minimal {KECIL} segmen, jadi pasangan kata dan tema tidak dibandingkan.",
                 f"Kata {merata} paling merata, rata-rata {_p(P[merata].mean())} segmen di {len(top)} tema, sehingga kurang membedakan tema.")


# ---------- bagian 5: triangulasi survei dan KII/FGD ----------

@_aman
def triangulasi(D):
    h = tri._header("id")
    t = tri.triangulasi(D.rt, _seg(D), D.form, "id")
    d = t[t[h["kabupaten"]] == tri.SEMUA["id"]].rename(columns={h["kode"]: "kode", h["persen_positif"]: "p", h["segmen"]: "s", h["n"]: "n"})
    d = d.assign(p=d["p"].astype(float), s=d["s"].astype(int)).dropna(subset=["p"])
    _butuh(len(d) >= 3, "kurang dari tiga kode")
    rho = d["p"].corr(d["s"], method="spearman")
    arah = ("Urutan persen survei dan jumlah segmen hampir tidak berkaitan" if abs(rho) < 0.3 else
            "Urutan persen survei dan jumlah segmen cenderung searah" if rho > 0 else "Urutan persen survei dan jumlah segmen cenderung berlawanan")
    kosong = d.loc[d["s"] == 0, "kode"]
    return _teks("Panel kiri menunjukkan persen positif survei rumah tangga untuk indikator yang dipasangkan dengan tiap kode (rata-rata beberapa indikator). Panel kanan menunjukkan jumlah segmen KII dan FGD pada kode itu. Kode yang tinggi di kedua panel mendapat dukungan dari dua sumber.",
                 f"Persen positif survei tertinggi pada {d.loc[d['p'].idxmax(), 'kode']} ({_p(d['p'].max())}) dan terendah pada {d.loc[d['p'].idxmin(), 'kode']} ({_p(d['p'].min())}). "
                 f"Segmen terbanyak pada {d.loc[d['s'].idxmax(), 'kode']} ({d['s'].max()}) dan tersedikit pada {d.loc[d['s'].idxmin(), 'kode']} ({d['s'].min()}).",
                 f"{arah} (rho Spearman = {rho:.2f}, {len(d)} kode), jadi hanya gambaran kasar." if pd.notna(rho) else "",
                 f"Kode tanpa segmen: {_dan(kosong)}." if len(kosong) else "",
                 f"Jumlah jawaban survei terkecil di antara indikator adalah {d['n'].min()}" + (" (n kecil)." if d['n'].min() < KECIL else "."),
                 "Persen positif berasal dari indikator berbeda, jadi tidak sebanding antarkode. Jumlah segmen bergantung pada panduan wawancara dan jumlah sesi.")


@_aman
def konvergensi(D):
    rt, seg = D.rt, _seg(D, "kabupaten")
    kab = [k for k in sn._kab_urut(rt["kabupaten"].dropna()) if k in set(seg["kabupaten"])]
    pasang = [(c, q) for c, qs in TRIANGULASI.items() for q in qs if q in rt]
    _butuh(len(kab) >= 2 and pasang and min(len(rt), len(seg)) >= sn.MIN_N, "wilayah atau data belum cukup")
    p, _ = sn._matriks(rt, rt["kabupaten"], [q for _, q in pasang], kab)
    ns = seg.groupby(["kabupaten", "kode"]).size().unstack(fill_value=0).reindex(index=kab, columns=list(TRIANGULASI), fill_value=0)
    bag = ns.div(seg.groupby("kabupaten").size().reindex(kab), axis=0)
    mq, ms = np.median(bag.to_numpy()), np.nanmedian(p.to_numpy(float))
    d = pd.DataFrame([(c, q, k, p.loc[q, k], int(ns.loc[k, c]), bool(ns.loc[k, c] > 0 and bag.loc[k, c] >= mq)) for c, q in pasang for k in kab if pd.notna(p.loc[q, k])],
                     columns=["kode", "q", "kab", "v", "seg", "tq"])
    _butuh(len(d), "tidak ada sel yang dapat dihitung")
    d["beda"] = (d["v"] >= ms) != d["tq"]
    sama, beda = d[~d["beda"] & d["tq"] & (d["v"] >= ms)], d[d["beda"]]
    kalimat = [f"Dari {len(d)} sel kode, indikator, dan wilayah, {int((~d['beda']).sum())} searah dan {len(beda)} tidak searah ({_p(100 * len(beda) / len(d))}). Median persen survei {ms:.0f}%."]
    if len(sama):
        r = sama.loc[sama["v"].idxmax()]
        kalimat.append(f"Sel searah dengan survei tertinggi: {sn._ind(D.form, r.q, 'id')} di {r.kab}, {_p(r.v)} positif dengan {r.seg} segmen pada kode {r.kode}.")
    else:
        kalimat.append("Tidak ada sel dengan survei dan bobot kualitatif sama-sama tinggi.")
    if len(beda):
        r = beda.loc[(beda["v"] - ms).abs().idxmax()]
        kalimat.append(f"Tidak searah yang paling jauh dari median: {sn._ind(D.form, r.q, 'id')} di {r.kab}, {_p(r.v)} positif. "
                       f"{'Survei tinggi tetapi bobot kualitatif rendah' if r.v >= ms else 'Survei rendah tetapi bobot kualitatif tinggi'} pada kode {r.kode} ({r.seg} segmen).")
        kalimat.append(f"Kode yang paling sering tidak searah: {(g := d.groupby('kode')['beda'].agg(['sum', 'size']).sort_values('sum', ascending=False, kind='stable')).index[0]} ({int(g['sum'].iloc[0])} dari {int(g['size'].iloc[0])} sel).")
    return _teks("Warna sel adalah persen positif survei. Penanda di sel menunjukkan bobot kualitatif, yaitu bagian segmen wilayah itu yang memuat kode terkait. Bingkai tebal menandai sel yang survei dan bobot kualitatifnya tidak searah terhadap median masing-masing.",
                 *kalimat, "Bobot kualitatif bergantung pada panduan wawancara dan jumlah sesi, jadi sel yang tidak searah menjadi bahan penelusuran, bukan bukti bertentangan.")


@_aman
def triangulasi_sebar(D):
    rt, seg = D.rt, _seg(D)
    ns = seg.groupby("kode").size()
    d = pd.DataFrame([(c, q, persen_positif(rt, q), int(ns.get(c, 0))) for c, qs in TRIANGULASI.items() for q in qs if q in rt], columns=["kode", "q", "p", "s"]).dropna(subset=["p"])
    _butuh(len(d) >= 3, "kurang dari tiga pasangan")
    rho = d["p"].corr(d["s"], method="spearman")
    a, b = d.loc[d["p"].idxmax()], d.loc[d["s"].idxmax()]
    sepi = d[(d["p"] >= d["p"].median()) & (d["s"] < d["s"].median())]
    return _teks("Tiap titik adalah satu indikator survei. Sumbu x adalah persen positif, sumbu y adalah jumlah segmen KII dan FGD pada kode yang dipasangkan. Titik sekode sama tinggi, karena segmen dihitung per kode. Titik di kanan atas didukung kuat oleh kedua sumber.",
                 f"Ada {len(d)} indikator dari {d['kode'].nunique()} kode. Persen positif tertinggi: {sn._ind(D.form, a.q, 'id')}, {_p(a.p)} (kode {a.kode}, {a.s} segmen). "
                 f"Segmen terbanyak: kode {b.kode} ({b.s} segmen; indikatornya {_p(d.loc[d['kode'] == b.kode, 'p'].min())} sampai {_p(d.loc[d['kode'] == b.kode, 'p'].max())} positif).",
                 f"{len(sepi)} indikator berada di atas median survei tetapi di bawah median segmen, artinya persen positif surveinya tinggi tetapi segmen kualitatifnya relatif sedikit." if len(sepi)
                 else "Tidak ada indikator yang di atas median survei sekaligus di bawah median segmen.",
                 f"Korelasi peringkat persen dan jumlah segmen {rho:.2f} (rho Spearman, {len(d)} indikator), hanya sebagai petunjuk." if pd.notna(rho) else "",
                 "Hubungan ini asosiasi antarsumber, bukan sebab akibat.")


# ---------- bagian 6: analisis lanjutan ----------

@_aman
def sankey_dampak(D):
    rt = D.rt
    _butuh("q_grup_sampel" in rt, "kolom grup sampel belum ada")
    d = pd.DataFrame({"s": sn.skor_dampak(rt), "adapt": sn.strategi_utama(rt), "grup": rt["q_grup_sampel"]}).dropna(subset=["s", "grup"])
    _butuh(len(d) >= sn.MIN_N, "kurang dari 20 rumah tangga")
    b = sn.BATAS_RENDAH
    d["tinggi"] = d["s"] > b
    pr = lambda k: 100 * (d["s"].eq(0) if k == 0 else d["s"].between(1, b) if k == 1 else d["tinggi"]).mean()  # noqa: E731
    kena = d[d["s"] > 0]
    ad = kena["adapt"].value_counts(normalize=True) * 100
    nama = sn._T["id"]["adapt"]
    g = d.groupby("grup")["tinggi"].agg(["mean", "size"]).assign(mean=lambda x: 100 * x["mean"]).sort_values("mean", ascending=False, kind="stable")
    kal = (f"Bagian dampak tinggi paling besar pada kelompok {_g(D, g.index[0])} ({_p(g['mean'].iloc[0])}, {_n(g['size'].iloc[0])}) "
           f"dan paling kecil pada {_g(D, g.index[-1])} ({_p(g['mean'].iloc[-1])}, {_n(g['size'].iloc[-1])}).") if len(g) > 1 else ""
    return _teks("Pita mengalir dari tingkat dampak (jumlah dari lima dampak, 0 sampai 5) ke strategi penanganan utama, lalu ke kelompok mobilitas. Lebar pita sebanding dengan jumlah rumah tangga. "
                 "Versi interaktif ada di berkas sankey_dampak.html (folder 05_lanjutan/sintesis): buka di peramban dan arahkan kursor ke pita untuk melihat jumlahnya.",
                 f"Dari {len(d)} rumah tangga, {_p(pr(0))} tanpa dampak, {_p(pr(1))} berdampak rendah (skor 1 sampai {b}), dan {_p(pr(2))} berdampak tinggi (skor {b + 1} sampai 5).",
                 (f"Di antara {len(kena)} rumah tangga yang terdampak, kelompok strategi utama terbanyak adalah {nama[ad.index[0]].lower()} ({_p(ad.iloc[0])}) dan {_p(ad.get('tidak', 0))} tidak memakai strategi. "
                  + ("Seri dimenangkan air, jadi bagian air dapat melebihi bagian sebenarnya. " if ad.index[0] == "air" else "")
                  + "Rumah tangga tanpa dampak tidak ditanya strategi, sehingga tercatat sebagai tidak ada strategi." if len(kena) else "Tidak ada rumah tangga terdampak."), kal,
                 "Skor komposit berbobot sama dan hubungan antarkolom adalah asosiasi, bukan sebab akibat.")


@_aman
def skor_dampak(D):
    rt = D.rt
    d = pd.DataFrame({"s": sn.skor_dampak(rt), "kab": rt["kabupaten"]}).dropna()
    _butuh(len(d) >= sn.MIN_N, "kurang dari 20 rumah tangga")
    rng = np.random.default_rng(0)
    def hitung(s):
        lo, hi = sn._ci_rata(s.to_numpy(float), rng)
        return len(s), s.mean(), lo, hi
    sem = hitung(d["s"])
    per = pd.DataFrame({k: hitung(d.loc[d["kab"] == k, "s"]) for k in sn._kab_urut(d["kab"])}, index=["n", "m", "lo", "hi"]).T.sort_values("m", ascending=False, kind="stable")
    a, z = per.iloc[0], per.iloc[-1]
    if len(per) < 2:
        banding = ""
    elif a["lo"] > z["hi"]:
        banding = f"Selang kepercayaan {per.index[0]} dan {per.index[-1]} tidak tumpang tindih, jadi selisih ini lebih besar daripada variasi sampel."
    else:
        banding = f"Selang kepercayaan {per.index[0]} dan {per.index[-1]} tumpang tindih, jadi selisih ini belum dapat dibedakan dari variasi sampel."
    return _teks("Batang kiri menunjukkan sebaran skor 0 sampai 5 tiap wilayah (persen rumah tangga). Titik kanan adalah rata-rata skor dengan selang kepercayaan 95% bootstrap. Selang yang tidak tumpang tindih menandai selisih yang lebih jelas.",
                 f"Rata-rata skor {sem[1]:.2f} (selang {sem[2]:.2f} sampai {sem[3]:.2f}, {_n(sem[0])}); {_p(100 * (d['s'] == 0).mean())} rumah tangga bernilai 0, yaitu tidak terdampak.",
                 f"Rata-rata tertinggi di {per.index[0]} ({a['m']:.2f}, {_n(a['n'])}) dan terendah di {per.index[-1]} ({z['m']:.2f}, {_n(z['n'])})." if len(per) > 1 else "", banding,
                 "Perbedaan antarwilayah adalah asosiasi, bukan sebab akibat.")


@_aman
def heatmap_desa(D):
    rt = D.rt
    desa = sn._desa(rt)
    jml = desa.value_counts()
    ok = list(jml[jml >= sn.MIN_DESA].index)
    _butuh(len(ok) >= 3, "kurang dari tiga desa dengan responden cukup")
    qs = [q for q in INDIKATOR_UTAMA if q in rt]
    p, nj = sn._matriks(rt, desa, qs, ok)
    p = p[p.notna().sum(axis=1) >= 3]
    kecil, x = int((jml[ok] < sn.KECIL).sum()), int((jml < sn.MIN_DESA).sum())
    kal = ""
    if len(p):
        r = (p.max(axis=1) - p.min(axis=1)).idxmax()
        lo, hi = p.loc[r].idxmin(), p.loc[r].idxmax()
        kal = (f"Indikator paling beragam antardesa: {sn._ind(D.form, r, 'id')}, dari {_p(p.loc[r, lo])} di {lo} ({nj.loc[r, lo]} jawaban{_kc(nj.loc[r, lo])}) "
               f"sampai {_p(p.loc[r, hi])} di {hi} ({nj.loc[r, hi]} jawaban{_kc(nj.loc[r, hi])}).")
    return _teks("Tiap baris adalah satu desa dan tiap kolom satu indikator. Warna menunjukkan persen jawaban positif. Desa disusun menurut kemiripan profil, bukan menurut letak. Sel kosong berarti jawaban kurang dari "
                 f"{sn.MIN_SEL}; tanda † menandai desa dengan n kurang dari {sn.KECIL}.",
                 f"Ada {len(ok)} desa dengan minimal {sn.MIN_DESA} responden ({int(jml[ok].sum())} responden)." + (f" {x} desa dengan responden lebih sedikit tidak digambar." if x else "") + " "
                 + (f"{kecil} dari {len(ok)} desa tergolong n kecil, jadi persennya tidak stabil." if kecil else f"Semua desa berukuran {sn.KECIL} responden atau lebih."), kal,
                 "Sampel kuota: gambar ini menggambarkan responden, bukan seluruh desa.")


@_aman
def heatmap_kelompok(D):
    rt = D.rt
    _butuh("q_grup_sampel" in rt and len(rt) >= sn.MIN_N, "grup sampel belum ada")
    grup = rt["q_grup_sampel"]
    urut = sorted(grup.dropna().unique())
    qs = [q for q in INDIKATOR_UTAMA if q in rt]
    p, nj = sn._matriks(rt, grup, qs, urut)
    jml = grup.value_counts()
    nm = p.loc[[q for q in qs if not q.startswith("c_")]].dropna(thresh=2)
    kal = ""
    if len(nm):
        r = (nm.max(axis=1) - nm.min(axis=1)).idxmax()
        lo, hi = nm.loc[r].idxmin(), nm.loc[r].idxmax()
        kal = f"Di antara indikator nonmobilitas, selisih terbesar antarkelompok pada {sn._ind(D.form, r, 'id')}: {_p(nm.loc[r, hi])} pada {_g(D, hi)} ({nj.loc[r, hi]} jawaban{_kc(nj.loc[r, hi])}) dan {_p(nm.loc[r, lo])} pada {_g(D, lo)} ({nj.loc[r, lo]} jawaban{_kc(nj.loc[r, lo])})."
    return _teks("Tiap kolom adalah satu kelompok sampel dan tiap baris satu indikator. Warna menunjukkan persen jawaban positif. Kelompok dibentuk dari riwayat mobilitas, jadi baris mobilitas berbeda antarkolom menurut rancangan dan tidak dibaca sebagai temuan.",
                 "Ukuran kelompok: " + _dan(f"{_g(D, g)} ({_n(jml[g])})" for g in urut) + ".", kal,
                 f"{int(p.isna().sum().sum())} sel kosong karena jawaban kurang dari {sn.MIN_SEL}.",
                 "Selisih antarkelompok adalah asosiasi dan tidak diuji di sini.")


@_aman
def waktu_pergi(D):
    rt, pergi = D.rt, D.pergi
    _butuh({"_id", "c_tahun_pergi"} <= set(pergi.columns), "kolom tahun pergi belum ada")
    tahun = pergi["c_tahun_pergi"].astype("string").str.extract(r"((?:19|20)\d\d)")[0].astype(float)
    d = pergi.assign(tahun=tahun).merge(rt[["_id", "kabupaten"]], on="_id").dropna(subset=["tahun", "kabupaten"])
    _butuh(len(d) >= sn.MIN_N, "kurang dari 20 anggota dengan tahun")
    th = d["tahun"].astype(int)
    vc, mx = th.value_counts(), th.max()
    kab = d["kabupaten"].value_counts()
    return _teks("Tiap batang menunjukkan jumlah anggota rumah tangga yang pergi pada tahun itu, dibagi menurut wilayah asal. Tahun sebelum 2011 digabung. Form hanya mencatat tahun, bukan bulan.",
                 f"{len(d)} anggota punya tahun yang terbaca; {len(pergi) - len(d)} isian tanpa tahun atau wilayah tidak dihitung. Tahun terbanyak {vc.index[0]} ({vc.iloc[0]} anggota, {_p(100 * vc.iloc[0] / len(d))}), median tahun {int(th.median())}.",
                 f"{_p(100 * (th >= mx - 2).mean())} anggota pergi pada {mx - 2} sampai {mx} dan {_p(100 * (th <= 2010).mean())} pada 2010 atau sebelumnya. Wilayah asal terbanyak: {kab.index[0]} ({kab.iloc[0]} anggota).",
                 "Tahun berasal dari ingatan responden dan dapat meleset. Tahun terakhir mungkin belum penuh, jadi batang terakhir belum tentu menggambarkan satu tahun lengkap.")


@_aman
def bubble_tema(D):
    d = _seg(D, "kabupaten", "tema")
    _butuh(len(d) >= sn.MIN_N, "kurang dari 20 segmen")
    tab = pd.crosstab(d["tema"], d["kabupaten"])
    tab = tab[sn._kab_urut(tab.columns)]
    (tm, kb), n = tab.stack().idxmax(), tab.stack().max()
    satu = tab.index[(tab > 0).sum(axis=1) == 1]
    return _teks("Luas lingkaran sebanding dengan jumlah penerapan kode untuk satu tema di satu wilayah, dan angkanya tercetak. Bandingkan lingkaran dalam baris yang sama, tetapi ingat bahwa kolom dengan lebih banyak sesi punya lingkaran lebih besar. " + SATUAN,
                 f"Ada {len(d)} penerapan kode bertema: {_dan(f'{k} {tab[k].sum()}' for k in tab.columns)}. Lingkaran terbesar: tema {tm} di {kb} ({n}).",
                 f"{len(satu)} dari {len(tab)} tema hanya terkode di satu wilayah" + (f" ({_dan(satu[:3])})." if len(satu) else ".") if len(satu) else f"Semua {len(tab)} tema terkode di lebih dari satu wilayah.",
                 f"Jumlah sesi: {_sesi_kab(d)}.")


@_aman
def sankey_tema(D):
    d = _seg(D, "kabupaten", "tema", "kode")
    _butuh(len(d) >= sn.MIN_N, "kurang dari 20 segmen")
    t1 = d["tema"].value_counts()
    k1 = d.loc[d["tema"] == t1.index[0], "kode"].value_counts()
    return _teks(f"Pita mengalir dari wilayah ke tema, lalu ke kode. Lebar pita sebanding dengan jumlah penerapan kode. Hanya {sn.TOP_TEMA} tema dan {sn.TOP_KODE} kode teratas yang ditampilkan; sisanya digabung. " + SATUAN,
                 f"Ada {len(d)} penerapan kode. {sn.TOP_TEMA} tema teratas memuat {_p(100 * t1.head(sn.TOP_TEMA).sum() / len(d))} dan {sn.TOP_KODE} kode teratas memuat {_p(100 * d['kode'].value_counts().head(sn.TOP_KODE).sum() / len(d))} dari semuanya.",
                 f"Tema terbesar adalah {t1.index[0]} ({t1.iloc[0]} penerapan, {_p(100 * t1.iloc[0] / len(d))}); kode terbanyak di dalamnya {k1.index[0]} ({_p(100 * k1.iloc[0] / t1.iloc[0])} dari tema itu).",
                 f"Jumlah sesi berbeda ({_sesi_kab(d)}), jadi wilayah dengan lebih banyak sesi tampak lebih besar.")


@_aman
def alur_mobilitas(D):
    rt, pergi, f = D.rt, D.pergi, D.form
    _butuh({"track", "q_grup_sampel"} <= set(rt.columns) and {"c_alasan_kering", "c_tujuan"} <= set(pergi.columns), "kolom mobilitas belum ada")
    pp = pergi.dropna(subset=["c_alasan_kering", "c_tujuan"])
    _butuh(len(pp), "belum ada anggota yang pergi")
    tr, g = rt["track"].value_counts(), rt["q_grup_sampel"].value_counts()
    a, t = pp["c_alasan_kering"].value_counts(), pp["c_tujuan"].value_counts()
    jalur = pp.groupby(["c_alasan_kering", "c_tujuan"]).size()
    al, tu = (lambda k: label_pilihan(f, "c_alasan_kering", k, "id")), (lambda k: label_pilihan(f, "c_tujuan", k, "id"))
    return _teks("Pita mengalir dari track ke kelompok sampel, lalu ke jawaban apakah kekeringan menjadi alasan pergi, lalu ke tujuan. Dua kolom pertama menghitung rumah tangga, dua kolom terakhir menghitung anggota yang pergi. Lebar pita sebanding dengan jumlahnya.",
                 f"{len(rt)} rumah tangga: {_dan(f'Track {k} {v}' for k, v in tr.sort_index().items())}. Kelompok: {_dan(f'{_g(D, k)} {v}' for k, v in g.sort_index().items())}.",
                 f"{len(pp)} anggota pergi. Kekeringan sebagai alasan pergi: {_dan(f'"{al(k)}" {_p(100 * v / len(pp))}' for k, v in a.items())}.",
                 f"Tujuan terbanyak: {tu(t.index[0])} ({_p(100 * t.iloc[0] / len(pp))}). Jalur terbesar dari alasan ke tujuan: \"{al(jalur.idxmax()[0])}\" lalu {tu(jalur.idxmax()[1])} ({jalur.max()} anggota).",
                 "Jumlah anggota kecil, jadi bagian-bagian jalur mudah bergeser." if len(pp) < 50 else "", "Alur ini menggambarkan keterkaitan jawaban, bukan sebab akibat.")


def _pergi(D, q, apa, tambah=lambda vc: ""):
    pergi, f = D.pergi, D.form
    _butuh(q in pergi.columns and pergi[q].notna().any(), "belum ada anggota yang pergi")
    d = pergi.dropna(subset=[q]).merge(D.rt[["_id", "track"]], on="_id", how="left")
    vc = d[q].value_counts()
    nama = lambda v: f'"{label_pilihan(f, q, v, "id")}"'  # noqa: E731
    trk = d["track"].value_counts()
    per = ("Menurut track: " + "; ".join(f"Track {k} ({_n(v)}) paling banyak {nama(d.loc[d['track'] == k, q].value_counts().index[0])}" for k, v in trk.sort_index().items()) + ".") if len(trk) > 1 else ""
    jarang = int((vc < 5).sum())
    return _teks(f"Batang menunjukkan persen anggota yang pergi menurut {apa}, dengan jumlah anggota di sampingnya. Persen dihitung dari anggota, bukan dari rumah tangga.",
                 f"{len(d)} anggota yang pergi menjawab ({_n(len(d))}). Jawaban terbanyak {nama(vc.index[0])} ({vc.iloc[0]}, {_p(100 * vc.iloc[0] / len(d))})"
                 + (f", lalu {nama(vc.index[1])} ({vc.iloc[1]}, {_p(100 * vc.iloc[1] / len(d))})." if len(vc) > 1 else "."),
                 tambah(vc), f"{jarang} dari {len(vc)} kategori punya kurang dari 5 anggota." if jarang else "", per,
                 "Satu rumah tangga dapat memiliki lebih dari satu anggota yang pergi, jadi jawaban anggota satu rumah tangga saling berkaitan.")


@_aman
def alasan_pergi(D):
    return _pergi(D, "c_alasan_kering", "apakah kekeringan menjadi alasan pergi",
                  lambda vc: f"Kekeringan disebut sebagai alasan utama atau salah satu alasan oleh {_p(100 * (vc.get('alasan_utama', 0) + vc.get('salah_satu', 0)) / vc.sum())} anggota ({vc.get('alasan_utama', 0) + vc.get('salah_satu', 0)} dari {vc.sum()}).")


@_aman
def tujuan_pergi(D):
    return _pergi(D, "c_tujuan", "tujuan")


@_aman
def adaptasi_kabupaten(D):
    rt = D.rt
    y = lg._adaptasi(rt, D.form)
    _butuh(len(y) >= lg.MIN_RT and "kabupaten" in rt, "kurang dari 10 rumah tangga terdampak")
    kab = rt.loc[y.index, "kabupaten"]
    nk = kab.value_counts()
    tot = (100 * y.mean()).sort_values(ascending=False, kind="stable")
    per = pd.DataFrame({k: 100 * y[kab == k].mean() for k in sorted(kab.dropna().unique())})
    r = (per.max(axis=1) - per.min(axis=1)).idxmax()
    ind = lambda q: _s(D, q)  # noqa: E731
    gap = per.loc[r].max() - per.loc[r].min()
    bag = (f"Strategi paling beragam antarwilayah: {ind(r)}, {_p(per.loc[r].max())} di {per.loc[r].idxmax()} dan {_p(per.loc[r].min())} di {per.loc[r].idxmin()}." if gap >= 10
           else f"Pola antarwilayah mirip: selisih terbesar hanya {gap:.0f} poin persentase ({ind(r)}).")
    return _teks("Tiap baris adalah satu strategi adaptasi dan tiap kolom satu wilayah. Sel menunjukkan persen rumah tangga terdampak yang menjawab ya. Kolom Semua adalah gabungan.",
                 f"{len(y)} rumah tangga terdampak menjawab. Strategi paling umum: {ind(tot.index[0])} ({_p(tot.iloc[0])}) dan {ind(tot.index[1])} ({_p(tot.iloc[1])}). Paling jarang: {ind(tot.index[-1])} ({_p(tot.iloc[-1])}).",
                 bag, "Jumlah rumah tangga terdampak per wilayah: " + ", ".join(f"{k} ({_n(v)})" for k, v in nk.sort_index().items()) + ".",
                 "Selisih antarwilayah adalah asosiasi dan belum diuji.")


@_aman
def adaptasi_track(D):
    rt = D.rt
    y = lg._adaptasi(rt, D.form)
    _butuh(len(y) >= lg.MIN_RT and "track" in rt, "kurang dari 10 rumah tangga terdampak")
    trk = rt.loc[y.index, "track"]
    _butuh(all((trk == x).any() for x in "AB"), "hanya satu track")
    rows = []
    for q in lg._urut_total(y):
        (ka, na), (kb, nb) = ((int(y.loc[trk == x, q].sum()), int(y.loc[trk == x, q].notna().sum())) for x in "AB")
        if na and nb:
            (la, ha), (lb, hb) = wilson(ka, na), wilson(kb, nb)
            rows.append((q, 100 * ka / na, 100 * kb / nb, la > hb or lb > ha))
    d = pd.DataFrame(rows, columns=["q", "a", "b", "pisah"])
    _butuh(len(d), "belum ada strategi yang dapat dibandingkan")
    d["sel"] = (d["a"] - d["b"]).abs()
    ind = lambda q: _s(D, q)  # noqa: E731
    top, pisah = d.loc[d["sel"].idxmax()], d[d["pisah"]].sort_values("sel", ascending=False, kind="stable")
    kal = (f"{len(pisah)} dari {len(d)} strategi punya selang Wilson 95% yang terpisah, misalnya {'; '.join(f'{ind(r.q)} (Track A {_p(r.a)}, Track B {_p(r.b)})' for r in pisah.head(3).itertuples())}." if len(pisah)
           else f"Tidak ada strategi dengan selang yang terpisah. Selisih terbesar {top['sel']:.0f} poin pada {ind(top.q)}, belum dapat dibedakan dari variasi sampel.")
    return _teks("Titik adalah persen rumah tangga terdampak yang memakai strategi itu, garis tipis adalah selang kepercayaan Wilson 95%. Selang yang tidak saling tumpang tindih menandai selisih yang lebih jelas. Track A: pernah ada yang pergi; Track B: tetap tinggal.",
                 f"Track A {_n((trk == 'A').sum())}, Track B {_n((trk == 'B').sum())} rumah tangga terdampak.", kal,
                 f"Selisih terbesar: {ind(top.q)}, Track A {_p(top.a)} dan Track B {_p(top.b)}." if len(pisah) else "",
                 "Pemeriksaan tumpang tindih selang hanya petunjuk, bukan uji formal. Selisih adalah asosiasi, bukan sebab akibat.")


@_aman
def kombinasi_adaptasi(D):
    y = lg._adaptasi(D.rt, D.form)
    _butuh(len(y) >= lg.MIN_RT, "kurang dari 10 rumah tangga terdampak")
    himp = Counter(frozenset(r.index[r == 1]) for _, r in y.iterrows())
    kosong = himp.pop(frozenset(), 0)
    pakai = sum(himp.values())
    _butuh(pakai, "belum ada rumah tangga yang memakai strategi")
    kom = sorted(himp.items(), key=lambda kv: (-kv[1], len(kv[0]), sorted(kv[0])))[:12]
    tunggal = 100 * sum(n for k, n in himp.items() if len(k) == 1) / pakai
    top, n1 = kom[0]
    nama = " + ".join(sorted(_s(D, q) for q in top))
    dom = (f"Kombinasi terbanyak: {nama}, dipakai {n1} rumah tangga ({_p(100 * n1 / pakai)})." if n1 / pakai >= 0.1
           else f"Tidak ada kombinasi yang dominan: yang terbanyak ({nama}) hanya dipakai {n1} rumah tangga ({_p(100 * n1 / pakai)}).")
    return _teks("Batang atas adalah jumlah rumah tangga untuk tiap kombinasi strategi. Titik yang tersambung di bawahnya menunjukkan strategi yang dipakai bersama dalam kombinasi itu.",
                 f"{pakai} dari {len(y)} rumah tangga terdampak memakai minimal satu strategi; {kosong} tidak memakai satupun. Ada {len(himp)} kombinasi berbeda.", dom,
                 f"{_p(tunggal)} pengguna memakai satu strategi saja dan {_p(100 - tunggal)} memakai dua atau lebih. {len(kom)} kombinasi teratas mencakup {_p(100 * sum(n for _, n in kom) / pakai)} pengguna.",
                 "Rumah tangga yang menjawab sedikit, jadi kombinasi yang jarang mudah bergeser." if pakai < 100 else "")


@_aman
def korelasi_indikator(D):
    rt = D.rt
    qs = [q for q in INDIKATOR_UTAMA if q in rt and rt[q].notna().sum() >= lg.MIN_RT]
    _butuh(len(qs) >= 3, "kurang dari tiga indikator")
    b = pd.DataFrame({q: rt[q].isin(POSITIF.get(q, {"ya"})).astype(float).where(rt[q].notna()) for q in qs})
    phi, nn = b.corr(min_periods=lg.MIN_RT), b.notna().astype(int).T @ b.notna().astype(int)
    i, j = np.tril_indices(len(qs), -1)
    d = pd.DataFrame({"a": [qs[x] for x in i], "b": [qs[x] for x in j], "phi": phi.to_numpy()[i, j], "n": nn.to_numpy()[i, j]}).dropna(subset=["phi"])
    _butuh(len(d), "tidak ada pasangan yang dapat dihitung")
    ind = lambda r: f"{sn._ind(D.form, r.a, 'id')} dan {sn._ind(D.form, r.b, 'id')}"  # noqa: E731
    pos, neg = d.loc[d["phi"].idxmax()], d.loc[d["phi"].idxmin()]
    kuat = int((d["phi"].abs() >= 0.3).sum())
    return _teks("Tiap sel adalah koefisien phi antara dua indikator ya atau tidak, dari -1 sampai 1. Angka kecil di bawahnya adalah jumlah rumah tangga yang menjawab keduanya. Nilai di sekitar 0 berarti tidak ada hubungan; |phi| 0.3 atau lebih dibaca sedang.",
                 f"Dari {len(d)} pasangan yang dapat dihitung, {kuat} berkoefisien |phi| 0.3 atau lebih. Hubungan positif terkuat: {ind(pos)} (phi = {pos.phi:.2f}, {_n(pos.n)}).",
                 f"Hubungan negatif terkuat: {ind(neg)} (phi = {neg.phi:.2f}, {_n(neg.n)})." if neg.phi <= -0.1 else f"Tidak ada hubungan negatif yang menonjol (phi terendah {neg.phi:.2f}).",
                 "Indikator dampak hanya ditanyakan pada rumah tangga terdampak, jadi n tiap pasangan berbeda. Sebagian pasangan terkait lewat alur kuesioner dan koefisien ini asosiasi, bukan sebab akibat.")


@_aman
def jaringan_kode(D):
    seg = _seg(D)
    frek = seg.groupby("kode").size().sort_values(ascending=False, kind="stable")
    Gr = lanjutan._graf(lg._satuan(seg, set(frek.index[:lg.TOP_JARINGAN])))
    _butuh(Gr.number_of_nodes() >= 5, "kurang dari lima kode terhubung")
    kom = sorted(nx.community.louvain_communities(Gr, weight="weight", seed=42), key=lambda c: (-len(c), sorted(c)))
    (a, b, w) = max(Gr.edges(data="weight"), key=lambda e: e[2])
    return _teks(f"Tiap titik adalah satu kode ({lg.TOP_JARINGAN} kode teratas) dan ukurannya mengikuti jumlah segmen. Garis menghubungkan kode yang muncul pada segmen yang sama, makin tebal makin sering; hanya garis terkuat digambar. Warna menandai komunitas hasil algoritma Louvain.",
                 f"{Gr.number_of_nodes()} kode dan {Gr.number_of_edges()} pasangan ko-okurensi membentuk {len(kom)} komunitas. Pasangan terkuat: {a} dan {b} ({w} segmen).",
                 "Komunitas terbesar: " + "; ".join(f"{i} ({len(c)} kode, antara lain {_dan(sorted(c, key=lambda v: -frek[v])[:3])})" for i, c in enumerate(kom[:3], 1)) + ".",
                 "Komunitas adalah pengelompokan algoritma (seed tetap), bukan tema yang ditetapkan tim, dan dapat berubah bila data bertambah.")


@_aman
def sentralitas(D):
    seg = _seg(D)
    Gr = lanjutan._graf(lg._satuan(seg))
    _butuh(Gr.number_of_nodes() >= 5, "kurang dari lima kode terhubung")
    for *_, e in Gr.edges(data=True):
        e["jarak"] = 1 / e["weight"]
    d = pd.DataFrame({"deg": dict(Gr.degree(weight="weight")), "bet": nx.betweenness_centrality(Gr, weight="jarak"), "frek": nx.get_node_attributes(Gr, "frekuensi")})
    d = d.sort_values("deg", ascending=False, kind="stable")
    rho = d["deg"].corr(d["frek"], method="spearman")
    b = d["bet"].idxmax()
    ikut = ("Derajat berbobot hampir mengikuti frekuensi kode, jadi kode yang sering dipakai otomatis tampak sentral. Betweenness lebih informatif tentang kode penghubung antarkelompok."
            if rho >= 0.8 else "Derajat berbobot tidak sepenuhnya mengikuti frekuensi kode, jadi urutan ini membawa informasi di luar jumlah segmen.")
    return _teks("Panel kiri adalah derajat berbobot, yaitu jumlah ko-okurensi kode dengan kode lain. Panel kanan adalah betweenness, yaitu seberapa sering kode menjadi penghubung jalur terdekat antarkode lain. Kode dengan betweenness tinggi menjembatani kelompok topik.",
                 f"Derajat berbobot tertinggi: {_dan(f'{k} ({int(r.deg)})' for k, r in d.head(3).iterrows())}. Betweenness tertinggi: {b} ({d.loc[b, 'bet']:.3f}), "
                 f"{'termasuk dalam' if b in d.index[:15] else 'di luar'} 15 kode yang digambar.",
                 f"{ikut} Korelasi peringkat derajat dan frekuensi {rho:.2f}." if pd.notna(rho) else "",
                 f"Graf dibangun dari {len(Gr)} kode dan {len(tg._unik(seg))} segmen unik.")


# ---------- daftar bagian untuk ricd/buku.py ----------

BAGIAN = [
    {"judul": "Analisis tematik KII dan FGD",
     "pengantar": "Bagian ini meringkas hasil pengodean transkrip KII dan FGD. Pertanyaannya: kode dan tema apa yang paling sering muncul, di wilayah dan jenis sesi mana, dan kata apa yang dipakai.\n\n"
                  "Satuan analisis adalah segmen berkode, yaitu satu potongan pembicaraan, bukan orang. Satu segmen dapat membawa lebih dari satu kode, jadi jumlah penerapan kode lebih besar daripada jumlah segmen unik. "
                  "Penjelasan di bawah tiap grafik menyebut satuan yang dipakai.\n\n"
                  "Baca angka sebagai hitungan pembicaraan, bukan persen peserta atau persen penduduk. Jumlah sesi berbeda antarkabupaten/kota, sehingga jumlah mentah sebagian mencerminkan jumlah sesi. "
                  "Sesinya sedikit, hasil tidak dapat digeneralisasi, dan kurva saturasi hanya petunjuk kasar.",
     "isi": [(G + "saturasi.png", "narasi_tematik.saturasi"), (G + "tema_teratas.png", "narasi_tematik.tema_teratas"), (G + "kode_teratas.png", "narasi_tematik.kode_teratas"),
             (G + "tema_kabupaten.png", "narasi_tematik.tema_kabupaten"), (G + "kode_per_kabupaten.png", "narasi_tematik.kode_per_kabupaten"),
             (G + "kode_jenis.png", "narasi_tematik.kode_jenis"), (G + "tema_sesi.png", "narasi_tematik.tema_sesi"), (G + "kookurensi.png", "narasi_tematik.kookurensi"),
             ("03_tematik/wordcloud_kii_fgd.png", "narasi_tematik.awan_kii"), ("03_tematik/wordcloud_survei.png", "narasi_tematik.awan_survei"),
             (G + "kata_teratas.png", "narasi_tematik.kata_teratas"), (G + "kata_khas.png", "narasi_tematik.kata_khas"), (G + "peta_kata_tema.png", "narasi_tematik.peta_kata_tema")]},
    {"judul": "Triangulasi survei dan KII/FGD",
     "pengantar": "Bagian ini mempertemukan survei rumah tangga dengan KII dan FGD. Tiap kode pada codebook dipasangkan dengan satu atau beberapa indikator survei, lalu persen positif survei dibandingkan dengan jumlah segmen kualitatif pada kode itu.\n\n"
                  "Dua sumber yang menunjuk ke arah sama menambah keyakinan, sedangkan yang tidak searah menjadi bahan penelusuran. Survei menghitung persen rumah tangga, kualitatif menghitung segmen, jadi keduanya dibandingkan menurut urutan atau median, bukan menurut angka mentah.\n\n"
                  "Bobot kualitatif bergantung pada panduan wawancara dan jumlah sesi. Topik yang jarang muncul belum tentu kurang penting. Hubungan yang ditunjukkan adalah asosiasi, bukan sebab akibat.",
     "isi": [(T3 + "triangulasi.png", "narasi_tematik.triangulasi"), (T4 + "konvergensi.png", "narasi_tematik.konvergensi"), (T5 + "triangulasi_sebar.png", "narasi_tematik.triangulasi_sebar")]},
    {"judul": "Analisis lanjutan",
     "pengantar": "Bagian ini memuat analisis tambahan atas survei dan data kualitatif: skor dampak, perbandingan menurut desa dan kelompok sampel, mobilitas, strategi adaptasi, korelasi antarindikator, dan jaringan kode.\n\n"
                  "Satu grafik, sankey_dampak, juga tersedia sebagai berkas interaktif sankey_dampak.html di folder 05_lanjutan/sintesis. Buka di peramban untuk melihat jumlah pada tiap pita.\n\n"
                  "Semua hasil berasal dari sampel kuota. Persen gabungan antarlokasi dibobot menurut jumlah penduduk, uji tidak dibobot, dan hasil menggambarkan responden. Perbedaan antarkelompok adalah asosiasi dan tidak diuji kecuali disebut. Kelompok kecil ditandai n kecil.",
     "isi": [(T4 + "sankey_dampak.png", "narasi_tematik.sankey_dampak"), (T4 + "skor_dampak.png", "narasi_tematik.skor_dampak"), (T4 + "heatmap_desa.png", "narasi_tematik.heatmap_desa"),
             (T4 + "heatmap_kelompok.png", "narasi_tematik.heatmap_kelompok"), (T4 + "waktu_pergi.png", "narasi_tematik.waktu_pergi"), (T4 + "bubble_tema.png", "narasi_tematik.bubble_tema"),
             (T4 + "sankey_tema.png", "narasi_tematik.sankey_tema"), (T5 + "alur_mobilitas.png", "narasi_tematik.alur_mobilitas"), (T5 + "alasan_pergi.png", "narasi_tematik.alasan_pergi"),
             (T5 + "tujuan_pergi.png", "narasi_tematik.tujuan_pergi"), (T5 + "adaptasi_kabupaten.png", "narasi_tematik.adaptasi_kabupaten"), (T5 + "adaptasi_track.png", "narasi_tematik.adaptasi_track"),
             (T5 + "kombinasi_adaptasi.png", "narasi_tematik.kombinasi_adaptasi"), (T5 + "korelasi_indikator.png", "narasi_tematik.korelasi_indikator"),
             (T5 + "jaringan_kode.png", "narasi_tematik.jaringan_kode"), (T5 + "sentralitas.png", "narasi_tematik.sentralitas")]},
]
