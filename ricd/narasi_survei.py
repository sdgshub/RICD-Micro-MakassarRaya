"""Narasi berbasis data untuk tiga bagian survei di ricd/buku.py: status survei, profil dan dampak, uji silang.

Setiap fungsi menerima D (buku.muat) dan mengembalikan interpretasi Markdown. Angka dihitung saat dijalankan;
data kosong menghasilkan catatan singkat, bukan galat. Tidak ada nama responden atau enumerator.
"""
import textwrap
from functools import wraps

import numpy as np
import pandas as pd

from . import analysis, periksa, profil, teknis
from .config import INDIKATOR_UTAMA, POTONG
from .form import TEKS, label_tanya
from .silang_lanjut import MIN_N, T

CATAT = "*Data belum tersedia untuk grafik ini.*"
MOBILITAS = {"c_ada_pergi", "c_pindah_6h", "c_ingin_pindah", "c_rencana_pindah"}
DESAIN = ("track", "q_grup_sampel")  # ditentukan dari riwayat mobilitas
ARTI = {"q_pernah_terdampak": "melaporkan pernah terdampak kekeringan", "b_ganti_sumber_air": "harus mengganti sumber air utama",
        "b_beli_air": "harus membeli air", "b_pendapatan_rt": "melaporkan pendapatan lebih rendah (agak, jauh, atau hampir tidak ada)",
        "b_hasil_panen_hilang": "kehilangan seperempat hasil panen atau lebih", "b_layanan_terganggu": "layanan dasarnya terganggu",
        "b_bantuan_cukup": "menyatakan bantuan cukup (sebagian besar atau sepenuhnya)",
        "c_ada_pergi": "memiliki anggota pergi satu bulan atau lebih", "c_pindah_6h": "pernah pindah seluruh anggotanya",
        "c_ingin_pindah": "pernah ingin atau perlu pindah", "c_rencana_pindah": "berencana pindah dalam 12 bulan"}


def _aman(f):
    @wraps(f)
    def g(D):
        try:
            return f(D) or CATAT
        except Exception as e:  # narasi tidak boleh menghentikan notebook; jenis galat tetap terlihat
            return f"*Narasi tidak dapat dihitung dari data ini ({type(e).__name__}).*"
    return g


def _teks(cara, *temuan):  # cara tetap di pemanggil sebagai catatan penulis, tidak ditampilkan
    return " ".join(temuan)


def _n(n):
    return f"n = {int(n)}" + (", n kecil" if n < 20 else "")


def _pot(g):
    return T["id"]["pot_pendek"][g].lower().replace(" rt", " RT")


def _tgl(t):
    return f"{t:%d/%m/%Y}"


def _p(p):
    return "tidak dapat diuji" if pd.isna(p) else ("p BH < 0.001" if p < 0.001 else f"p BH = {p:.3f}")


def _sig(p):
    return "tidak dapat diuji" if pd.isna(p) else "signifikan" if p < 0.05 else "tidak signifikan"


# ---------- bagian 1: status survei dan mutu data ----------

def _capaian(D):
    """Kuota 400 per sel (desa x track x jenis kelamin) dengan jumlah final dari D.cek."""
    f = D.cek[D.cek["status"] == "final"].groupby(["desa_baku", "track", "jenis_kelamin"]).size().rename("final")
    k = periksa.kuota_sel().merge(f.rename_axis(["desa", "track", "jenis_kelamin"]).reset_index(), how="left")
    k["final"] = k["final"].fillna(0).astype(int)
    k["kurang"] = (k["kuota_400"] - k["final"]).clip(lower=0)
    return k


@_aman
def capaian_desa(D):
    k = _capaian(D)
    t, f = int(k["kuota_400"].sum()), int(k["final"].sum())
    d = k.groupby("desa", sort=False)[["kuota_400", "final"]].sum()
    d["kurang"] = (d["kuota_400"] - d["final"]).clip(lower=0)  # kelebihan sel ikut mengisi target desa
    s = D.cek["status"].value_counts()
    cara = ("Setiap desa punya dua batang: target (kuota 400 yang diskalakan dari kuota 420) dan jumlah responden final. "
            "Batang final yang lebih pendek berarti desa itu belum memenuhi target.")
    kurang = d[d["kurang"] > 0].sort_values("kurang", ascending=False)
    hasil = [f"Responden final {f} dari target {t} ({f / t * 100:.0f}%); {s.get('cadangan', 0)} cadangan dan "
             f"{s.get('dikeluarkan', 0)} dikeluarkan dari {len(D.cek)} submission.",
             f"{(d['final'] >= d['kuota_400']).sum()} dari {len(d)} desa sudah mencapai target desa."]
    if len(kurang):
        r = kurang.iloc[0]
        hasil.append(f"Kekurangan terbesar ada di {kurang.index[0]}: final {int(r['final'])} dari {int(r['kuota_400'])} "
                     f"(kurang {int(r['kurang'])}). Total kekurangan {int(d['kurang'].sum())} responden; kelebihan pada satu sel "
                     "(misalnya Track B) dihitung untuk target total desa.")
    return _teks(cara, *hasil)


@_aman
def kurva_kumulatif(D):
    k = periksa.kuota_sel().groupby("kecamatan", sort=False)["kuota_400"].sum()
    c = D.cek[D.cek["kecamatan"].isin(k.index)].assign(w=lambda x: pd.to_datetime(x["_submission_time"]) + pd.Timedelta(hours=7))
    n = c["kecamatan"].value_counts().reindex(k.index, fill_value=0)
    por = (n / k * 100).sort_values()
    hari = max((c["w"].max().normalize() - c["w"].min().normalize()).days + 1, 1)
    cara = ("Tiap garis adalah jumlah submission kumulatif satu kecamatan menurut waktu kirim (WIB); garis putus adalah target "
            "kuota 400 kecamatan itu. Garis yang mendatar berarti tidak ada submission baru.")
    return _teks(cara, f"{len(c)} submission dari {_tgl(c['w'].min())} sampai {_tgl(c['w'].max())} ({hari} hari kalender), "
                 f"rata-rata {len(c) / hari:.0f} per hari; pada hari terakhir ({_tgl(c['w'].max())}) {int((c['w'].dt.normalize() == c['w'].max().normalize()).sum())}.",
                 f"Submission terhadap target tertinggi di {por.index[-1]} ({n[por.index[-1]]} dari {k[por.index[-1]]}, {por.iloc[-1]:.0f}%) "
                 f"dan terendah di {por.index[0]} ({n[por.index[0]]} dari {k[por.index[0]]}, {por.iloc[0]:.0f}%).",
                 f"Hitungan ini mencakup semua submission, termasuk yang kemudian dikeluarkan atau menjadi cadangan; "
                 f"{len(D.cek) - len(c)} submission lain memuat kecamatan di luar daftar kuota.")


@_aman
def kuota_sel(D):
    k = _capaian(D)
    k = k[k["kuota_400"] > 0]
    penuh = int((k["final"] >= k["kuota_400"]).sum())
    jk = k.groupby(["track", "jenis_kelamin"])[["kuota_400", "final", "kurang"]].sum().sort_values("kurang", ascending=False)
    top = k.sort_values(["kurang", "desa"], ascending=[False, True]).head(3)
    cara = ("Setiap kotak adalah satu sel kuota (desa, track, jenis kelamin) berisi final/kuota 400. Warna makin gelap berarti "
            "makin penuh. Sel yang kurang tidak diisi dari sel lain.")
    sebut = "; ".join(f"{r.desa} track {r.track} {periksa._t(r.jenis_kelamin, 'id').lower()} ({r.final}/{r.kuota_400})"
                      for r in top.itertuples() if r.kurang)
    return _teks(cara, f"{penuh} dari {len(k)} sel sudah penuh; {len(k) - penuh} sel masih kurang, total {int(k['kurang'].sum())} responden.",
                 f"Menurut track dan jenis kelamin, kekurangan terbesar ada pada track {jk.index[0][0]} "
                 f"{periksa._t(jk.index[0][1], 'id').lower()} (kurang {int(jk.iloc[0]['kurang'])} responden dari kuota {int(jk.iloc[0]['kuota_400'])}).",
                 f"Sel dengan kekurangan terbanyak: {sebut}." if sebut else "Semua sel sudah memenuhi kuota.")


@_aman
def durasi(D):
    d = D.cek["durasi_menit"].dropna()
    q1, m, q3 = d.quantile([0.25, 0.5, 0.75])
    lebih, pendek = d[d > teknis.BATAS_DURASI], d[d < 10]
    cara = ("Histogram durasi wawancara dalam menit; garis putus adalah median seluruh data. Durasi di atas "
            f"{teknis.BATAS_DURASI} menit tidak digambar tetapi tetap dihitung.")
    return _teks(cara, f"Median durasi {m:.1f} menit (rentang antarkuartil {q1:.1f} sampai {q3:.1f}) dari {len(d)} submission.",
                 f"{len(lebih)} submission ({len(lebih) / len(d) * 100:.0f}%) lebih dari {teknis.BATAS_DURASI} menit"
                 f"{f', terlama {lebih.max():.0f} menit' if len(lebih) else ''}; {len(pendek)} submission kurang dari 10 menit"
                 f"{f', terpendek {d.min():.1f} menit' if len(pendek) else ''}.",
                 "Durasi sangat panjang kemungkinan berarti formulir dibuka kembali setelah jeda; periksa sebelum dipakai."
                 if len(lebih) else "Tidak ada durasi yang melewati batas gambar.")


@_aman
def peringatan(D):
    c = D.cek
    kel, per = teknis._hitung(c["alasan_keluar"]), teknis._hitung(c["peringatan"])
    ada = int((c["peringatan"].fillna("") != "").sum())
    sebut = lambda s, k=3: ", ".join(f"{periksa._t(i, 'id').lower()} ({v})" for i, v in s.head(k).items())  # noqa: E731
    cara = ("Batang biru adalah alasan submission dikeluarkan, batang abu adalah peringatan. Peringatan hanya menandai data "
            "untuk dicek dan tidak mengeluarkan responden.")
    return _teks(cara, f"Dari {len(c)} submission, {int((c['status'] == 'dikeluarkan').sum())} dikeluarkan"
                 f"{f' ({sebut(kel)})' if len(kel) else ''}.",
                 f"{ada} submission ({ada / len(c) * 100:.0f}%) memuat paling sedikit satu peringatan"
                 f"{f'; terbanyak: {sebut(per)}' if len(per) else ''}.")


@_aman
def enumerator(D):
    d = D.cek["durasi_menit"].dropna()
    cara = ("Dua panel berbagi sumbu yang sama: jumlah submission dan median durasi per enumerator. Enumerator ditulis dengan "
            "kode E01, E02, dan seterusnya menurut jumlah submission terbanyak, tanpa nama.")
    return _teks(cara, "Pembagian beban kerja per enumerator terlihat pada grafik dengan kode E01, E02, dan seterusnya. "
                 f"Sebagai pembanding, median durasi seluruh {len(d)} submission adalah {d.median():.1f} menit.",
                 "Beda beban kerja atau durasi antar kode perlu dicek lewat supervisi sebelum dibaca sebagai masalah mutu.")


# ---------- bagian 2: profil dan dampak kekeringan ----------

def _frek(D, q, cara, extra=None):
    rt = D.rt
    t = analysis.frekuensi(rt, D.form, q, "id")
    n = int(t["n"].sum())
    if not n:
        return None
    urut = t.sort_values("n", ascending=False, kind="stable")
    terdampak = int((rt["q_pernah_terdampak"] == "ya").sum())
    hasil = [f"Dasar hitung: responden yang menjawab, {_n(n)}."]
    if q.startswith("b_"):
        hasil[0] = (f"Pertanyaan ini hanya diajukan kepada rumah tangga yang melaporkan pernah terdampak ({terdampak} dari "
                    f"{len(rt)} responden); jumlah yang menjawab {_n(n)}." + (" Sisanya tidak ditanya menurut alur kuesioner atau tidak menjawab." if n < terdampak else ""))
    r = urut.iloc[0]
    if q not in ARTI or len(urut) > 2:
        hasil.append(f"Jawaban terbanyak: {urut.index[0]} ({r['persen']:.0f}%, {int(r['n'])})"
                     + (f", lalu {urut.index[1]} ({urut.iloc[1]['persen']:.0f}%, {int(urut.iloc[1]['n'])})." if len(urut) > 1 and urut.iloc[1]["n"] else "."))
    if q in ARTI:
        a, m = analysis._positif(rt, q)
        k = analysis._kolom(rt, q)
        p, lo, hi = analysis.persen_berbobot(k.isin(analysis.POSITIF.get(q, {"ya"})), analysis.bobot(rt).reindex(k.index))
        hasil.append(f"Rumah tangga yang {ARTI[q]}: {a} dari {m} responden; {p:.0f}% setelah dibobot populasi (CI Wilson 95% {lo:.0f}% sampai {hi:.0f}%).")
    return _teks(cara, *hasil, *(extra(rt) if extra else []))


def _desain(rt):
    a = int((rt["track"] == "A").sum())
    return [f"Track A (sampel dipilih karena ada riwayat pindah) berisi {a} dari {len(rt)} responden, jadi persen ini mengikuti "
            "komposisi sampel kuota dan bukan prevalensi populasi."]


def _skip(rt):
    t = sorted(rt.loc[rt["c_ingin_pindah"].notna(), "track"].dropna().unique())
    return [f"Pertanyaan ini hanya diajukan pada track {', '.join(t)}, sehingga persen ini tidak mewakili track lain."] if t else []


def _sampel(rt):
    return ["Persen gabungan antarlokasi dibobot menurut jumlah penduduk lokasi; angka per lokasi dan per desa tidak terpengaruh. Sampel berbasis kuota, jadi hasil tetap menggambarkan responden."]


@_aman
def frek_q_pernah_terdampak(D):
    return _frek(D, "q_pernah_terdampak", "Satu batang per jawaban dengan persen dari seluruh responden. Jawaban ini menentukan "
                 "siapa yang ditanya pertanyaan dampak di grafik berikutnya.", _sampel)


def _sej(D, v):
    from . import sejarah
    d = sejarah.baca(D.rt)
    t = sejarah.frekuensi(d[v].dropna(), v, "id")
    return d, t, int(t["n"].sum())


def sejarah_kat(v):
    from . import sejarah
    return sejarah.KAT[v]


def _pct(t, k):
    return f"{t.loc[k, 'persen']:.0f}% ({int(t.loc[k, 'n'])})" if k in t.index else "0%"


@_aman
def sejarah_tahun(D):
    d, t, n = _sej(D, "tahun")
    tahun = ["2026", "2025", "2024", "2023", "2020 sampai 2022", "2019 atau sebelumnya"]
    ada = t.loc[[k for k in tahun if k in t.index]].sort_values("n", ascending=False)
    urut = list(ada.index)
    return (f"Dari {n} rumah tangga yang pernah terdampak, {ada['n'].sum()} menyebut satu tahun terparah. Yang paling sering "
            f"disebut adalah {urut[0]}, {_pct(t, urut[0])}, disusul {urut[1]} {_pct(t, urut[1])} dan {urut[2]} {_pct(t, urut[2])}. "
            f"Sebanyak {_pct(t, 'Sama setiap tahun')} menjawab kekeringan sama parahnya setiap tahun, dan {_pct(t, 'Bukan kekeringan')} "
            "menceritakan masalah lain seperti air keruh atau gangguan PDAM. Survei berlangsung pada kemarau 2026, sehingga "
            "ingatan tentang tahun berjalan kemungkinan lebih kuat daripada tahun sebelumnya.")


@_aman
def sejarah_lama(D):
    d, t, n = _sej(D, "lama")
    bulan = d.loc[d["lama"].isin(list(sejarah_kat("lama"))[:5]), "lama_nilai"].dropna().astype(float)  # tanpa "bukan kekeringan"
    angka = t.loc[[k for k in list(sejarah_kat("lama"))[:5] if k in t.index]].sort_values("n", ascending=False).index
    return (f"Dari {n} jawaban, {len(bulan)} menyebut lama yang dapat dihitung, dengan median {bulan.median():.0f} bulan. "
            f"Kelompok terbanyak adalah {angka[0].lower()} {_pct(t, angka[0])} dan {angka[1].lower()} {_pct(t, angka[1])}, sedangkan {_pct(t, 'Sepanjang kemarau, tanpa angka')} hanya menyebut sepanjang musim kemarau. "
            f"Sebanyak {_pct(t, 'Bukan kekeringan atau saat musim hujan')} justru menggambarkan gangguan air saat musim hujan "
            "atau masalah selain kekeringan.")


@_aman
def sejarah_jumlah(D):
    d, t, n = _sej(D, "jumlah")
    return (f"Pertanyaan ini meminta jumlah kemarau bermasalah dalam 10 tahun. Dari {n} jawaban, {_pct(t, 'Setiap tahun')} "
            f"menyebut setiap tahun, {_pct(t, '1 kali')} sekali, dan {_pct(t, 'Tidak pernah')} tidak pernah mengalami masalah serius. "
            f"Sebanyak {_pct(t, 'Menjawab dampak, bukan jumlah')} menjawab dengan dampak, bukan jumlah, sehingga pertanyaan ini "
            "perlu dibaca bersama grafik dampak dan perlu dirumuskan ulang bila survei diulang.")


@_aman
def sejarah_frekuensi(D):
    d, t, n = _sej(D, "frekuensi")
    return (f"Dibanding 10 tahun lalu, {_pct(t, 'Lebih sering')} rumah tangga merasa kekeringan lebih sering, {_pct(t, 'Sama')} "
            f"merasa sama, dan {_pct(t, 'Lebih jarang')} merasa lebih jarang. Sebanyak {_pct(t, 'Tidak disebut')} tidak menyebut "
            f"frekuensi dalam jawabannya (n = {n}).")


@_aman
def sejarah_dampak(D):
    d, t, n = _sej(D, "dampak")
    return (f"Untuk dampak, {_pct(t, 'Lebih parah')} rumah tangga menilai kekeringan sekarang lebih parah, {_pct(t, 'Lebih ringan')} "
            f"lebih ringan, dan {_pct(t, 'Sama')} sama (n = {n}). Sebagian jawaban lebih ringan menyebut perubahan sumber air, "
            "seperti beralih ke PDAM atau membuat sumur bor.")


@_aman
def sejarah_dampak_kabupaten(D):
    from . import sejarah
    x = sejarah.baca(D.rt).dropna(subset=["dampak"])
    pr = pd.crosstab(x["kabupaten"], x["dampak"], normalize="index") * 100
    n = x["kabupaten"].value_counts()
    teks = [f"{k} {pr.loc[k].get('Lebih parah', 0):.0f}% lebih parah (n = {n[k]})" for k in pr.index]
    return ("Persen rumah tangga yang menilai dampak lebih parah: " + "; ".join(teks) + ". Jumlah per kabupaten/kota kecil, "
            "jadi selisih antarwilayah dibaca sebagai petunjuk, bukan perbedaan yang teruji.")


@_aman
def frek_b_beli_air(D):
    return _frek(D, "b_beli_air", "Persen rumah tangga terdampak yang harus membeli air selama kekeringan.")


@_aman
def frek_b_ganti_sumber_air(D):
    return _frek(D, "b_ganti_sumber_air", "Persen rumah tangga terdampak yang harus mengganti sumber air utama.")


@_aman
def frek_b_pendapatan_rt(D):
    return _frek(D, "b_pendapatan_rt", "Satu batang per kategori perubahan pendapatan dibanding tahun biasa, persen dari rumah "
                 "tangga terdampak yang menjawab. Tiga kategori terbawah dihitung sebagai pendapatan lebih rendah.")


@_aman
def frek_b_hasil_panen_hilang(D):
    return _frek(D, "b_hasil_panen_hilang", "Satu batang per kategori porsi hasil panen yang hilang, persen dari rumah tangga "
                 "terdampak yang menjawab. Tiga kategori teratas (seperempat atau lebih) dihitung sebagai kehilangan berarti.")


@_aman
def frek_b_layanan_terganggu(D):
    return _frek(D, "b_layanan_terganggu", "Persen rumah tangga terdampak yang layanan dasarnya, seperti kesehatan atau sekolah, terganggu.")


@_aman
def adaptasi(D):
    rt = D.rt
    a = analysis.adaptasi(rt, D.form, "id").sort_values("persen", ascending=False, kind="stable")
    a = a[a["n_jawab"] > 0]
    if a.empty:
        return None
    sebut = ", ".join(f"{textwrap.shorten(i, 80)} ({r.persen:.0f}%)" for i, r in a.head(3).iterrows())
    n = int(a["n_jawab"].max())
    cara = ("Satu batang per strategi adaptasi: persen rumah tangga terdampak yang menjawab ya. Satu rumah tangga dapat memakai "
            "banyak strategi, jadi batang tidak berjumlah 100%.")
    return _teks(cara, f"Persen dihitung dari rumah tangga terdampak yang menjawab ({_n(n)}; seluruh rumah tangga terdampak {int((rt['q_pernah_terdampak'] == 'ya').sum())}).",
                 f"Tiga strategi tersering: {sebut}.",
                 f"{int((a['persen'] >= 25).sum())} dari {len(a)} strategi dipakai oleh paling sedikit seperempat rumah tangga; "
                 f"yang paling jarang {a['persen'].iloc[-1]:.0f}%.")


@_aman
def frek_b_bantuan_cukup(D):
    return _frek(D, "b_bantuan_cukup", "Satu batang per kategori kecukupan bantuan, persen dari rumah tangga yang menerima bantuan "
                 "dan menjawab. Pertanyaan ini tidak diajukan kepada rumah tangga yang tidak menerima bantuan.")


@_aman
def frek_c_ada_pergi(D):
    return _frek(D, "c_ada_pergi", "Persen seluruh responden yang melaporkan ada anggota rumah tangga pergi tinggal atau bekerja "
                 "di tempat lain satu bulan atau lebih dalam 10 tahun terakhir.", _desain)


@_aman
def frek_c_ingin_pindah(D):
    return _frek(D, "c_ingin_pindah", "Persen responden yang menjawab pernah ingin atau perlu pindah karena kekeringan.", _skip)


# ---------- bagian 3: uji silang ----------

def _uji(D):
    """(A, B) dari uji_silang.xlsx dengan kolom q, g, level, n, pct, lo, hi, p_bh, v; (None, None) bila berkas belum ada."""
    p = D.o / "02_cross_section" / "uji" / "uji_silang.xlsx"
    if not p.exists():
        return None, None
    t = T["id"]
    qs = {label_tanya(D.form, q, "id"): q for q in INDIKATOR_UTAMA}
    gs = {(label_tanya(D.form, g, "id") if g in D.form["tanya"] else TEKS["id"].get(g, g)): g for g in POTONG}
    a, b = (pd.read_excel(p, sheet_name=s) for s in t["sheet"][:2])
    for x in (a, b):
        x["q"], x["g"] = x[t["ind"]].map(qs), x[t["pot"]].map(gs)
    return (a.rename(columns={t["kel"]: "level", t["pct"]: "pct", t["lo"]: "lo", t["hi"]: "hi"}),
            b.rename(columns={t["p_bh"]: "p_bh", t["v"]: "v"}))


def _ind(q):
    return T["id"]["ind_pendek"].get(q, q).lower()


def _banding(a, b, g):
    """Satu baris per indikator: kelompok tertinggi dan terendah (n >= MIN_N), selisih, p BH, V."""
    r = []
    for q, d in a[a["g"] == g].groupby("q", sort=False):
        d = d[d["n"] >= MIN_N]
        if len(d) < 2:
            continue
        hi, lo = d.loc[d["pct"].idxmax()], d.loc[d["pct"].idxmin()]
        u = b[(b["g"] == g) & (b["q"] == q)]
        r.append({"q": q, "hi": hi["level"], "phi": hi["pct"], "nhi": hi["n"], "lo": lo["level"], "plo": lo["pct"], "nlo": lo["n"],
                  "gap": hi["pct"] - lo["pct"], "p": u["p_bh"].iloc[0] if len(u) else np.nan, "v": u["v"].iloc[0] if len(u) else np.nan})
    return pd.DataFrame(r)


def _kal(r):
    return (f"{_ind(r.q)}, yaitu {r.hi} {r.phi:.0f}% ({_n(r.nhi)}) dibanding {r.lo} {r.plo:.0f}% ({_n(r.nlo)}), selisih {r.gap:.0f} "
            f"poin persentase, {_sig(r.p)} ({_p(r.p)}, V = {r.v:.2f})")


def _forest(D, g):
    a, b = _uji(D)
    if a is None:
        return None
    r = _banding(a, b, g)
    if r.empty:
        return None
    pot = _pot(g)
    cara = (f"Tiap baris adalah satu indikator; titik adalah persen jawaban positif per kelompok {pot} dan garis adalah CI Wilson 95%. "
            "Garis yang tumpang tindih berarti selisih belum pasti. Kelompok dengan n < 10 tidak digambar.")
    mob = r[r["q"].isin(MOBILITAS)] if g in DESAIN else r.iloc[:0]
    if g in DESAIN:
        cara += (f" Track dan grup sampel ditentukan dari riwayat mobilitas, sehingga hubungan {pot} dengan indikator mobilitas "
                 "berasal dari desain sampel dan bukan temuan.")
    r = r.drop(mob.index)
    sig = r[r["p"] < 0.05].sort_values("v", ascending=False)
    top = r.sort_values("gap", ascending=False).iloc[0]
    sembunyi = int(((a["g"] == g) & (a["n"] < MIN_N)).sum())
    hasil = [f"Dari {len(r)} indikator yang dapat dibandingkan menurut {pot}, {len(sig)} berbeda signifikan antar kelompok "
             f"(p BH < 0.05)." + (f" {len(mob)} indikator mobilitas tidak dihitung karena dibentuk desain." if len(mob) else ""),
             f"Selisih terbesar ada pada {_kal(top)}."]
    lain = sig[sig["q"] != top["q"]]
    if len(lain):
        hasil.append("Berbeda signifikan juga: " + "; ".join(f"{_ind(x.q)} (V = {x.v:.2f})" for x in lain.head(3).itertuples()) + ".")
    if sembunyi:
        hasil.append(f"{sembunyi} kombinasi indikator dan kelompok dengan n < {MIN_N} tidak ditampilkan di grafik.")
    return _teks(cara, *hasil)


@_aman
def forest_track(D):
    return _forest(D, "track")


@_aman
def forest_kabupaten(D):
    return _forest(D, "kabupaten")


@_aman
def forest_d_jenis_kelamin(D):
    return _forest(D, "d_jenis_kelamin")


@_aman
def asosiasi(D):
    a, b = _uji(D)
    if b is None or b.empty:
        return None
    b = b.assign(desain=b["g"].isin(DESAIN) & b["q"].isin(MOBILITAS))
    ok = b[b["v"].notna()]
    sig = ok[ok["p_bh"] < 0.05]
    bebas = ok[~ok["desain"]].sort_values("v", ascending=False)
    cara = ("Sel adalah Cramer's V antara indikator (baris) dan variabel pemotong (kolom): mendekati 0 berarti hampir tanpa "
            "asosiasi, mendekati 1 berarti kuat. Satu bintang p BH < 0.05, dua bintang p BH < 0.01. n/a berarti tidak dapat diuji.")
    hasil = [f"{len(ok)} dari {len(b)} uji dapat dihitung; {len(sig)} signifikan setelah koreksi BH.",
             "Jumlah uji signifikan per variabel pemotong: " + ", ".join(
                 f"{T['id']['pot_pendek'][g]} {int((sig['g'] == g).sum())}" for g in POTONG if g in set(b["g"])) + "."]
    if len(bebas):
        r = bebas.iloc[0]
        hasil.append(f"Asosiasi terkuat di luar pasangan bawaan desain: {_ind(r.q)} dengan {_pot(r.g)} "
                     f"(V = {r.v:.2f}, n = {int(r.n)}, {_sig(r.p_bh)}, {_p(r.p_bh)}).")
    d = ok[ok["desain"]]
    if len(d):
        hasil.append(f"{int((d['p_bh'] < 0.05).sum())} dari {len(d)} pasangan track atau grup sampel dengan indikator mobilitas "
                     "signifikan; ini sebagian dibentuk desain sampel dan tidak dibaca sebagai temuan.")
    return _teks(cara, *hasil)


def _silang(D, q, g):
    a, b = _uji(D)
    if a is None:
        return None
    d = a[(a["q"] == q) & (a["g"] == g)]
    if d.empty:
        return None
    u = b[(b["q"] == q) & (b["g"] == g)]
    pot = _pot(g)
    cara = (f"Satu batang per kelompok {pot}, dibagi menurut jawaban dan berjumlah 100%. Ringkasan di bawah memakai persen rumah tangga "
            f"yang {ARTI[q]}. Pertanyaan ini hanya diajukan kepada rumah tangga yang melaporkan pernah terdampak.")
    kel = "; ".join(f"{r.level} {r.pct:.0f}% ({_n(r.n)})" for r in d.itertuples())
    hasil = [f"Rumah tangga yang {ARTI[q]} menurut {pot}: {kel}."]
    if len(d) > 1:
        hi, lo = d.loc[d["pct"].idxmax()], d.loc[d["pct"].idxmin()]
        hasil.append(f"Selisih tertinggi dan terendah {hi['pct'] - lo['pct']:.0f} poin persentase ({hi['level']} dan {lo['level']}).")
    if len(u):
        r = u.iloc[0]
        hasil.append(f"Uji asosiasi: {_sig(r['p_bh'])} ({_p(r['p_bh'])}, V = {r['v']:.2f}, n = {int(r['n'])}); "
                     f"{'selisih ini belum dapat dibedakan dari kebetulan.' if not r['p_bh'] < 0.05 else 'ini asosiasi pada sampel, bukan sebab akibat.'}")
    return _teks(cara, *hasil)


@_aman
def silang_b_beli_air_kabupaten(D):
    return _silang(D, "b_beli_air", "kabupaten")


@_aman
def silang_b_beli_air_track(D):
    return _silang(D, "b_beli_air", "track")


@_aman
def silang_b_pendapatan_rt_kabupaten(D):
    return _silang(D, "b_pendapatan_rt", "kabupaten")


@_aman
def silang_b_pendapatan_rt_track(D):
    return _silang(D, "b_pendapatan_rt", "track")


# ---------- profil responden: satu narasi per grafik profil_NN (total) dan profil_NN_<potong> ----------

def _kecil(s):
    """Huruf awal kecil kecuali singkatan (PDAM, SMA)."""
    return s if s[:2].isupper() else s[:1].lower() + s[1:]


def _profil_teks(D, j, g=None):
    d, urut = profil.profil(D.rt)
    v = list(urut)[j - 1]
    if g is None:
        f = d[v].value_counts()
        pr = f / f.sum() * 100
        lalu = f", lalu {_kecil(pr.index[1])} ({pr.iloc[1]:.0f}%)" if len(pr) > 1 else ""
        return (f"{v}: terbanyak {_kecil(pr.index[0])} ({pr.iloc[0]:.0f}%){lalu}; {_n(f.sum())}." + (" Kategori berasal dari isian teks bebas yang dikelompokkan dengan kata kunci." if j <= 5 else ""))
    x = d[[v, g]].dropna()
    t = pd.crosstab(x[g], x[v])
    if min(t.shape) < 2:
        return f"Belum ada variasi {_kecil(v)} antar kelompok untuk dibandingkan."
    pr = t.div(t.sum(axis=1), axis=0) * 100
    p = profil.chi2_contingency(t.to_numpy())[1]
    k = pr.var().idxmax()  # kategori yang paling berbeda antar kelompok
    hi, lo = pr[k].idxmax(), pr[k].idxmin()
    beda = "berbeda nyata antar kelompok" if p < 0.05 else "tidak berbeda nyata antar kelompok"
    return (f"Perbedaan terbesar pada {_kecil(k)}: {pr.loc[hi, k]:.0f}% di {hi} ({_n(t.loc[hi].sum())}) dan "
            f"{pr.loc[lo, k]:.0f}% di {lo} ({_n(t.loc[lo].sum())}). Sebaran {_kecil(v)} {beda} (chi-kuadrat p {profil._p(p)}).")


@_aman
def profil_donut(D):
    d, urut = profil.profil(D.rt)
    return ("Komposisi responden: " + "; ".join(
        f"{_kecil(v)} terbanyak {_kecil(d[v].value_counts().index[0])} ({d[v].value_counts(normalize=True).iloc[0] * 100:.0f}%)"
        for v in urut if d[v].notna().any()) + ".")


for _j in range(1, len(profil.TEKS_BEBAS) + len(profil.ANGKA) + 1):
    globals()[f"profil_{_j:02d}"] = _aman(lambda D, j=_j: _profil_teks(D, j))
    for _g in ("kabupaten", "desa"):
        globals()[f"profil_{_j:02d}_{_g}"] = _aman(lambda D, j=_j, g=_g: _profil_teks(D, j, g))


P0, P1, P2 = "00_data_check/grafik/", "01_deskriptif/grafik/", "02_cross_section/"
BAGIAN = [
    {"judul": "Status survei",
     "pengantar": ("Bagian ini menunjukkan capaian survei terhadap kuota 400 responden final per desa.\n\n"
                   "Kuota tiap sel desa x track x jenis kelamin diisi lebih dulu. Kelebihan pada sel yang sudah penuh, misalnya "
                   "Track B, dipakai untuk mengisi sisa target total desa yang sama, tidak dipindah ke desa lain."),
     "isi": [(P0 + "capaian_desa.png", "narasi_survei.capaian_desa")]},
    {"judul": "Profil responden",
     "pengantar": ("Bagian ini menggambarkan siapa responden: pekerjaan kepala rumah tangga, pendidikan, sumber air utama, status "
                   "rumah, perlindungan sosial, umur, ukuran rumah tangga, dan lama tinggal. Setiap variabel ditampilkan untuk seluruh "
                   "responden, lalu menurut kabupaten/kota dan menurut desa/kelurahan.\n\n"
                   "Pekerjaan, pendidikan, sumber air, status rumah, dan perlindungan sosial diisi enumerator sebagai teks bebas, lalu "
                   "dikelompokkan dengan kata kunci (daftar isian per kategori ada di profil.xlsx, sheet kategori). Perbedaan antar "
                   "kelompok diuji dengan chi-kuadrat; di tingkat desa n sekitar 33 sampai 39 per desa, jadi selisih kecil tidak dibaca "
                   "sebagai perbedaan."),
     "isi": [("01_deskriptif/profil/grafik/donut_total.png", "narasi_survei.profil_donut")] +
            [(f"01_deskriptif/profil/grafik/{g}.png", f"narasi_survei.profil_{j:02d}{s}")
             for j in range(1, len(profil.TEKS_BEBAS) + len(profil.ANGKA) + 1)
             for g, s in ((f"profil_{j:02d}", ""), (f"profil_{j:02d}_kabupaten", "_kabupaten"), (f"donut_{j:02d}_desa", "_desa"))]},
    {"judul": "Profil dan dampak kekeringan",
     "pengantar": ("Bagian ini menggambarkan responden yang terdampak kekeringan dan bentuk dampaknya pada air, pendapatan, "
                   "panen, layanan, adaptasi, bantuan, serta mobilitas.\n\n"
                   "Pertanyaan dampak (kode b_) hanya dijawab oleh rumah tangga yang melaporkan pernah terdampak. Persen pada "
                   "grafik dampak dan adaptasi dihitung dari kelompok itu saja, bukan dari seluruh responden. Pertanyaan mobilitas "
                   "(kode c_) diajukan kepada seluruh responden, kecuali yang dicatat pada temuannya.\n\n"
                   "Persen gabungan antarlokasi dibobot menurut jumlah penduduk lokasi; angka per lokasi dan per desa tidak terpengaruh. Grafik menggambarkan responden."),
     "isi": [(P1 + "frek_q_pernah_terdampak.png", "narasi_survei.frek_q_pernah_terdampak")] +
            [(f"01_deskriptif/sejarah/grafik/sejarah_{v}.png", f"narasi_survei.sejarah_{v}")
             for v in ("tahun", "lama", "jumlah", "frekuensi", "dampak", "dampak_kabupaten")] +
            [(P1 + "frek_b_beli_air.png", "narasi_survei.frek_b_beli_air"),
             (P1 + "frek_b_ganti_sumber_air.png", "narasi_survei.frek_b_ganti_sumber_air"),
             (P1 + "frek_b_pendapatan_rt.png", "narasi_survei.frek_b_pendapatan_rt"),
             (P1 + "frek_b_hasil_panen_hilang.png", "narasi_survei.frek_b_hasil_panen_hilang"),
             (P1 + "frek_b_layanan_terganggu.png", "narasi_survei.frek_b_layanan_terganggu"),
             (P1 + "adaptasi.png", "narasi_survei.adaptasi"),
             (P1 + "frek_b_bantuan_cukup.png", "narasi_survei.frek_b_bantuan_cukup"),
             (P1 + "frek_c_ada_pergi.png", "narasi_survei.frek_c_ada_pergi"),
             (P1 + "frek_c_ingin_pindah.png", "narasi_survei.frek_c_ingin_pindah")]},
    {"judul": "Perbandingan antar kelompok",
     "pengantar": ("Bagian ini membandingkan indikator utama menurut track sampel, kabupaten atau kota, dan jenis kelamin. Persen "
                   "jawaban positif ditampilkan dengan CI Wilson 95%, dan hubungan antar variabel diuji dengan chi-kuadrat "
                   "(Fisher untuk tabel 2x2 dengan harapan kecil).\n\n"
                   "Semua p-value dikoreksi Benjamini-Hochberg (BH) atas seluruh uji. Kata signifikan hanya dipakai untuk p BH "
                   "< 0.05. Hasilnya asosiasi, bukan sebab akibat.\n\n"
                   "Track dan grup sampel ditentukan dari riwayat mobilitas, jadi hubungannya dengan indikator mobilitas berasal "
                   "dari desain sampel. Kelompok kecil (n < 20) perlu dibaca hati-hati."),
     "isi": [(P2 + "uji/forest_track.png", "narasi_survei.forest_track"), (P2 + "uji/forest_kabupaten.png", "narasi_survei.forest_kabupaten"),
             (P2 + "uji/forest_d_jenis_kelamin.png", "narasi_survei.forest_d_jenis_kelamin"),
             (P2 + "uji/asosiasi.png", "narasi_survei.asosiasi"),
             (P2 + "grafik/silang_b_beli_air_kabupaten.png", "narasi_survei.silang_b_beli_air_kabupaten"),
             (P2 + "grafik/silang_b_beli_air_track.png", "narasi_survei.silang_b_beli_air_track"),
             (P2 + "grafik/silang_b_pendapatan_rt_kabupaten.png", "narasi_survei.silang_b_pendapatan_rt_kabupaten"),
             (P2 + "grafik/silang_b_pendapatan_rt_track.png", "narasi_survei.silang_b_pendapatan_rt_track")]},
]
