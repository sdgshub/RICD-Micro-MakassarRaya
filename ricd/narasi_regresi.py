"""Narasi bagian 7 (analisis regresi) untuk ricd/buku.py: pengantar, cara membaca hasil, satu fungsi per keluarga model, dan ringkasan.

Semua kalimat dihitung dari output/id/06_regresi/regresi.xlsx (lembar koefisien, kecocokan, penyaringan) dan kurva.json (angka kurva prediksi dari
ricd/regresi_kurva.py); ambang diambil dari ricd/regresi.py.
"""
import json
import re
from zipfile import BadZipFile

import pandas as pd
from statsmodels.stats.multitest import multipletests

from .regresi import DISPERSI, EPV, HASIL, MAKS_HILANG, MAKS_VIF, MIN_KASUS
from .regresi import T as _T

ALPHA = 0.05
SEDANG = 0.10   # batas "mendekati": p BH di bawah ini tetapi belum signifikan
PNG = "06_regresi/"
TIDAK_ADA = "*Hasil regresi belum tersedia pada data ini (`06_regresi/regresi.xlsx` tidak terbaca).*"

PENGANTAR = f"""Tabel silang membandingkan dua variabel sekali jalan. Regresi menimbang beberapa variabel sekaligus, sehingga satu hubungan dapat
dilihat setelah variabel lain diperhitungkan. Contohnya: apakah perempuan lebih sering berada di Track A setelah lama tinggal dan jumlah
anggota rumah tangga disamakan. Di sini regresi dipakai untuk menyaring dan menguji asosiasi, bukan untuk meramal atau membuktikan sebab.

Empat keluarga model menjawab empat pertanyaan:

- **Model 1a dan 1b (logit biner).** Apa yang berasosiasi dengan odds rumah tangga berada di Track A (pernah pindah) dibanding Track B?
  Model 1a memakai semua responden, model 1b hanya responden yang pernah terdampak. Hasilnya odds ratio (OR).
- **Model 2 (logit ordinal).** Apa yang berasosiasi dengan berada di kategori lebih tinggi pada hasil bertingkat, misalnya penurunan pendapatan?
  Hasilnya OR.
- **Model 3 (logit multinomial).** Apa yang membedakan rumah tangga yang pindah seluruhnya atau anggotanya bermigrasi dari yang memilih tetap
  tinggal? Hasilnya relative risk ratio (RRR).
- **Model 4 (Poisson dan negatif binomial).** Apa yang berasosiasi dengan jumlah, misalnya jumlah strategi koping atau bulan kekurangan air?
  Hasilnya incidence rate ratio (IRR).

Batas yang sama berlaku untuk semua model. Sampel berkuota dan tanpa bobot, jadi hasil menggambarkan responden, bukan populasi. Porsi Track A
ditetapkan oleh desain kuota, sehingga tingkat odds Track A bukan prevalensi; yang dibaca hanya perbedaan antar kelompok. Data bersifat
lintas-seksi: arah sebab tidak dapat ditentukan. Prediktor disaring dari banyak kandidat sebelum model dipasang, sehingga nilai p cenderung
terlalu optimistis. Baca semua hasil sebagai petunjuk yang perlu diperiksa lagi, bukan sebagai uji akhir."""


# ---------- pembantu ----------
def _baca(D):
    """(koefisien, kecocokan, penyaringan) dari regresi.xlsx, atau None bila berkas atau lembar tidak terbaca."""
    try:
        x = pd.read_excel(D.o / "06_regresi" / "regresi.xlsx", sheet_name=["koefisien", "kecocokan", "penyaringan"])
        for v in x.values():
            v["model"] = v["model"].astype(str)
        k = x["koefisien"].dropna(subset=["rasio"]).copy()
        k[["p (Wald)", "p (BH)"]] = k[["p (Wald)", "p (BH)"]].fillna(1.0)
        return k, x["kecocokan"], x["penyaringan"]
    except (OSError, ValueError, KeyError, BadZipFile):
        return None


def _kecil(s):
    return s[:1].lower() + s[1:]


def _p(p, nama="p"):
    return f"{nama} < 0.001" if p < 0.001 else f"{nama} = {p:.3f}"


def _md(kepala, baris):
    return "\n".join(["| " + " | ".join(kepala) + " |", "|" + "---|" * len(kepala)] + ["| " + " | ".join(b) + " |" for b in baris])


def _subjek(label):
    """Subjek kalimat dari label 'X (vs Y)' atau 'X (per Z)'."""
    m = re.match(r"(.+?) \((vs|per) (.+)\)$", str(label))
    if not m:
        return str(label)
    n, jenis, z = m.groups()
    return f"{n} dibanding {z}" if jenis == "vs" else f"Setiap tambahan {z if z[0].isdigit() else 'satu ' + z} pada {_kecil(n)}"


def _kiri(var):
    return str(var).split(" vs ")[0].replace(" + ", " atau ")


def _frasa(mid, hasil, var):
    if mid == "2":
        return f"odds berada di kategori lebih tinggi pada {_kecil(re.sub(r' [(].*', '', hasil))}"
    if mid == "3":
        return f"risiko relatif {_kiri(var)} (dibanding tetap tinggal)"
    return "odds berada di Track A" if mid in ("1a", "1b") else f"rata-rata {_kecil(hasil)}"


def _kal(r):
    """Satu kalimat awam dari satu baris koefisien."""
    x, lo, hi = r["rasio"], r["CI bawah"], r["CI atas"]
    lebar = " CI lebar, estimasi kurang presisi." if lo > 0 and hi / lo > 10 else ""
    return (f"{_subjek(r['istilah'])}: {_frasa(r['model'], r['hasil'], r['kategori / varian'])} sebesar {x:.2f} kali, yaitu "
            f"{'lebih tinggi' if x > 1 else 'lebih rendah'} (CI 95% {lo:.2f} sampai {hi:.2f}; {_p(r['p (BH)'], 'p BH')}).{lebar}")


def _pilih(kr, fr):
    """Model 4: hanya varian terpilih (negatif binomial bila AIC-nya lebih kecil)."""
    if fr["model"] != "4":
        return kr
    v = kr[kr["kategori / varian"].astype(str).str.startswith("Negatif" if _nb(fr) else "Poisson")]
    return v if len(v) else kr


def _nb(fr):
    return bool(pd.notna(fr["AIC NB"]) and fr["AIC NB"] < fr["AIC"])


def _ok(f):
    return f[f["status"].astype(str).str.startswith("dipasang")]


def _koef(k, fr):
    return _pilih(k[(k["model"] == fr["model"]) & (k["hasil"] == fr["hasil"])], fr)


def _tabel(kr, var):
    kep = (["Perbandingan"] if var else []) + ["Istilah", kr["ukuran"].iat[0], "CI 95%", "p (BH)", "Signifikan"]
    bar = [([_kiri(r["kategori / varian"])] if var else []) + [r["istilah"], f"{r['rasio']:.2f}", f"{r['CI bawah']:.2f} sampai {r['CI atas']:.2f}",
           "< 0.001" if r["p (BH)"] < 0.001 else f"{r['p (BH)']:.3f}", "ya" if r["p (BH)"] < ALPHA else "tidak"] for _, r in kr.iterrows()]
    return _md(kep, bar)


def _kecocokan(fr):
    a = lambda c, s: s.format(fr[c]) if pd.notna(fr[c]) else None   # noqa: E731
    auc = fr["AUC"]
    kata = "" if pd.isna(auc) else (", daya pembeda lemah" if auc < 0.6 else ", terbatas" if auc < 0.7 else ", cukup" if auc < 0.8 else ", baik")
    nb = _nb(fr)   # R2 dan p LR berasal dari Poisson, jadi tidak dilaporkan bila negatif binomial yang terpilih
    bag = [f"n = {int(fr['n'])}", f"{int(fr['kejadian pembatas'])} kejadian pembatas untuk {int(fr['istilah'])} istilah (EPV {fr['EPV']:.1f})",
           a("AIC NB", "AIC negatif binomial {:.1f}") if nb else a("R2 McFadden", "R2 McFadden {:.3f}"), None if nb else a("AIC", "AIC {:.1f}"),
           None if nb or pd.isna(fr["p (LR)"]) else _p(fr["p (LR)"], "p LR"), None if pd.isna(auc) else f"AUC {auc:.2f}{kata}"]
    cat = f" EPV {fr['EPV']:.1f} dekat batas {EPV}, jadi koefisien kurang stabil." if fr["EPV"] < 1.5 * EPV else ""
    return "Kecocokan: " + "; ".join(b for b in bag if b) + "." + cat


def _hl(fr):
    p = fr["p (HL)"]
    if pd.isna(p):
        return ""
    if p < ALPHA:
        return (f"Uji Hosmer-Lemeshow memberi {_p(p)} (di bawah {ALPHA}): kalibrasi kurang baik, yaitu peluang terprediksi tidak sepenuhnya cocok dengan "
                "frekuensi teramati. Baca OR sebagai arah asosiasi, bukan besaran yang tepat, dan jangan memakai model untuk menaksir peluang.")
    return f"Uji Hosmer-Lemeshow memberi {_p(p)}: tidak ada tanda kalibrasi buruk (ini belum membuktikan model benar)."


def _buang(s, fr):
    """Kalimat tentang prediktor yang dibuang penyaringan untuk satu model."""
    d = s[(s["model"] == fr["model"]) & (s["hasil"] == fr["hasil"])]
    def daftar(g, n=3):
        it = list(dict.fromkeys(g["item"].astype(str)))
        return ", ".join(it[:n]) + (f" dan {len(it) - n} lainnya" if len(it) > n else "")
    teks = {"Data hilang": "{n} prediktor tidak ditawarkan karena lebih dari " + f"{MAKS_HILANG:.0%}" + " datanya hilang ({d})",
            "Varians hampir nol": "{n} dibuang karena kurang dari " + f"{MIN_KASUS}" + " kasus berbeda ({d})",
            "VIF": "{n} dibuang karena kolinear (VIF di atas " + f"{MAKS_VIF:g}" + "): {d}",
            "Kejadian per variabel": "{n} dibuang agar EPV tetap " + f"{EPV}" + " atau lebih, mulai dari yang paling lemah ({d})",
            "Pengodean teks": "{d} dikodekan dari teks bebas dengan kata kunci dan perlu dicek manual"}
    out = [t.format(n=g["item"].nunique(), d=daftar(g)) for l, t in teks.items() if len(g := d[d["langkah"] == l])]
    if len(g := d[d["langkah"] == "Gabung kategori"]):
        out.append("kategori jarang digabung: " + "; ".join(g["alasan"].astype(str)))
    return ("Penyaringan: " + "; ".join(out) + ".") if out else "Penyaringan tidak membuang prediktor."


def _model(T, fr):
    """Satu model: judul, tabel, kecocokan, kalimat signifikan, mendekati, dan yang dibuang."""
    k, f, s = T
    mid, h = fr["model"], fr["hasil"]
    judul = f"**{_T['id']['judul'].get(mid, mid).format(h)}**"
    if mid == "4" and _nb(fr):
        judul = judul.replace("(Poisson)", "(negatif binomial)")
    if not str(fr["status"]).startswith("dipasang"):
        return f"{judul}\n\nModel ini dilewati pipeline ({fr['status']}), jadi tidak ada hasil untuk dibaca."
    kr = _koef(k, fr)
    if kr.empty:
        return f"{judul}\n\nTidak ada koefisien tercatat untuk model ini."
    ar = re.search(r"[(](.+?) = (.+?)[)]", h)
    sg, dekat = kr[kr["p (BH)"] < ALPHA], kr[(kr["p (BH)"] >= ALPHA) & ((kr["p (BH)"] < SEDANG) | (kr["p (Wald)"] < ALPHA))]
    o = [judul, _tabel(kr, mid == "3"), _kecocokan(fr)]
    if mid == "2" and ar:
        o.append(f"Arah skala: kategori yang lebih tinggi berarti {_kecil(h[:ar.start()].strip())} {ar.group(2)}.")
    if mid == "4" and pd.notna(fr["dispersi"]):
        d = fr["dispersi"]
        o.append(f"Pearson chi2/df = {d:.2f}, melebihi {DISPERSI}: ada overdispersi; negatif binomial dipakai karena AIC-nya lebih kecil "
                 f"({fr['AIC NB']:.1f} dibanding {fr['AIC']:.1f} pada Poisson)." if _nb(fr) else
                 f"Pearson chi2/df = {d:.2f}, melebihi {DISPERSI}: ada overdispersi, tetapi negatif binomial tidak lebih baik menurut AIC atau tidak "
                 "dapat dipasang. Poisson dengan SE robust dipakai; p mungkin masih terlalu optimistis." if d > DISPERSI else
                 f"Pearson chi2/df = {d:.2f}: tidak ada overdispersi berarti, jadi Poisson cukup.")
    if mid == "2" and isinstance(fr["catatan"], str):
        b, u = re.search(r"pemeriksaan informal: ([^;]+)", fr["catatan"]), re.search(r"urutan kategori [(]rendah ke tinggi[)]: (.+)", fr["catatan"])
        o.append("Asumsi odds proporsional (pemeriksaan informal arah koefisien per batas, bukan uji Brant): " + (b.group(1) if b else "tidak dinilai")
                 + "." + (f" Urutan kategori dari rendah ke tinggi: {u.group(1)}." if u else ""))
    if mid in ("1a", "1b"):
        o.append(_hl(fr))
    o.append(("**Signifikan (p BH < 0.05).** " + " ".join(_kal(r) for _, r in sg.iterrows())) if len(sg) else
             "**Tidak ada istilah yang signifikan** setelah koreksi BH (p BH < 0.05) pada model ini.")
    if len(dekat):
        o.append("**Tidak signifikan setelah koreksi BH, tetapi dekat batas:** " + "; ".join(
            f"{r['istilah']}{' [' + _kiri(r['kategori / varian']) + ']' if mid == '3' else ''} ({r['ukuran']} {r['rasio']:.2f}; {_p(r['p (BH)'], 'p BH')}; "
            f"{_p(r['p (Wald)'], 'p Wald')})" for _, r in dekat.iterrows()) + ". Jangan dibaca sebagai asosiasi: p Wald yang kecil saja tidak cukup setelah banyak istilah diuji.")
    if mid in ("1a", "1b", "3") and sg["istilah"].str.startswith("Lama tinggal").any():
        o.append("**Artefak desain.** Lama tinggal di desa berhubungan dengan pindah seluruh rumah tangga karena rancangan: rumah tangga yang baru "
                 "pindah belum lama tinggal di desa. Hubungan ini sebagian besar mekanis dan bukan temuan substantif.")
    o.append(_buang(s, fr))
    return "\n\n".join(x for x in o if x)


def _fungsi(D, ids, kepala, tanya, tambah=None):
    T = _baca(D)
    if T is None:
        return TIDAK_ADA
    f = T[1][T[1]["model"].isin(ids)]
    if f.empty:
        return f"{kepala}\n\nTidak ada hasil {'/'.join(ids)} pada berkas regresi."
    o = [kepala, tanya] + [_model(T, r) for _, r in f.iterrows()]
    return "\n\n".join(o + ([tambah(T, f)] if tambah else []))


# ---------- kurva prediksi (kurva.json dari regresi_kurva) ----------
KUOTA = "Tingkat peluang mengikuti porsi kelompok yang ditetapkan desain kuota sampel, jadi bukan prevalensi; yang dibaca hanya bentuk kurva dan selisih antar titik."
PRED = "Kurva adalah prediksi model, bukan tren yang teramati pada data: garis menunjukkan apa yang diperkirakan model untuk rumah tangga dengan prediktor lain di nilai rata-rata atau modus."


def _kurva(D, kunci, kepala):
    """(isi kurva.json untuk kunci, None) atau (None, kalimat pengganti) bila berkas atau kurva tidak ada."""
    try:
        v = json.loads((D.o / "06_regresi" / "kurva.json").read_text(encoding="utf-8")).get(kunci)
    except (OSError, ValueError):
        v = None
    return (v, None) if v else (None, f"{kepala}\n\n*Kurva ini belum tersedia pada data ini: modelnya tidak terpasang atau `06_regresi/kurva.json` tidak terbaca.*")


def _pr(v):
    return "kurang dari 1%" if v < 0.005 else f"{100 * v:.0f}%"


def _x(v):
    return f"{v:.1f}".rstrip("0").rstrip(".")


def _sig(D, mid, nama, hasil=None):
    """Kalimat signifikansi satu prediktor dari tabel koefisien (p BH < 0.05), atau '' bila tabel tidak terbaca."""
    T = _baca(D)
    if T is None:
        return ""
    k = T[0]
    k = k[(k["model"] == mid) & k["istilah"].astype(str).str.startswith(nama)]
    if hasil:
        k = k[k["hasil"].astype(str).str.startswith(hasil)]
    if mid == "4":
        k = k[k["kategori / varian"].astype(str).str.startswith("Poisson")] if k["kategori / varian"].astype(str).str.startswith("Poisson").any() else k
    if k.empty:
        return ""
    sg = k[k["p (BH)"] < ALPHA]
    if sg.empty:
        return f"Pada tabel model, {_kecil(nama)} tidak signifikan setelah koreksi BH (p BH terkecil {k['p (BH)'].min():.3f})."
    ket = ("pada perbandingan " + ", ".join(dict.fromkeys(_kiri(v) for v in sg["kategori / varian"])) + " ") if mid == "3" else ""
    return f"Pada tabel model, {_kecil(nama)} signifikan {ket}setelah koreksi BH ({_p(sg['p (BH)'].min(), 'p BH')})."


def _desain(x, sat):
    return f"{_x(x)} {sat}".strip()


def _auc_kata(a):
    return "daya pembeda lemah" if a < 0.6 else "terbatas" if a < 0.7 else "cukup" if a < 0.8 else "baik"


def _artefak_lama(x):
    return ("Lama tinggal sebagian ditentukan oleh rancangan survei: rumah tangga yang baru pindah belum lama tinggal di desa. Kemiringan kurva ini "
            "karena itu sebagian mekanis dan bukan temuan substantif.") if str(x).startswith("Lama tinggal") else ""


# ---------- fungsi untuk notebook ----------
def cara_baca(D):
    k = _baca(D)
    teks = """### Istilah dalam hasil regresi

- **Rasio (OR, RRR, IRR).** Angka 1 berarti tidak ada asosiasi. Di atas 1 berarti lebih tinggi, di bawah 1 lebih rendah, dibanding kategori referensi atau
  per kenaikan satu satuan. OR membandingkan odds (peluang dibagi 1 dikurangi peluang). RRR membandingkan peluang satu tipe terhadap kategori referensi
  (tetap tinggal). IRR adalah rasio laju kejadian: IRR 1.3 berarti hitungan rata-rata 30% lebih besar.
- **Selang kepercayaan 95% (CI).** Rentang rasio yang masuk akal menurut data. Bila CI melintasi 1, arah asosiasi belum pasti. CI yang lebar berarti
  estimasi tidak presisi, biasanya karena kejadian sedikit.
- **p (BH).** Nilai p Wald setelah koreksi Benjamini-Hochberg atas semua istilah dalam satu model, yang menahan temuan kebetulan akibat banyak istilah
  diuji. Hanya p (BH) di bawah 0.05 disebut signifikan di sini. Koreksi tidak berlaku antar model.
- **Kategori referensi.** Rasio variabel kategorik selalu dibanding satu kategori referensi (kategori terbanyak; tetap tinggal pada Model 3). Mengganti
  referensi mengubah angka, bukan datanya.
- **EPV (kejadian per variabel).** Kejadian pembatas, yaitu kelompok yang lebih kecil, dibagi jumlah istilah model. Pipeline menuntut EPV minimal """ + f"""{EPV}
  dan membuang prediktor yang paling lemah bila kurang, supaya koefisien stabil.
- **VIF.** Mengukur seberapa jauh satu prediktor dapat ditiru prediktor lain. VIF di atas {MAKS_VIF:g} berarti kolinearitas tinggi, dan prediktor
  dibuang sebelum model dipasang karena koefisiennya tidak stabil.
- **R2 McFadden.** Pseudo R2 dari perbandingan likelihood model dengan model kosong. Skalanya tidak sama dengan R2 regresi linier: nilai 0.2 sampai 0.4
  sudah tergolong kecocokan yang baik. Pakai untuk membandingkan model, bukan sebagai persen varians.
- **AUC.** Peluang model memberi skor lebih tinggi pada rumah tangga Track A daripada Track B yang dipilih acak. 0.5 berarti tebakan, 1 sempurna;
  0.7 cukup, 0.8 baik. Hanya untuk model biner.
- **Hosmer-Lemeshow (HL).** Membandingkan jumlah kejadian teramati dan terprediksi pada sepuluh kelompok peluang. p di bawah 0.05 menandai kalibrasi
  kurang baik. p tinggi tidak membuktikan model benar.
- **Overdispersi dan negatif binomial.** Poisson mengandaikan varians sama dengan rata-rata. Bila Pearson chi2/df di atas {DISPERSI}, varians lebih
  besar, galat baku terlalu kecil, dan p terlalu optimistis. Negatif binomial menambah satu parameter untuk varians berlebih dan dipilih bila AIC-nya lebih kecil.
- **Artefak desain.** Lama tinggal di desa berhubungan dengan pindah seluruh rumah tangga karena rancangan (rumah tangga yang baru pindah belum lama
  tinggal), bukan sebagai temuan."""
    if k is None or k[0].empty:
        return teks
    kk = k[0]
    cth = kk[kk["model"].isin(["1a", "1b"])]
    cth = (cth if len(cth) else kk).sort_values("p (BH)").iloc[0]
    o = [teks, "**Contoh membaca satu baris.** " + _kal(cth)]
    ns = kk[(kk["CI bawah"] < 0.99) & (kk["CI atas"] > 1.01)].sort_values("p (BH)")
    ns = ns[ns["model"].isin(["1a", "1b"])] if ns["model"].isin(["1a", "1b"]).any() else ns
    if len(ns):
        r = ns.iloc[0]
        o.append(f"Contoh CI yang melintasi 1: {r['istilah']} pada Model {r['model']} punya {r['ukuran']} {r['rasio']:.2f} dengan CI 95% {r['CI bawah']:.2f} sampai "
                 f"{r['CI atas']:.2f}. Karena rentang itu memuat 1, arah asosiasi belum pasti dan hasilnya tidak signifikan (p BH {r['p (BH)']:.3f}).")
    f = _ok(k[1])
    a = f[f["model"] == "1a"]
    if len(a):
        r = a.iloc[0]
        o.append(f"Contoh EPV: Model 1a punya {int(r['kejadian pembatas'])} kejadian pembatas dan {int(r['istilah'])} istilah, jadi EPV {r['EPV']:.1f}.")
    d = f[f["dispersi"].notna()].sort_values("dispersi")
    if len(d):
        r = d.iloc[-1]
        o.append(f"Contoh overdispersi: hasil '{r['hasil']}' punya Pearson chi2/df {r['dispersi']:.2f}"
                 + (f", sehingga negatif binomial dipakai (AIC {r['AIC NB']:.1f} dibanding {r['AIC']:.1f})." if _nb(r) else "."))
    return "\n\n".join(o)


def logit(D):
    def banding(T, f):
        s = {r["model"]: set(g[g["p (BH)"] < ALPHA]["istilah"]) for _, r in _ok(f).iterrows() if len(g := _koef(T[0], r))}
        if len(s) < 2:
            return ""
        b = sorted(s["1a"] & s["1b"]) if {"1a", "1b"} <= set(s) else []
        return ("Istilah yang signifikan di kedua model: " + ", ".join(b) + ".") if b else "Tidak ada istilah yang signifikan di kedua model 1a dan 1b."
    return _fungsi(D, ["1a", "1b"], "### Model 1a dan 1b: logit biner Track A vs B",
                   "**Pertanyaan.** Apakah karakteristik rumah tangga berasosiasi dengan odds berada di Track A (pernah pindah) dibanding Track B? Model 1a "
                   "memakai semua responden, model 1b hanya yang pernah terdampak. OR di atas 1 berarti odds Track A lebih tinggi.", banding)


def kurva_logit(D):
    kepala = "### Kurva peluang Track A"
    v, alt = _kurva(D, "kurva_logit", kepala)
    if alt:
        return alt
    lo, hi = v["xp"]
    g = v["garis"]
    per = " ".join(f"{x['nama']}: {_pr(x['p'][0])} pada {_desain(lo, v['satuan'])} (CI 95% {_pr(x['lo'][0])} sampai {_pr(x['hi'][0])}) dan {_pr(x['p'][1])} pada "
                   f"{_desain(hi, v['satuan'])} ({_pr(x['lo'][1])} sampai {_pr(x['hi'][1])})." for x in g)
    arah = "turun" if all(x["p"][1] < x["p"][0] for x in g) else "naik" if all(x["p"][1] > x["p"][0] for x in g) else "berubah dengan arah berbeda antar wilayah"
    tumpang = [all(max(a["lo"][i], b["lo"][i]) <= min(a["hi"][i], b["hi"][i]) for a in g for b in g) for i in (0, 1)]
    bandingan = ("Antar kabupaten/kota, pita CI 95% saling tumpang tindih pada kedua titik itu, jadi selisih antarwilayah belum jelas." if all(tumpang) and len(g) > 1 else
                 "Antar kabupaten/kota, ada pita CI 95% yang terpisah pada sedikitnya satu titik, tetapi selisih itu bukan uji formal." if len(g) > 1 else "")
    o = [kepala, f"Garis menggambarkan peluang terprediksi rumah tangga berada di Track A menurut {_kecil(v['x'])} ({v['satuan']}) dari Model 1a (n = {v['n']}), satu garis per "
         f"kabupaten/kota dengan pita CI 95%. {PRED}",
         f"Peluang terprediksi {arah} seiring bertambahnya {_kecil(v['x'])}. Titik pembanding adalah persentil ke-10 dan ke-90 data. {per} {bandingan}",
         KUOTA, _sig(D, "1a", v["x"]), _artefak_lama(v["x"])]
    return "\n\n".join(x for x in o if x)


def roc_kalibrasi(D):
    kepala = "### Kurva ROC dan kalibrasi Model 1a dan 1b"
    v, alt = _kurva(D, "roc_kalibrasi", kepala)
    if alt:
        return alt
    auc = "; ".join(f"Model {k} AUC {m['auc']:.2f} ({_auc_kata(m['auc'])}, n = {m['n']})" for k, m in v.items())
    kal = "; ".join(f"Model {k} {100 * m['selisih_rata']:.0f} poin persen (terbesar {100 * m['selisih_maks']:.0f} poin pada satu dari {m['desil']} kelompok)" for k, m in v.items())
    o = [kepala, "Panel kiri menunjukkan kurva ROC: seberapa baik peluang terprediksi memisahkan rumah tangga Track A dari Track B. Makin dekat ke sudut kiri atas, makin baik; garis putus-putus "
         f"adalah tebakan acak. {auc}.",
         f"Panel kanan menunjukkan kalibrasi: rumah tangga dibagi menjadi kelompok menurut peluang terprediksi (desil, atau lima kelompok bila n kecil), lalu rata-rata peluang terprediksi dibandingkan dengan "
         f"proporsi Track A teramati. Titik yang dekat garis 45 derajat berarti peluang terprediksi cocok dengan frekuensi teramati. Selisih rata-rata antara keduanya: {kal}.",
         "Keduanya dihitung pada data yang sama dengan pemasangan model, sehingga cenderung optimistis, dan kelompok yang kecil membuat titik kalibrasi bergoyang. Model tidak boleh dipakai "
         "untuk menaksir peluang bila kalibrasinya kurang baik (lihat uji Hosmer-Lemeshow di atas)."]
    return "\n\n".join(o)


def ordinal(D):
    def tak_ada(T, f):
        s = T[2]
        it = [HASIL.get(i, (i,))[0] for i in s.loc[s["langkah"] == "Tidak ada di form", "item"].astype(str).str.split().str[0]]
        return ("Hasil bertingkat yang direncanakan tetapi tidak dapat dimodelkan karena bukan pilihan bertingkat di form: " + ", ".join(it) + ".") if it else ""
    return _fungsi(D, ["2"], "### Model 2: logit ordinal",
                   "**Pertanyaan.** Apa yang berasosiasi dengan berada di kategori yang lebih tinggi pada hasil bertingkat? Model ini mengandaikan odds proporsional: "
                   "pengaruh satu prediktor dianggap sama di setiap batas antar kategori. OR di atas 1 berarti peluang lebih besar berada di kategori lebih tinggi.", tak_ada)


def _daftar(kat, p):
    return "; ".join(f"{k} {_pr(x)}" for k, x in zip(kat, p))


def kurva_ordinal(D):
    kepala = "### Kurva peluang kategori hasil bertingkat"
    v, alt = _kurva(D, "kurva_ordinal", kepala)
    if alt:
        return alt
    lo, hi = v["xp"]
    kat, a, b = v["kategori"], v["p_rendah"], v["p_tinggi"]
    j = max(range(len(kat)), key=lambda i: abs(b[i] - a[i]))
    o = [kepala, f"Luas bertumpuk menggambarkan peluang terprediksi tiap kategori {_kecil(v['hasil'])} menurut {_kecil(v['x'])} ({v['satuan']}) dari Model 2 (n = {v['n']}); kategori terendah di bawah "
         f"dan tertinggi di atas. {PRED} Pita CI tidak digambar.",
         f"Pada {_desain(lo, v['satuan'])} (persentil ke-10 data): {_daftar(kat, a)}. Pada {_desain(hi, v['satuan'])} (persentil ke-90): {_daftar(kat, b)}. "
         f"Perubahan terbesar ada pada kategori {_kecil(kat[j])}, dari {_pr(a[j])} menjadi {_pr(b[j])}.",
         _sig(D, "2", v["x"], v["hasil"])]
    return "\n\n".join(x for x in o if x)


def multinomial(D):
    return _fungsi(D, ["3"], "### Model 3: logit multinomial tipe mobilitas",
                   "**Pertanyaan.** Apa yang membedakan rumah tangga yang seluruhnya pindah atau anggotanya bermigrasi dari rumah tangga yang memilih tetap tinggal? "
                   "Kategori hasil dengan sedikit kasus digabung, dan referensinya selalu tetap tinggal. RRR di atas 1 berarti tipe itu lebih mungkin daripada tetap "
                   "tinggal. Dua perbandingan dipasang sekaligus dan p (BH) dihitung dalam model ini.")


def kurva_multinomial(D):
    kepala = "### Kurva peluang tipe mobilitas"
    v, alt = _kurva(D, "kurva_multinomial", kepala)
    if alt:
        return alt
    lo, hi = v["xp"]
    kat, a, b = v["kategori"], v["p_rendah"], v["p_tinggi"]
    o = [kepala, f"Tiap garis menggambarkan peluang terprediksi satu tipe mobilitas menurut {_kecil(v['x'])} ({v['satuan']}) dari Model 3 (n = {v['n']}); peluang semua tipe berjumlah 1 pada tiap titik. "
         f"{PRED} Pita CI tidak digambar.",
         f"Pada {_desain(lo, v['satuan'])} (persentil ke-10 data): {_daftar(kat, a)}. Pada {_desain(hi, v['satuan'])} (persentil ke-90): {_daftar(kat, b)}.",
         KUOTA, _sig(D, "3", v["x"]), _artefak_lama(v["x"])]
    return "\n\n".join(x for x in o if x)


def hitung(D):
    return _fungsi(D, ["4"], "### Model 4: Poisson dan negatif binomial untuk hasil hitung",
                   "**Pertanyaan.** Apa yang berasosiasi dengan jumlah kejadian per rumah tangga, misalnya jumlah strategi koping atau bulan kekurangan air? "
                   "Poisson dipasang dengan galat baku robust. Bila ada overdispersi, negatif binomial dipasang juga dan dipilih menurut AIC; tabel hanya "
                   "memuat varian terpilih. IRR di atas 1 berarti hitungan rata-rata lebih besar.")


def kurva_poisson(D):
    kepala = "### Kurva hitungan terprediksi (Poisson)"
    v, alt = _kurva(D, "kurva_poisson", kepala)
    if alt:
        return alt
    o = [kepala, "Kurva eksponensial menggambarkan hitungan rata-rata terprediksi dari model Poisson menurut prediktor numerik terkuatnya, dengan pita CI 95% dan titik data teramati (digetarkan "
         f"sedikit agar tidak menumpuk). {PRED} Pada kurva eksponensial, perubahan relatifnya tetap (sebesar IRR per satuan), sedangkan perubahan absolutnya makin besar di ujung kanan."]
    for m in v:
        lo, hi = m["xp"]
        mu, a, b = m["mu"], m["lo"], m["hi"]
        o.append(f"**{m['hasil']}** (n = {m['n']}), menurut {_kecil(m['x'])}: hitungan rata-rata terprediksi {mu[0]:.1f} (CI 95% {a[0]:.1f} sampai {b[0]:.1f}) pada {_desain(lo, m['satuan'])} dan "
                 f"{mu[1]:.1f} ({a[1]:.1f} sampai {b[1]:.1f}) pada {_desain(hi, m['satuan'])}, ujung kisaran data. IRR {m['irr']:.2f} per {m['satuan'] or 'satuan'}. "
                 + _sig(D, "4", m["x"], m["hasil"]) + (" CI melebar di ujung kanan, tempat data paling sedikit." if b[1] / max(a[1], 1e-9) > 2 * b[0] / max(a[0], 1e-9) else ""))
    return "\n\n".join(o)


def linier(D):
    kepala = "### Regresi linier"
    v, alt = _kurva(D, "linier", kepala)
    if alt:
        return alt
    pb = multipletests([m["p"] for m in v], method="fdr_bh")[1]
    o = [kepala, "Dua hasil kontinu dimodelkan dengan regresi linier sederhana (OLS, galat baku robust HC1): garis adalah prediksi model, pita adalah CI 95%. Garis ini bukan tren teramati, dan "
         "sebaran titik menunjukkan seberapa jauh data dari garis. p BH dikoreksi atas kedua regresi ini."]
    for m, p in zip(v, pb):
        if m["log"]:
            ef = (f"rata-rata {_kecil(m['y'])} {'lebih tinggi' if m['b'] > 0 else 'lebih rendah'} {abs(m['b']):.0f}% untuk tiap tambahan satu {m['s']} "
                  f"(CI 95% {m['lo']:+.0f}% sampai {m['hi']:+.0f}%); skala log dipakai karena sebaran miring ke kanan")
            ket = f" {m['nol']} nilai 0 dikeluarkan dari model log." if m["nol"] else ""
        else:
            ef = (f"rata-rata {_kecil(m['y'])} {'lebih tinggi' if m['b'] > 0 else 'lebih rendah'} {abs(m['b']):.2f} bulan untuk tiap tambahan satu {m['s']} "
                  f"(CI 95% {m['lo']:+.2f} sampai {m['hi']:+.2f})")
            ket = ""
        sig = f"signifikan ({_p(p, 'p BH')})" if p < ALPHA else f"tidak signifikan ({_p(p, 'p BH')}): CI 95% {'memuat' if m['lo'] < 0 < m['hi'] else 'tidak memuat'} 0, jadi arah hubungannya belum pasti"
        o.append(f"**{m['y']} menurut {_kecil(m['x'])}** (n = {m['n']}): R2 = {m['r2']:.2f}, yaitu sekitar {100 * m['r2']:.0f}% ragam hasil terwakili garis ini; {ef}. Hubungan ini {sig}.{ket}")
        if m.get("kecil"):
            o.append(f"Catatan data: {m['kecil']} dari {m['n']} nilai biaya air di bawah Rp 1.000, yang kemungkinan diisi dalam ribuan rupiah, jadi hasil regresi biaya ini kurang andal sampai satuannya diperiksa.")
    return "\n\n".join(o)


def diagnostik(D):
    kepala = "### Diagnostik residual"
    v, alt = _kurva(D, "diagnostik", kepala)
    if alt:
        return alt
    o = [kepala, "Residual dipakai untuk memeriksa apakah bentuk model cocok dengan data. Tiga panel menampilkan pemeriksaan yang berbeda."]
    if "poisson" in v:
        m = v["poisson"]
        o.append(f"**Residual Pearson menurut nilai terprediksi, model Poisson {_kecil(m['hasil'])} (n = {m['n']}).** Bila model cocok, titik tersebar acak di sekitar 0 tanpa corong atau lengkung, dan garis lowess "
                 f"mendatar di 0. Di sini {m['persen_besar']:.1f}% residual lebih dari 2 dalam nilai mutlak (terbesar {m['maks']:.1f}); persentase yang jauh di atas 5% menandakan overdispersi "
                 "atau bentuk model yang kurang pas.")
    if "deviance" in v:
        m = v["deviance"]
        o.append(f"**Histogram residual deviance, Model 1a (n = {m['n']}).** Pada hasil biner tiap rumah tangga hanya punya dua nilai residual menurut hasilnya (Track A atau B), sehingga dua puncak "
                 f"adalah bentuk yang wajar dan bukan tanda model buruk. Yang diperhatikan adalah residual ekstrem: {m['persen_besar']:.1f}% lebih dari 2 dalam nilai mutlak, terbesar {m['maks']:.1f}.")
    if "qq" in v:
        for m in v["qq"]:
            kualitas = "dekat garis" if m["r_qq"] >= 0.98 else "menyimpang ringan dari garis" if m["r_qq"] >= 0.95 else "menyimpang jelas dari garis"
            arah = "miring ke kanan" if m["miring"] > 0.5 else "miring ke kiri" if m["miring"] < -0.5 else "cukup simetris"
            o.append(f"**Q-Q plot, regresi {_kecil(m['y'])} (n = {m['n']}).** Titik {kualitas} (korelasi Q-Q {m['r_qq']:.2f}) dan residual {arah} (kemiringan {m['miring']:.2f}).")
        o.append("Penyimpangan dari garis berarti residual tidak berdistribusi normal. Galat baku robust HC1 tidak menuntut residual normal, tetapi dengan n kecil dan sebaran miring, CI regresi linier sebaiknya "
                 "dibaca sebagai perkiraan kasar.")
    return "\n\n".join(o) if len(o) > 2 else f"{kepala}\n\nTidak ada model yang tersedia untuk diagnostik residual pada data ini."


def ringkasan(D):
    T = _baca(D)
    if T is None:
        return TIDAK_ADA
    k, f, s = T
    ok = _ok(f)
    if ok.empty:
        return "### Ringkasan regresi\n\nTidak ada model yang terpasang pada data ini."
    kp = pd.concat([_koef(k, r) for _, r in ok.iterrows()])
    sg = kp[kp["p (BH)"] < ALPHA]
    o = ["### Ringkasan regresi", f"{len(ok)} dari {len(f)} model terpasang ({len(f) - len(ok)} dilewati). {len(sg)} dari {len(kp)} istilah signifikan (p BH < 0.05)."]
    sub, ulang, nol = [], {}, []
    for _, r in ok.iterrows():
        kr = _koef(k, r)
        nama = f"Model {r['model']}" + (f", {_kecil(r['hasil'])}" if r["model"] in ("2", "4") else "")
        g = kr[kr["p (BH)"] < ALPHA]
        if g.empty:
            nol.append(nama)
            continue
        sub.append(f"- {nama}: " + "; ".join(f"{x['istilah']} ({x['ukuran']} {x['rasio']:.2f}"
                                               + (f", {_kiri(x['kategori / varian'])}" if r["model"] == "3" else "") + ")" for _, x in g.iterrows()) + ".")
        for i in dict.fromkeys(g["istilah"]):  # urutan tetap antar proses (set ikut hash acak)
            ulang.setdefault(i, []).append(f"{r['model']}")
    o += sub
    rep = {i: sorted(set(m)) for i, m in ulang.items() if len(m) > 1}
    if rep:
        o.append("**Muncul di lebih dari satu model:** " + "; ".join(f"{i} (Model {', '.join(m)})" for i, m in rep.items())
                 + ". Temuan yang berulang lebih layak dipercaya daripada temuan tunggal, tetapi model-model ini memakai data yang sama dan tidak independen.")
    if nol:
        o.append("Tanpa istilah signifikan: " + "; ".join(nol) + ".")
    hl = ok[ok["p (HL)"] < ALPHA]
    h = s[(s["model"] == "1a") & (s["langkah"] == "Data hilang")]["item"].astype(str).tolist()
    tdk = [
        "Sebab-akibat, karena data lintas-seksi: yang terlihat adalah asosiasi dan arah pengaruhnya tidak diketahui.",
        "Prevalensi atau tingkat Track A di populasi, karena sampel berkuota tanpa bobot dan porsi Track A ditetapkan oleh desain.",
        f"Kepastian temuan: koreksi BH hanya berlaku dalam satu model, sedangkan {len(ok)} model dan {len(kp)} istilah diuji setelah prediktor disaring, jadi p cenderung "
        "terlalu optimistis."]
    if h:
        tdk.append(f"Peran {len(h)} prediktor yang datanya hilang lebih dari {MAKS_HILANG:.0%} pada Model 1a (misalnya {', '.join(h[:3])}): mereka tidak ikut model itu.")
    if len(ok) < len(f):
        tdk.append("Hasil pada model yang dilewati: " + "; ".join(f"Model {r['model']} ({r['hasil']})" for _, r in f.drop(ok.index).iterrows()) + ".")
    if len(hl):
        tdk.append("Besaran peluang dari model dengan kalibrasi kurang baik (Hosmer-Lemeshow p di bawah 0.05): Model " + ", ".join(hl["model"]) + ".")
    if sg["istilah"].str.startswith("Lama tinggal").any():
        tdk.append("Makna substantif lama tinggal terhadap pindah seluruh rumah tangga, karena hubungannya sebagian dibentuk oleh desain.")
    return "\n\n".join(o[:2]) + "\n\n" + "\n".join(o[2:2 + len(sub)]) + "\n\n" + "\n\n".join(o[2 + len(sub):]) + "\n\n**Yang tidak dapat disimpulkan:**\n\n" + "\n".join("- " + t for t in tdk)


BAGIAN = [{"judul": "Analisis regresi", "pengantar": PENGANTAR,
           "isi": [(None, "narasi_regresi.cara_baca"), (PNG + "or_mobilitas.png", "narasi_regresi.logit"), (PNG + "kurva_logit.png", "narasi_regresi.kurva_logit"),
                   (PNG + "roc_kalibrasi.png", "narasi_regresi.roc_kalibrasi"), (PNG + "or_ordinal.png", "narasi_regresi.ordinal"),
                   (PNG + "kurva_ordinal.png", "narasi_regresi.kurva_ordinal"), (PNG + "rrr_mobilitas.png", "narasi_regresi.multinomial"),
                   (PNG + "kurva_multinomial.png", "narasi_regresi.kurva_multinomial"), (PNG + "irr_hitung.png", "narasi_regresi.hitung"),
                   (PNG + "kurva_poisson.png", "narasi_regresi.kurva_poisson"), (PNG + "linier.png", "narasi_regresi.linier"),
                   (PNG + "diagnostik.png", "narasi_regresi.diagnostik"), (None, "narasi_regresi.ringkasan")]}]
