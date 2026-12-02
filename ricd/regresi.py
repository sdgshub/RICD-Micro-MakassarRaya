"""Regresi rencana analisis: logit biner mobilitas (Track A vs B), logit ordinal, logit multinomial tipe mobilitas, dan Poisson jumlah.

Semua dihitung ulang dari tabel rumah tangga yang masuk. Prediktor disaring sebelum model (data hilang, varians, VIF, kejadian per variabel);
model yang gagal (sampel kecil, pemisahan sempurna, tidak konvergen) dilewati dengan alasan tertulis di Excel, tidak pernah menghentikan pipeline.
"""
import re
import textwrap
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.lines import Line2D
from openpyxl import load_workbook
from scipy.stats import chi2, rankdata
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.sm_exceptions import PerfectSeparationError

from . import gaya
from .analysis import tulis_excel
from .form import label_pilihan, label_tanya, urutan

MIN_KASUS = 5        # kasus berbeda minimal per prediktor; kategori ordinal di bawah ini digabung
MAKS_VIF = 5.0
EPV = 10             # kejadian minimal per istilah model
MAKS_HILANG = 0.05   # prediktor dengan data hilang lebih dari ini (di baris model) tidak ditawarkan
MIN_N = 30
MAKS_KOEF = 20       # |koefisien| lebih besar dari ini dianggap pemisahan (quasi) sempurna
DISPERSI = 1.5       # Pearson chi2 / df di atas ini: negatif binomial dipasang juga
MIN_KATEGORI_MNL = 2 * EPV   # kategori hasil multinomial non-referensi minimal ini supaya muat dua istilah
REF_GRUP = "5"       # q_grup_sampel: memilih tetap tinggal

KATA_TANI = r"tani|kebun|sawah|ternak|garap|tanam"
KATA_PDAM = r"pdam|ledeng|perpipaan|\bpam\b"
KOPING = {"kop_pangan": "abcd", "kop_air": "efghijkl", "kop_tani": "mnopqrst"}   # huruf b_adapt_* menurut urutan form

# kunci: (jenis, grup, asal, label id, label en). asal = pertanyaan sumber; prediktor yang asalnya sama dengan hasil tidak ditawarkan.
# Urutan = urutan tampil. Variabel kategorik memakai kategori terbanyak sebagai referensi.
MODEL_MOBILITAS = {
    "usia": ("num", "kar", ("d_usia",), "Usia (per 10 tahun)", "Age (per 10 years)"),
    "perempuan": ("bin", "kar", ("d_jenis_kelamin",), "Perempuan (vs laki-laki)", "Female (vs male)"),
    "krt": ("bin", "kar", ("q_status_rt",), "Kepala RT (vs anggota)", "Household head (vs member)"),
    "art": ("num", "kar", ("d_jumlah_art",), "Jumlah ART (per orang)", "Household size (per person)"),
    "lama": ("num", "kar", ("d_lama_tinggal",), "Lama tinggal (per 10 tahun)", "Years in village (per 10 years)"),
    "kabupaten": ("kat", "wil", ("kabupaten",), "Kabupaten/Kota", "Regency/City"),
    "tani": ("bin", "hdp", ("d_pekerjaan_krt",), "Penghidupan tani (vs lain)", "Farming livelihood (vs other)"),
    "pdam": ("bin", "akses", ("d_sumber_air",), "Air perpipaan (vs lain)", "Piped water (vs other)"),
    "layanan": ("bin", "akses", ("b_layanan_terganggu",), "Layanan terganggu (vs tidak)", "Services disrupted (vs not)"),
    "beli_air": ("bin", "akses", ("b_beli_air", "b_adapt"), "Membeli air (vs tidak)", "Bought water (vs not)"),
    "ganti_air": ("bin", "akses", ("b_ganti_sumber_air",), "Ganti sumber air (vs tidak)", "Changed water source (vs not)"),
    "bln_air": ("num", "akses", ("b_bulan_air_kurang",), "Bulan kurang air (per bulan)", "Months short of water (per month)"),
    "bln_pangan": ("num", "akses", ("b_bulan_makanan_kurang",), "Bulan kurang pangan (per bulan)", "Months short of food (per month)"),
    "bantuan": ("bin", "akses", ("b_bantuan_diterima",), "Menerima bantuan (vs tidak)", "Received aid (vs none)"),
    "terdampak": ("bin", "dampak", ("q_pernah_terdampak",), "Pernah terdampak (vs tidak)", "Ever affected (vs not)"),
    "panen_hilang": ("bin", "dampak", ("b_hasil_panen_hilang",), "Hasil panen hilang (vs tidak)", "Harvest lost (vs not)"),
    "panen_gagal": ("num", "dampak", ("b_panen_gagal",), "Panen gagal (per kali)", "Failed harvests (per harvest)"),
    "ternak": ("bin", "dampak", ("b_ternak_hilang",), "Ternak hilang (vs tidak)", "Livestock lost (vs not)"),
    "pendapatan": ("bin", "dampak", ("b_pendapatan_rt",), "Pendapatan turun (vs sama)", "Income fell (vs same)"),
    "kop_pangan": ("num", "koping", ("b_adapt",), "Koping pangan (per strategi)", "Food coping (per action)"),
    "kop_air": ("num", "koping", ("b_adapt",), "Koping air (per strategi)", "Water coping (per action)"),
    "kop_tani": ("num", "koping", ("b_adapt",), "Koping nafkah (per strategi)", "Livelihood coping (per action)"),
    "track_A": ("bin", "mob", ("track", "q_grup_sampel"), "Track A (vs B)", "Track A (vs B)"),
}
GRUP = {"kar": ("Karakteristik", "Characteristics"), "wil": ("Wilayah", "Region"), "hdp": ("Penghidupan", "Livelihood"),
        "akses": ("Akses air, pangan, layanan", "Access to water, food, services"),
        "dampak": ("Dampak kekeringan", "Drought impacts"), "koping": ("Tindakan koping", "Coping actions"),
        "mob": ("Mobilitas", "Mobility")}

# hasil bertingkat (urutan jawaban = urutan form); yang bukan select_one di form dicatat sebagai tidak ada
ORDINAL = ["b_pendapatan_rt", "b_hasil_panen_hilang", "b_bantuan_cukup", "c_kondisi_setelah", "b_sulit_beli_makanan", "b_keadilan_air"]
HITUNG = ["jumlah_koping", "b_bulan_air_kurang", "b_bulan_makanan_kurang", "b_panen_gagal", "c_jumlah_pergi"]
KEMBAR = {"b_panen_gagal": ("b_hasil_panen_hilang",), "b_hasil_panen_hilang": ("b_panen_gagal",)}   # hasil dan prediktor yang mengukur hal yang sama
TERPOTONG = {"c_jumlah_pergi"}   # hanya ditanya bila minimal satu orang pergi: dimodelkan sebagai jumlah dikurangi 1

HASIL = {
    "b_pendapatan_rt": ("Pendapatan RT (lebih tinggi = lebih rendah)", "Household income (higher = lower)"),
    "b_hasil_panen_hilang": ("Hasil panen hilang (lebih tinggi = lebih banyak)", "Harvest lost (higher = more)"),
    "b_bantuan_cukup": ("Kecukupan bantuan (lebih tinggi = lebih cukup)", "Aid adequacy (higher = more adequate)"),
    "c_kondisi_setelah": ("Kondisi setelah pindah (lebih tinggi = lebih buruk)", "Condition after moving (higher = worse)"),
    "b_sulit_beli_makanan": ("Kesulitan membeli makanan", "Difficulty buying food"),
    "b_keadilan_air": ("Keadilan pembagian air", "Fairness of water sharing"),
    "jumlah_koping": ("Jumlah strategi koping", "Number of coping strategies"),
    "b_bulan_air_kurang": ("Bulan kekurangan air", "Months short of water"),
    "b_bulan_makanan_kurang": ("Bulan kekurangan pangan", "Months short of food"),
    "b_panen_gagal": ("Panen gagal berturut-turut", "Consecutive failed harvests"),
    "c_jumlah_pergi": ("Anggota RT pergi (dikurangi 1)", "Members who left (minus 1)"),
    "track": ("Track A vs B", "Track A vs B"), "q_grup_sampel": ("Tipe mobilitas", "Mobility type"),
}
GRUP_PENDEK = {"1": ("Seluruh RT pindah", "Whole household moved"), "2": ("Anggota migrasi jangka panjang", "Members migrated long-term"),
               "3": ("Anggota migrasi sementara", "Members migrated temporarily"),
               "4": ("Ingin pindah, tidak bisa", "Wanted to move, unable"), "5": ("Tetap tinggal", "Chose to stay")}

T = {
    "id": {
        "sheet": ["koefisien", "kecocokan", "penyaringan", "catatan"],
        "kol_koef": ["model", "hasil", "kategori / varian", "istilah", "referensi", "ukuran", "rasio", "CI bawah", "CI atas", "p (Wald)", "p (BH)"],
        "kol_fit": ["model", "hasil", "status", "n", "dibuang", "kejadian pembatas", "istilah", "EPV", "R2 McFadden", "AIC",
                    "p (LR)", "p (HL)", "AUC", "dispersi", "AIC NB", "catatan"],
        "kol_log": ["model", "hasil", "langkah", "item", "alasan"],
        "ok": "dipasang", "lewati": "dilewati", "per": "per",
        "hilang": "Data hilang", "varians": "Varians hampir nol", "vif": "VIF", "epv": "Kejadian per variabel",
        "gabung": "Gabung kategori", "tak_ada": "Tidak ada di form", "kode": "Pengodean teks",
        "m_hilang": "{} hilang (> 5%), tidak ditawarkan", "m_varians": "kurang dari 5 kasus berbeda",
        "m_vif": "VIF {} > 5, dibuang", "m_epv": "{} istilah melebihi batas {} (kejadian {} / 10); p univariat {}, paling lemah",
        "m_gabung": "{} (n={}) digabung dengan {}", "m_kosong": "{} tidak punya kasus, dibuang",
        "m_tak_ada": "tipe {} di form, bukan pilihan bertingkat", "m_kode": "dikodekan dari teks bebas {} dengan kata kunci, perlu dicek manual",
        "r_n": "sampel terlalu kecil (n={} < " + str(MIN_N) + ")", "r_ev": "kejadian pembatas terlalu sedikit ({} < " + str(EPV) + ")",
        "r_pisah": "pemisahan sempurna atau koefisien tak terhingga", "r_konv": "tidak konvergen",
        "r_pred": "tidak ada prediktor tersisa setelah penyaringan", "r_kls": "hasil kurang dari dua kategori setelah penggabungan",
        "r_err": "galat numerik: {}",
        "judul": {"1a": "Model 1a: Track A vs B, semua responden", "1b": "Model 1b: Track A vs B, responden terdampak",
                  "2": "Model 2 (ordinal): {}", "3": "Model 3 (multinomial): tipe mobilitas, referensi tetap tinggal", "4": "Model 4 (Poisson): {}"},
        "urutan": "urutan kategori (rendah ke tinggi): {}", "brant": "uji Brant tidak tersedia; pemeriksaan informal: {}",
        "brant_ok": "koefisien tiap batas searah", "brant_balik": "arah berbalik antar batas pada {}", "brant_gagal": "tidak dapat dinilai",
        "disp": "Pearson chi2/df {}; negatif binomial dipasang; AIC terpilih: {}", "disp_ok": "Pearson chi2/df {}; Poisson cukup",
        "poisson": "Poisson (SE robust HC1)", "nb": "Negatif binomial", "trunc": "jumlah dikurangi 1 (hanya ditanya bila minimal 1)",
        "hl_na": "tidak dihitung",
        "catatan": [
            "Tanpa bobot; asosiasi lintas-seksi, bukan sebab-akibat. Sampel berkuota sehingga porsi Track A tetap menurut desain: hasil bukan prevalensi populasi.",
            "Rasio: OR (odds ratio), RRR (relative risk ratio), IRR (incidence rate ratio); CI 95%; p Wald; p (BH) = koreksi Benjamini-Hochberg dalam satu model.",
            "Penyaringan prediktor berurutan: data hilang > {}%, kurang dari {} kasus berbeda, VIF > {}, lalu kejadian per variabel >= {} dengan membuang prediktor dengan p univariat terbesar. Analisis kasus lengkap, tanpa imputasi.",
            "Setelah penyaringan, nilai p cenderung terlalu optimistis; pakai sebagai eksplorasi.",
            "Model ordinal: OR > 1 berarti peluang lebih besar berada di kategori lebih tinggi menurut urutan form; kategori kurang dari {} kasus digabung.",
            "Model 3: referensi = tetap tinggal (kode 5); kategori dengan kurang dari {} kasus digabung dengan tetangganya.",
            "Model 4: tanpa offset atau eksposur; kejadian = rumah tangga dengan hitungan > 0; Poisson dengan SE robust HC1; bila Pearson chi2/df > {} negatif binomial dipasang dan dipilih menurut AIC.",
            "Hasil bertingkat yang diminta rencana analisis tetapi tidak ada sebagai pilihan bertingkat di form: {}.",
        ],
        "tak_ada_semua": "tidak ada",
        "sumbu": {"OR": "Odds ratio (skala log; 1 = tanpa asosiasi)", "RRR": "Rasio risiko relatif (skala log; 1 = sama)",
                  "IRR": "Rasio laju kejadian (skala log; 1 = tanpa asosiasi)"},
        "judul_fig": {"or_mobilitas": "Odds Track A (pernah pindah) dibanding Track B", "or_ordinal": "Odds berada di kategori lebih tinggi (logit ordinal)",
                      "rrr_mobilitas": "Risiko relatif tipe mobilitas dibanding memilih tetap tinggal",
                      "irr_hitung": "Rasio laju kejadian untuk hasil hitung (Poisson)"},
        "foot": "Tanpa bobot, asosiasi lintas-seksi; sampel berkuota sehingga porsi Track A tetap menurut desain, bukan prevalensi populasi; tanpa klaim sebab-akibat. "
                "Garis: CI 95%; biru: p < 0.05 (tanpa koreksi), abu: tidak signifikan.",
        "foot_ord": " OR > 1: peluang lebih besar di kategori lebih tinggi.", "foot_irr": " IRR dari Poisson dengan SE robust HC1.",
        "sig": "p < 0.05", "nsig": "p ≥ 0.05", "dilewati_panel": "Dilewati: {}",
    },
    "en": {
        "sheet": ["coefficients", "fit", "screening", "notes"],
        "kol_koef": ["model", "outcome", "category / variant", "term", "reference", "measure", "ratio", "CI low", "CI high", "p (Wald)", "p (BH)"],
        "kol_fit": ["model", "outcome", "status", "n", "dropped", "limiting events", "terms", "EPV", "McFadden R2", "AIC",
                    "p (LR)", "p (HL)", "AUC", "dispersion", "AIC NB", "note"],
        "kol_log": ["model", "outcome", "step", "item", "reason"],
        "ok": "fitted", "lewati": "skipped", "per": "per",
        "hilang": "Missing data", "varians": "Near-zero variance", "vif": "VIF", "epv": "Events per variable",
        "gabung": "Collapsed categories", "tak_ada": "Not in form", "kode": "Text coding",
        "m_hilang": "{} missing (> 5%), not offered", "m_varians": "fewer than 5 differing cases",
        "m_vif": "VIF {} > 5, dropped", "m_epv": "{} terms exceed the limit {} (events {} / 10); univariate p {}, weakest",
        "m_gabung": "{} (n={}) merged with {}", "m_kosong": "{} has no cases, dropped",
        "m_tak_ada": "type {} in the form, not a graded choice", "m_kode": "coded from free text {} by keyword, check by hand",
        "r_n": "sample too small (n={} < " + str(MIN_N) + ")", "r_ev": "limiting events too few ({} < " + str(EPV) + ")",
        "r_pisah": "perfect separation or infinite coefficient", "r_konv": "did not converge",
        "r_pred": "no predictor left after screening", "r_kls": "outcome has fewer than two categories after merging",
        "r_err": "numerical error: {}",
        "judul": {"1a": "Model 1a: Track A vs B, all respondents", "1b": "Model 1b: Track A vs B, affected respondents",
                  "2": "Model 2 (ordinal): {}", "3": "Model 3 (multinomial): mobility type, reference chose to stay", "4": "Model 4 (Poisson): {}"},
        "urutan": "category order (low to high): {}", "brant": "Brant test not available; informal check: {}",
        "brant_ok": "coefficients agree in sign across cut-offs", "brant_balik": "sign flips across cut-offs for {}", "brant_gagal": "could not be assessed",
        "disp": "Pearson chi2/df {}; negative binomial fitted; AIC prefers: {}", "disp_ok": "Pearson chi2/df {}; Poisson adequate",
        "poisson": "Poisson (robust HC1 SE)", "nb": "Negative binomial", "trunc": "count minus 1 (asked only when at least 1)",
        "hl_na": "not computed",
        "catatan": [
            "Unweighted; cross-sectional associations, not causal. Sampled by quota so the Track A share is fixed by design: results are not population prevalence.",
            "Ratio: OR (odds ratio), RRR (relative risk ratio), IRR (incidence rate ratio); 95% CI; Wald p; p (BH) = Benjamini-Hochberg adjusted within one model.",
            "Predictor screening in order: missing > {}%, fewer than {} differing cases, VIF > {}, then events per variable >= {} by dropping the predictor with the largest univariate p. Complete cases, no imputation.",
            "After screening, p values tend to be optimistic; treat as exploratory.",
            "Ordinal models: OR > 1 means higher odds of a higher category in form order; categories with fewer than {} cases are merged.",
            "Model 3: reference = chose to stay (code 5); categories with fewer than {} cases are merged with a neighbour.",
            "Model 4: no offset or exposure; events = households with a count > 0; Poisson with robust HC1 SE; if Pearson chi2/df > {} a negative binomial is also fitted and chosen by AIC.",
            "Graded outcomes the analysis plan asks for but the form does not have as graded choices: {}.",
        ],
        "tak_ada_semua": "none",
        "sumbu": {"OR": "Odds ratio (log scale; 1 = no association)", "RRR": "Relative risk ratio (log scale; 1 = same)",
                  "IRR": "Incidence rate ratio (log scale; 1 = no association)"},
        "judul_fig": {"or_mobilitas": "Odds of Track A (has moved) versus Track B", "or_ordinal": "Odds of a higher category (ordinal logit)",
                      "rrr_mobilitas": "Relative risk of mobility type versus choosing to stay",
                      "irr_hitung": "Incidence rate ratios for count outcomes (Poisson)"},
        "foot": "Unweighted, cross-sectional associations; sampled by quota so the Track A share is fixed by design, not population prevalence; no causal claim. "
                "Line: 95% CI; blue: p < 0.05 (unadjusted), grey: not significant.",
        "foot_ord": " OR > 1: higher odds of a higher category.", "foot_irr": " IRR from Poisson with robust HC1 SE.",
        "sig": "p < 0.05", "nsig": "p ≥ 0.05", "dilewati_panel": "Skipped: {}",
    },
}
IDX = {"id": 0, "en": 1}


class _Lewati(Exception):
    """Model tidak dipasang; args = (kunci alasan di T, nilai)."""


def _kosong(rt):
    return pd.Series(np.nan, index=rt.index)


def _bin(rt, q, f):
    if q not in rt:
        return _kosong(rt)
    s = rt[q]
    return pd.Series(np.where(s.isna(), np.nan, s.map(f).astype(float)), index=rt.index)


def _num(rt, q, bagi=1):
    return pd.to_numeric(rt[q], errors="coerce") / bagi if q in rt else _kosong(rt)


def _teks(rt, q, pola):
    if q not in rt:
        return _kosong(rt)
    s = rt[q].astype(str).str.strip()
    ada = rt[q].notna() & ~s.isin(["", "nan", "None"])
    return s.str.contains(pola, case=False, regex=True).astype(float).where(ada)


def _koping(rt, huruf):
    kol = [f"b_adapt_{h}" for h in huruf]
    if not all(k in rt for k in kol):
        return _kosong(rt)
    return (rt[kol] == "ya").sum(axis=1).astype(float).where(rt[kol].notna().all(axis=1))


def _fitur(rt):
    """Semua prediktor kandidat dari tabel rumah tangga; NaN bila pertanyaan tidak ditanya atau tidak ada."""
    ya = lambda v: v == "ya"  # noqa: E731
    tidak_ada = rt["b_bantuan_diterima__tidak_ada"] if "b_bantuan_diterima__tidak_ada" in rt else _kosong(rt)
    F = pd.DataFrame({
        "usia": _num(rt, "d_usia", 10), "perempuan": _bin(rt, "d_jenis_kelamin", lambda v: v == "perempuan"),
        "krt": _bin(rt, "q_status_rt", lambda v: v == "krt"), "art": _num(rt, "d_jumlah_art"), "lama": _num(rt, "d_lama_tinggal", 10),
        "kabupaten": rt["kabupaten"] if "kabupaten" in rt else _kosong(rt),
        "tani": _teks(rt, "d_pekerjaan_krt", KATA_TANI), "pdam": _teks(rt, "d_sumber_air", KATA_PDAM),
        "layanan": _bin(rt, "b_layanan_terganggu", ya), "beli_air": _bin(rt, "b_beli_air", ya),
        "ganti_air": _bin(rt, "b_ganti_sumber_air", ya), "bln_air": _num(rt, "b_bulan_air_kurang"),
        "bln_pangan": _num(rt, "b_bulan_makanan_kurang"), "bantuan": 1 - pd.to_numeric(tidak_ada, errors="coerce"),
        "terdampak": _bin(rt, "q_pernah_terdampak", ya), "panen_hilang": _bin(rt, "b_hasil_panen_hilang", lambda v: v != "tidak_ada"),
        "panen_gagal": _num(rt, "b_panen_gagal"), "ternak": _bin(rt, "b_ternak_hilang", ya),
        "pendapatan": _bin(rt, "b_pendapatan_rt", lambda v: v != "kurang_lebih_sama"),
        **{k: _koping(rt, h) for k, h in KOPING.items()}, "track_A": _bin(rt, "track", lambda v: v == "A"),
    }, index=rt.index)
    return F[list(MODEL_MOBILITAS)]


def _desain(F, kunci, ref):
    """Kolom model: biner dan numerik apa adanya, kategorik jadi dummy terhadap tingkat referensi."""
    kol = {}
    for k in kunci:
        if MODEL_MOBILITAS[k][0] == "kat":
            for t in sorted(F[k].dropna().unique()):
                if t != ref[k]:
                    kol[f"{k}={t}"] = F[k].eq(t).astype(float).where(F[k].notna())
        else:
            kol[k] = F[k].astype(float)
    return pd.DataFrame(kol, index=F.index)


def _label(t, ref, b):
    if "=" in t:
        k, lv = t.split("=", 1)
        return f"{lv} (vs {ref[k]})"
    return MODEL_MOBILITAS[t][3 + IDX[b]]


def _kejadian(jenis, y):
    if jenis == "logit":
        return int(min(y.sum(), len(y) - y.sum()))
    if jenis == "ordinal":
        return int(len(y) - y.value_counts().max())
    if jenis == "mnl":
        return int(y[y > 0].value_counts().min()) if (y > 0).any() else 0
    return int((y > 0).sum())


def _konv(res):
    r = getattr(res, "mle_retvals", None)
    return bool(r["converged"]) if r and "converged" in r else bool(getattr(res, "converged", True))


def _fit(jenis, y, X):
    """Pasang satu model; pemisahan, ketidakkonvergenan, dan koefisien tak wajar menjadi _Lewati."""
    Xc = sm.add_constant(X, has_constant="add")
    with warnings.catch_warnings(record=True) as w, np.errstate(all="ignore"):
        warnings.simplefilter("always")
        try:
            if jenis == "logit":
                res = sm.Logit(y, Xc).fit(disp=0, maxiter=200)
            elif jenis == "ordinal":
                res = OrderedModel(y, X, distr="logit").fit(method="bfgs", disp=0, maxiter=1000)
            elif jenis == "mnl":
                res = sm.MNLogit(y, Xc).fit(disp=0, maxiter=200)
            elif jenis == "poisson":
                res = sm.GLM(y, Xc, family=sm.families.Poisson()).fit(cov_type="HC1")
            else:
                res = sm.NegativeBinomial(y, Xc).fit(disp=0, maxiter=200)
        except (PerfectSeparationError, np.linalg.LinAlgError):
            raise _Lewati("r_pisah")
    kelas = {type(x.message).__name__ for x in w}
    if "PerfectSeparationWarning" in kelas:
        raise _Lewati("r_pisah")
    if not _konv(res) or kelas & {"ConvergenceWarning", "HessianInversionWarning"}:
        raise _Lewati("r_konv")
    b, se = np.asarray(res.params, float), np.asarray(res.bse, float)
    if not (np.isfinite(b).all() and np.isfinite(se).all()) or np.abs(b).max() > MAKS_KOEF:
        raise _Lewati("r_pisah")
    return res


def _koef(jenis, res, terms):
    """DataFrame kategori, istilah, est, lo, hi, p (rasio = exp(koefisien)); mnl: satu blok per kategori non-referensi."""
    if jenis == "mnl":
        ci = res.conf_int()
        out = []
        for j, c in enumerate(res.params.columns, start=1):
            for t in terms:
                lo, hi = ci.loc[(str(j), t)]
                out.append((j, t, res.params.loc[t, c], lo, hi, res.pvalues.loc[t, c]))
        d = pd.DataFrame(out, columns=["kategori", "istilah", "b", "lo", "hi", "p"])
    else:
        ci = res.conf_int().loc[terms]
        d = pd.DataFrame({"kategori": 0, "istilah": terms, "b": res.params[terms].to_numpy(), "lo": ci.iloc[:, 0].to_numpy(),
                          "hi": ci.iloc[:, 1].to_numpy(), "p": res.pvalues[terms].to_numpy()})
    d[["est", "lo", "hi"]] = np.exp(d[["b", "lo", "hi"]].to_numpy())
    d["p_bh"] = d.groupby("kategori")["p"].transform(lambda p: multipletests(p, method="fdr_bh")[1])
    return d.drop(columns="b")


def _pmin(jenis, res, terms):
    p = res.pvalues.loc[terms] if jenis == "mnl" else res.pvalues[terms]
    return float(np.nanmin(np.asarray(p, float)))


def _p_uni(jenis, F, y, k, ref):
    X = _desain(F[[k]], [k], ref).dropna()
    try:
        return _pmin(jenis, _fit(jenis, y.loc[X.index], X), list(X.columns))
    except Exception:
        return 1.0


def _saring(jenis, F, y, kunci, b, log, ev):
    """Buang prediktor menurut urutan tetap; kembalikan (kunci tersisa, referensi). Setiap pembuangan dicatat di log."""
    ref = {k: F[k].value_counts().idxmax() for k in kunci if MODEL_MOBILITAS[k][0] == "kat" and F[k].notna().any()}
    ada, t = list(kunci), T[b]
    lab = lambda k: MODEL_MOBILITAS[k][3 + IDX[b]]  # noqa: E731

    def buang(k, langkah, alasan):
        ada.remove(k)
        log.append((t[langkah], lab(k), alasan))

    for k in list(ada):
        h = F[k].isna().mean()
        if h > MAKS_HILANG:
            buang(k, "hilang", t["m_hilang"].format(f"{h:.0%}"))
    X = _desain(F, ada, ref)
    for k in list(ada):
        for c in X.columns[[x == k or x.startswith(k + "=") for x in X.columns]]:
            v = X[c].dropna()
            if len(v) - (v.value_counts().iloc[0] if len(v) else 0) < MIN_KASUS:
                buang(k, "varians", t["m_varians"])
                break
    while len(ada) > 1:
        X = _desain(F, ada, ref).dropna()
        if len(X) < X.shape[1] + 10:
            break
        Xc = sm.add_constant(X)
        with np.errstate(all="ignore"):
            v = pd.Series([variance_inflation_factor(Xc.values, i) for i in range(1, Xc.shape[1])], index=X.columns).fillna(np.inf)
        if v.max() <= MAKS_VIF:
            break
        k = v.idxmax().split("=")[0]
        buang(k, "vif", t["m_vif"].format("inf" if np.isinf(v.max()) else f"{v.max():.1f}"))
    cap = ev // EPV
    if ada and _desain(F, ada, ref).shape[1] > cap:
        p = {k: _p_uni(jenis, F, y, k, ref) for k in ada}
        while ada and _desain(F, ada, ref).shape[1] > cap:
            k = max(ada, key=lambda k: (p[k], ada.index(k)))
            buang(k, "epv", t["m_epv"].format(_desain(F, ada, ref).shape[1], cap, ev, f"{p[k]:.2f}"))
    return ada, ref


def _hl(y, p, g=10):
    """Hosmer-Lemeshow: p-value chi-kuadrat dari g kelompok risiko prediksi (NaN bila sampel terlalu kecil)."""
    if len(y) < 5 * g:
        return np.nan
    d = pd.DataFrame({"y": y.to_numpy(), "p": np.asarray(p)})
    d["k"] = pd.qcut(d["p"].rank(method="first"), g, labels=False)
    o, e, n = d.groupby("k")["y"].sum(), d.groupby("k")["p"].sum(), d.groupby("k").size()
    v = e * (1 - e / n)
    ok = v > 0
    return float(chi2.sf((((o - e) ** 2) / v)[ok].sum(), g - 2))


def _auc(y, p):
    r = rankdata(p)
    n1 = int(y.sum())
    return float((r[np.asarray(y) == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def _brant(y, X, b, ref):
    """Pemeriksaan informal asumsi odds proporsional: logit terpisah tiap batas, cari koefisien yang berbalik tanda."""
    t = T[b]
    try:
        k = [_fit("logit", (y > j).astype(int), X).params[X.columns] for j in range(int(y.max()))]
    except Exception:
        return t["brant"].format(t["brant_gagal"])
    d = pd.concat(k, axis=1)
    balik = [c for c in d.index if (d.loc[c] > 0).any() and (d.loc[c] < 0).any()]
    return t["brant"].format(t["brant_balik"].format(", ".join(_label(c, ref, b) for c in balik)) if balik else t["brant_ok"])


def _gabung_ordinal(y, kode, b, form, q, log):
    """Gabungkan kategori berkasus < MIN_KASUS dengan tetangga yang lebih kecil; kembalikan indeks 0.. per baris dan label kelompok."""
    grup, n = [[c] for c in kode], [int((y == c).sum()) for c in kode]
    nama = lambda g: " + ".join(label_pilihan(form, q, c, b) for c in g)  # noqa: E731
    while len(grup) > 2 and min(n) < MIN_KASUS:
        i = n.index(min(n))
        j = min((x for x in (i - 1, i + 1) if 0 <= x < len(grup)), key=lambda x: (n[x], x))
        log.append((T[b]["gabung"], nama(grup[i]), T[b]["m_gabung"].format(nama(grup[i]), n[i], nama(grup[j]))))
        a, c = sorted((i, j))
        grup[a], n[a] = grup[a] + grup[c], n[a] + n[c]
        del grup[c], n[c]
    peta = {c: i for i, g in enumerate(grup) for c in g}
    return y.map(peta), [nama(g) for g in grup]


def _gabung_mnl(y, kode, b, log):
    """q_grup_sampel: referensi tetap REF_GRUP; kategori non-referensi kosong dibuang, yang kecil digabung dengan tetangga (kode berdekatan)."""
    t = T[b]
    nama = lambda g: " + ".join(GRUP_PENDEK.get(c, (c, c))[IDX[b]] for c in g)  # noqa: E731
    grup = [[c] for c in kode if c != REF_GRUP and (y == c).any()]
    for c in kode:
        if c != REF_GRUP and not (y == c).any():
            log.append((t["gabung"], nama([c]), t["m_kosong"].format(nama([c]))))
    n = [int(y.isin(g).sum()) for g in grup]
    while len(grup) > 1 and min(n) < MIN_KATEGORI_MNL:
        i = n.index(min(n))
        j = min((x for x in (i - 1, i + 1) if 0 <= x < len(grup)), key=lambda x: (n[x], x))
        log.append((t["gabung"], nama(grup[i]), t["m_gabung"].format(nama(grup[i]), n[i], nama(grup[j]))))
        a, c = sorted((i, j))
        grup[a], n[a] = grup[a] + grup[c], n[a] + n[c]
        del grup[c], n[c]
    peta = {REF_GRUP: 0, **{c: i for i, g in enumerate(grup, 1) for c in g}}
    return y.map(peta), [nama([REF_GRUP])] + [nama(g) for g in grup]


def _jalan(kode, jenis, hasil, judul, F, y, kunci, b, form=None, q=None, kategori=None, ekstra=None):
    """Satu model: penyaringan, pemasangan, ringkasan. Hasil selalu dict; kegagalan menjadi status dilewati."""
    t, log = T[b], []
    r = {"kode": kode, "jenis": jenis, "hasil": hasil, "judul": judul, "koef": pd.DataFrame(), "fit": {}, "log": log, "status": t["ok"],
         "ukuran": {"logit": "OR", "ordinal": "OR", "mnl": "RRR", "poisson": "IRR"}[jenis], "n": len(y), "kategori": kategori or []}
    try:
        if len(y) < MIN_N:
            raise _Lewati("r_n", len(y))
        if y.nunique() < 2:
            raise _Lewati("r_kls")
        ev = _kejadian(jenis, y)
        if ev < EPV:
            raise _Lewati("r_ev", ev)
        ada, ref = _saring(jenis, F, y, kunci, b, log, ev)
        if not ada:
            raise _Lewati("r_pred")
        X = _desain(F, ada, ref).dropna()
        y2 = y.loc[X.index]
        if len(y2) < MIN_N:
            raise _Lewati("r_n", len(y2))
        if y2.nunique() < y.nunique():
            raise _Lewati("r_kls")
        res = _fit(jenis, y2, X)
        terms = list(X.columns)
        d = _koef(jenis, res, terms)
        d["label"] = [_label(x, ref, b) for x in d["istilah"]]
        d["grup"] = [MODEL_MOBILITAS[x.split("=")[0]][1] for x in d["istilah"]]
        d["variant"] = t["poisson"] if jenis == "poisson" else ""
        ev2 = _kejadian(jenis, y2)
        f = {"n": len(y2), "dibuang": len(y) - len(y2), "ev": ev2, "istilah": len(terms), "epv": ev2 / len(terms)}
        if jenis == "logit":
            p = res.predict(sm.add_constant(X))
            f.update(r2=res.prsquared, aic=res.aic, p_lr=res.llr_pvalue, p_hl=_hl(y2, p), auc=_auc(y2, p), catatan="")
        elif jenis == "ordinal":
            n_k = y2.value_counts()
            ll0 = float((n_k * np.log(n_k / len(y2))).sum())
            f.update(r2=1 - res.llf / ll0, aic=res.aic, p_lr=float(chi2.sf(2 * (res.llf - ll0), len(terms))),
                     catatan=_brant(y2, X, b, ref) + "; " + t["urutan"].format(" < ".join(kategori)))
        elif jenis == "mnl":
            f.update(r2=res.prsquared, aic=res.aic, p_lr=res.llr_pvalue, catatan="")
        else:
            f.update(r2=1 - res.llf / res.llnull, aic=-2 * res.llf + 2 * len(res.params), p_lr=float(chi2.sf(2 * (res.llf - res.llnull), len(terms))))
            disp = res.pearson_chi2 / res.df_resid
            f["dispersi"], f["catatan"] = disp, t["disp_ok"].format(f"{disp:.2f}")
            if disp > DISPERSI:
                try:
                    nb = _fit("nb", y2, X)
                    dn = _koef("nb", nb, terms)
                    dn["label"], dn["grup"], dn["variant"] = d["label"].to_numpy(), d["grup"].to_numpy(), t["nb"]
                    f["aic_nb"] = -2 * nb.llf + 2 * len(nb.params)
                    f["catatan"] = t["disp"].format(f"{disp:.2f}", t["nb"] if f["aic_nb"] < f["aic"] else t["poisson"])
                    r["koef_nb"] = dn
                except _Lewati as e:
                    f["catatan"] = t["disp"].format(f"{disp:.2f}", f"{t['lewati']} NB: {t[e.args[0]]}")
            if ekstra:
                f["catatan"] += "; " + ekstra
        r.update(koef=d, fit=f, n=len(y2), ref=ref)
    except _Lewati as e:
        r["status"] = f"{t['lewati']}: " + t[e.args[0]].format(*e.args[1:])
        log.append((t["lewati"], "", r["status"]))
    except Exception as e:  # tidak pernah menghentikan pipeline
        r["status"] = f"{t['lewati']}: " + t["r_err"].format(type(e).__name__)
        log.append((t["lewati"], "", r["status"]))
    return r


def hitung(rt, form, bahasa):
    """Semua model; kembalikan (daftar hasil model, daftar hasil bertingkat yang tidak ada di form)."""
    b, t = bahasa, T[bahasa]
    F, tanya = _fitur(rt), form["tanya"]
    hs = lambda k: HASIL[k][IDX[b]] if k in HASIL else label_tanya(form, k, b)  # noqa: E731
    pakai = lambda asal: [k for k, s in MODEL_MOBILITAS.items() if not set(s[2]) & set(asal)]  # noqa: E731
    out, tak_ada = [], []
    ok = rt["track"].notna() if "track" in rt else pd.Series(False, index=rt.index)
    y = F["track_A"]
    for kode, m in (("1a", ok), ("1b", ok & (rt.get("q_pernah_terdampak") == "ya"))):
        out.append(_jalan(kode, "logit", hs("track"), t["judul"][kode], F[m], y[m].astype(int), pakai(("track", "q_grup_sampel")), b))
    for q in ORDINAL:
        info = tanya.get(q)
        if not info or info["tipe"] != "select_one":
            tak_ada.append(f"{q} ({t['m_tak_ada'].format(info['tipe'] if info else '-')})")
            continue
        if q not in rt:
            continue
        log, m = [], rt[q].notna()
        kode_q = urutan(form, q)
        yy, kat = _gabung_ordinal(rt.loc[m, q].astype(str), kode_q, b, form, q, log)
        r = _jalan("2", "ordinal", hs(q), t["judul"]["2"].format(hs(q)), F[m], yy, pakai((q, *KEMBAR.get(q, ()))), b, kategori=kat)
        r["log"] = log + r["log"]
        out.append(r)
    if "q_grup_sampel" in rt:
        m, log = rt["q_grup_sampel"].notna(), []
        yy, kat = _gabung_mnl(rt.loc[m, "q_grup_sampel"].astype(str), urutan(form, "q_grup_sampel"), b, log)
        r = _jalan("3", "mnl", hs("q_grup_sampel"), t["judul"]["3"], F[m], yy, pakai(("track", "q_grup_sampel")), b, kategori=kat)
        r["log"] = log + r["log"]
        out.append(r)
    adapt = [c for c in rt.columns if c.startswith("b_adapt_")]
    cnt = {"jumlah_koping": (rt[adapt] == "ya").sum(axis=1).astype(float).where(rt[adapt].notna().all(axis=1)) if adapt else _kosong(rt)}
    for q in HITUNG[1:]:
        cnt[q] = _num(rt, q)
    for q in HITUNG:
        s = cnt[q].dropna()
        if s.empty:
            continue
        ek = None
        if q in TERPOTONG:
            s, ek = s - s.min(), t["trunc"]
        asal = ("b_adapt",) if q == "jumlah_koping" else (q, *KEMBAR.get(q, ()))
        out.append(_jalan("4", "poisson", hs(q), t["judul"]["4"].format(hs(q)), F.loc[s.index], s.round().astype(int), pakai(asal), b, ekstra=ek))
    if out:
        out[0]["log"] = [(t["kode"], "tani, pdam", t["m_kode"].format("d_pekerjaan_krt, d_sumber_air"))] + out[0]["log"]
    return out, tak_ada


def _tabel(hasil, tak_ada, b):
    """Tiga DataFrame (koefisien, kecocokan, log) plus catatan, kolom dua bahasa."""
    t, kk, kf, kl = T[b], [], [], []
    for r in hasil:
        for d in (r["koef"], r.get("koef_nb")):
            for x in ([] if d is None or d.empty else d.itertuples()):
                kat = f"{r['kategori'][x.kategori]} vs {r['kategori'][0]}" if r["jenis"] == "mnl" else x.variant
                ref = re.search(r"\(vs (.+)\)", x.label)
                kk.append([r["kode"], r["hasil"], kat, x.label, ref.group(1) if ref else "-", r["ukuran"], x.est, x.lo, x.hi, x.p, x.p_bh])
        f = r["fit"]
        kf.append([r["kode"], r["hasil"], r["status"], f.get("n", r["n"]), f.get("dibuang", np.nan), f.get("ev", np.nan), f.get("istilah", np.nan),
                   f.get("epv", np.nan), f.get("r2", np.nan), f.get("aic", np.nan), f.get("p_lr", np.nan), f.get("p_hl", np.nan),
                   f.get("auc", np.nan), f.get("dispersi", np.nan), f.get("aic_nb", np.nan), f.get("catatan", "")])
        kl += [[r["kode"], r["hasil"], *x] for x in r["log"]]
    kl += [[t["tak_ada"], "", t["tak_ada"], q.split(" ")[0], q] for q in tak_ada]
    c = t["catatan"]
    baris = [c[0], c[1], c[2].format(int(MAKS_HILANG * 100), MIN_KASUS, MAKS_VIF, EPV), c[3], c[4].format(MIN_KASUS), c[5].format(MIN_KATEGORI_MNL),
             c[6].format(DISPERSI), c[7].format(", ".join(tak_ada) or t["tak_ada_semua"])]
    return (pd.DataFrame(kk, columns=t["kol_koef"]), pd.DataFrame(kf, columns=t["kol_fit"]), pd.DataFrame(kl, columns=t["kol_log"]),
            pd.DataFrame({t["sheet"][3]: baris}))


def _format_angka(path):
    """tulis_excel menampilkan float satu desimal; rasio dan statistik butuh lebih."""
    wb = load_workbook(path)
    for ws in wb:
        judul = [c.value for c in ws[1]]
        for j, h in enumerate(judul, start=1):
            for sel in ws.iter_cols(min_col=j, max_col=j, min_row=2):
                for c in sel:
                    if isinstance(c.value, float):
                        c.number_format = "0.0000" if str(h).startswith("p (") else "0.000"
    wb.save(path)


def _panel(r, b):
    """Panel gambar: satu per model, atau satu per kategori hasil untuk multinomial."""
    t, d = T[b], r["koef"]
    if d.empty:
        return [{"judul": r["judul"], "tab": None, "alasan": t["dilewati_panel"].format(r["status"].split(": ", 1)[-1])}]
    sub = f" (n = {r['n']})"
    if r["jenis"] != "mnl":
        return [{"judul": r["judul"] + sub, "tab": d}]
    return [{"judul": f"{k} vs {r['kategori'][0]}" + sub, "tab": d[d["kategori"] == j]} for j, k in enumerate(r["kategori"][1:], start=1)]


def _forest(panel, path, b, judul, ukuran, foot, catatan=None, kolom=False):
    """Forest plot rasio dengan CI 95% pada sumbu log; panel bertumpuk (satu kolom) atau berjajar (small multiples, sumbu y bersama)."""
    t, ink = T[b], gaya
    kunci = [k for k in GRUP if any(p["tab"] is not None and (p["tab"]["grup"] == k).any() for p in panel)]
    tab_ref = next(p["tab"] for p in panel if p["tab"] is not None)
    urut = {k: list(tab_ref[tab_ref["grup"] == k].sort_values("est", ascending=False)["istilah"]) for k in kunci}
    sem = pd.concat([p["tab"] for p in panel if p["tab"] is not None])
    lo, hi = max(sem["lo"].min(), 0.01), min(sem["hi"].max(), 100.0)
    lo, hi = min(lo, 0.8) * 0.8, max(hi, 1.25) * 1.25
    ticks = [v for v in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100) if lo <= v <= hi]
    foot = textwrap.fill(foot, int((3.0 + 3.3 * len(panel) if kolom else 10.2) * 14))
    foot = (catatan + "\n" if catatan else "") + foot
    K, W = len(panel), (3.0 + 3.3 * len(panel) if kolom else 10.2)
    rows_all = []
    for p in panel:
        rows = []
        if p["tab"] is not None:
            tab = p["tab"].set_index("istilah")
            for k in kunci:
                ada = [x for x in (urut[k] if kolom else list(tab[tab["grup"] == k].sort_values("est", ascending=False).index)) if x in tab.index]
                if ada:
                    rows.append(("h", GRUP[k][IDX[b]], None))
                    rows += [("t", x, tab.loc[x]) for x in ada]
        rows_all.append(rows)
    alt = [max(0.9, 0.27 * max(len(r), 3) + 0.35) for r in rows_all]
    nfoot = foot.count("\n") + 1
    if kolom:
        alt = [max(alt)] * K
        H = alt[0] + 1.2 + 0.2 + nfoot * 0.17 + 0.55
        fig = plt.figure(figsize=(W, H))
        sisi = 3.4 / W
        ax = [fig.add_axes([sisi + i * 3.3 / W, (0.55 + nfoot * 0.17 + 0.3) / H, 2.8 / W, alt[0] / H]) for i in range(K)]
    else:
        H = sum(alt) + 0.65 * K + 0.5 + 0.55 + nfoot * 0.17
        fig = plt.figure(figsize=(W, H))
        y0, ax = (0.55 + nfoot * 0.17 + 0.3), []
        for a in reversed(alt):
            ax.insert(0, fig.add_axes([3.7 / W, y0 / H, 4.5 / W, a / H]))
            y0 += a + 0.65
    for i, (a, p, rows) in enumerate(zip(ax, panel, rows_all)):
        a.set_xscale("log")
        a.set_xlim(lo, hi)
        a.set_xticks(ticks)
        a.set_xticklabels([f"{v:g}" for v in ticks])
        a.minorticks_off()
        a.grid(axis="y", visible=False)
        a.set_title(textwrap.fill(p["judul"], 34 if kolom else 90), loc="left", fontsize=10, pad=6)
        if not rows:
            a.set_yticks([])
            a.text(0.0, 0.5, p.get("alasan", ""), transform=a.transAxes, va="center", color=ink.TINTA2, fontsize=9)
            continue
        N = len(rows)
        a.set_ylim(-0.6, N - 0.4)
        a.axvline(1, color=ink.TINTA2, lw=0.9, zorder=1)
        pos, lab = [], []
        for j, (jenis, nama, x) in enumerate(rows):
            yy = N - 1 - j
            if jenis == "h":
                if j:
                    a.axhline(yy + 0.5, color=ink.GRID, lw=0.8, zorder=0)
                if i == 0 or not kolom:
                    a.text(-0.02, yy, nama, transform=a.get_yaxis_transform(), ha="right", va="center", fontweight="bold", color=ink.TINTA, fontsize=9)
                continue
            warna = ink.KATEGORI[0] if x["p"] < 0.05 else ink.NETRAL
            a.hlines(yy, max(x["lo"], lo), min(x["hi"], hi), color=warna, lw=2.2, zorder=2)
            a.plot(x["est"], yy, "o", ms=5.5, color=warna, mec=ink.SUMBU if warna == ink.NETRAL else warna, mew=0.8, zorder=3)
            if x["lo"] < lo:
                a.plot(lo, yy, "<", ms=4, color=warna, zorder=3)
            if x["hi"] > hi:
                a.plot(hi, yy, ">", ms=4, color=warna, zorder=3)
            if not kolom:
                a.text(1.02, yy, f"{x['est']:.2f} ({x['lo']:.2f}-{x['hi']:.2f})", transform=a.get_yaxis_transform(), va="center", fontsize=8, color=ink.TINTA2)
            pos.append(yy)
            lab.append(x["label"])
        a.set_yticks(pos if (i == 0 or not kolom) else [])
        a.set_yticklabels(lab if (i == 0 or not kolom) else [], fontsize=9)
        a.tick_params(axis="y", length=0)
        a.tick_params(axis="x", labelbottom=True)
        if i == K - 1 or kolom:
            a.set_xlabel(t["sumbu"][ukuran], fontsize=9 if kolom else 10)
    fig.text(0.01, 1 - 0.25 / H, judul, fontsize=12, fontweight="bold", color=ink.TINTA, va="top")
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=ink.KATEGORI[0], label=t["sig"]),
                        Line2D([], [], marker="o", ls="", color=ink.NETRAL, mec=ink.SUMBU, label=t["nsig"])],
               loc="upper right", ncol=2, bbox_to_anchor=(0.99, 1 - 0.1 / H), fontsize=9, labelcolor=ink.TINTA2)
    return ink.simpan(fig, Path(path), foot)


def semua(rt, form, bahasa, folder, catatan=None):
    """Hitung semua model dan tulis regresi.xlsx serta diagram forest; kembalikan daftar path."""
    folder, t = Path(folder), T[bahasa]
    hasil, tak_ada = hitung(rt, form, bahasa)
    koef, fit, log, cat = _tabel(hasil, tak_ada, bahasa)
    xlsx = tulis_excel(dict(zip(t["sheet"], [koef, fit, log, cat])), folder / "regresi.xlsx")
    _format_angka(xlsx)
    paths, jf = [xlsx], t["judul_fig"]
    def gambar(nama, pilih, ukuran, foot, kolom=False):
        panel = [p for r in hasil if pilih(r) for p in _panel(r, bahasa)]
        if any(p["tab"] is not None for p in panel):
            paths.append(_forest(panel, folder / f"{nama}.png", bahasa, jf[nama], ukuran, foot, catatan, kolom))
    gambar("or_mobilitas", lambda r: r["kode"] in ("1a", "1b"), "OR", t["foot"])
    gambar("or_ordinal", lambda r: r["kode"] == "2", "OR", t["foot"] + t["foot_ord"])
    gambar("rrr_mobilitas", lambda r: r["kode"] == "3", "RRR", t["foot"], kolom=True)
    gambar("irr_hitung", lambda r: r["kode"] == "4", "IRR", t["foot"] + t["foot_irr"])
    return paths
