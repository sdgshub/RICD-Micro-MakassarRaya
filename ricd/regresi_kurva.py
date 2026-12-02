"""Kurva dan grafik regresi: S-kurva logit, ROC dan kalibrasi, kurva ordinal, multinomial, Poisson, regresi linier, dan diagnostik residual.

Model diambil dari regresi.hitung (objek yang sama dengan tabel koefisien). Semua kurva adalah prediksi model, bukan tren teramati;
angka ringkasan tiap kurva ditulis ke kurva.json untuk narasi_regresi. Grafik yang modelnya tidak tersedia dilewati tanpa menghentikan pipeline.
"""
import json
import re
import textwrap
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.ticker import FuncFormatter, MaxNLocator
from scipy.special import expit
from scipy.stats import norm, skew
from statsmodels.nonparametric.smoothers_lowess import lowess

from . import gaya, regresi
from .regresi import HASIL, IDX, MIN_N
from .regresi import MODEL_MOBILITAS as MM
from .sintesis import skor_dampak

Z = 1.96
SKALA = {"usia": 10, "lama": 10}   # pembagi di regresi._fitur: kembali ke satuan asli untuk sumbu
NAMA = ["kurva_logit", "roc_kalibrasi", "kurva_ordinal", "kurva_multinomial", "kurva_poisson", "linier", "diagnostik"]
JSON = "kurva.json"

T = {
    "id": {
        "tahan": "Prediktor lain ditahan di rata-rata (numerik) atau modus (biner dan kabupaten/kota).",
        "prediksi": "Kurva adalah prediksi model, bukan tren teramati.",
        "pita": " Pita = CI 95%.",
        "semua": "Semua responden",
        "logit_j": "Peluang Track A terprediksi menurut {x} (Model 1a, n = {n})", "logit_y": "Peluang Track A terprediksi",
        "logit_f": " Tanda kecil di dasar = sebaran data.",
        "roc_j": "Kurva ROC", "roc_x": "1 - spesifisitas", "roc_y": "Sensitivitas", "model": "Model {k}: AUC = {a:.2f}",
        "kal_j": "Kalibrasi menurut desil peluang terprediksi", "kal_x": "Peluang terprediksi (rata-rata desil)",
        "kal_y": "Proporsi Track A teramati", "roc_f": "Dihitung pada data yang sama dengan pemasangan model, sehingga AUC cenderung optimistis. "
        "Garis putus-putus: tebakan acak (kiri) dan kalibrasi sempurna (kanan). Titik = satu desil.",
        "ord_j": "Peluang terprediksi tiap kategori {h} menurut {x} (Model 2, n = {n})", "ord_y": "Peluang terprediksi",
        "ord_f": "Luas bertumpuk dari kategori terendah (bawah) ke tertinggi (atas); pita CI tidak digambar. ",
        "mnl_j": "Peluang terprediksi tipe mobilitas menurut {x} (Model 3, n = {n})", "mnl_f": "Tiap garis = satu tipe; pita CI tidak digambar. ",
        "poi_y": "Hitungan terprediksi (rata-rata)", "poi_f": "Poisson dengan galat baku robust (HC1); titik = data teramati dengan getar acak kecil. ",
        "di_atas": "{k} titik di atas sumbu tidak ditampilkan",
        "lin_yn": ["Biaya air per bulan", "Bulan kekurangan air"], "lin_xn": ["jumlah ART", "skor dampak"], "menurut": "menurut", "lin_s": ["orang", "poin skor"],
        "lin_x": ["Jumlah ART (orang)", "Skor dampak (0 sampai 5)"], "lin_y": ["Biaya air per bulan (ribu Rp, skala log)", "Bulan kekurangan air"],
        "lin_n": "n = {n}", "lin_st_log": "R² = {r2:.2f}; kemiringan {b:+.1f}% per {s} (CI 95% {lo:+.1f}% sampai {hi:+.1f}%); n = {n}",
        "lin_st": "R² = {r2:.2f}; kemiringan {b:+.2f} bulan per {s} (CI 95% {lo:+.2f} sampai {hi:+.2f}); n = {n}",
        "lin_f": "OLS dengan galat baku robust HC1. Garis = prediksi model (bukan tren teramati), pita = CI 95%, titik = data dengan getar acak kecil. ",
        "lin_nol": "Biaya 0 dikeluarkan dari model log ({k} baris).",
        "di_pj": "Residual Pearson: {h} (n = {n})", "di_px": "Hitungan terprediksi", "di_py": "Residual Pearson",
        "di_hj": "Residual deviance Model 1a (n = {n})", "di_hx": "Residual deviance", "di_hy": "Jumlah rumah tangga",
        "di_qj": "Q-Q residual regresi linier", "di_qx": "Kuantil normal teoretis", "di_qy": "Residual terstandar",
    },
    "en": {
        "tahan": "Other predictors are held at the mean (numeric) or mode (binary and regency/city).",
        "prediksi": "Curves are model predictions, not observed trends.",
        "pita": " Band = 95% CI.",
        "semua": "All respondents",
        "logit_j": "Predicted probability of Track A by {x} (Model 1a, n = {n})", "logit_y": "Predicted probability of Track A",
        "logit_f": " Small ticks at the base = data spread.",
        "roc_j": "ROC curve", "roc_x": "1 - specificity", "roc_y": "Sensitivity", "model": "Model {k}: AUC = {a:.2f}",
        "kal_j": "Calibration by decile of predicted probability", "kal_x": "Predicted probability (decile mean)",
        "kal_y": "Observed share in Track A", "roc_f": "Computed on the same data used to fit the models, so AUC tends to be optimistic. "
        "Dashed lines: random guess (left) and perfect calibration (right). Dot = one decile.",
        "ord_j": "Predicted probability of each {h} category by {x} (Model 2, n = {n})", "ord_y": "Predicted probability",
        "ord_f": "Stacked areas from the lowest category (bottom) to the highest (top); no CI band is drawn. ",
        "mnl_j": "Predicted probability of mobility type by {x} (Model 3, n = {n})", "mnl_f": "Each line = one type; no CI band is drawn. ",
        "poi_y": "Predicted count (mean)", "poi_f": "Poisson with robust standard errors (HC1); dots = observed data with small random jitter. ",
        "di_atas": "{k} points above the axis not shown",
        "lin_yn": ["Monthly water cost", "Months short of water"], "lin_xn": ["household size", "impact score"], "menurut": "by", "lin_s": ["person", "score point"],
        "lin_x": ["Household size (persons)", "Impact score (0 to 5)"], "lin_y": ["Monthly water cost (thousand Rp, log scale)", "Months short of water"],
        "lin_n": "n = {n}", "lin_st_log": "R² = {r2:.2f}; slope {b:+.1f}% per {s} (95% CI {lo:+.1f}% to {hi:+.1f}%); n = {n}",
        "lin_st": "R² = {r2:.2f}; slope {b:+.2f} months per {s} (95% CI {lo:+.2f} to {hi:+.2f}); n = {n}",
        "lin_f": "OLS with HC1 robust standard errors. Line = model prediction (not an observed trend), band = 95% CI, dots = data with small random jitter. ",
        "lin_nol": "Cost of 0 excluded from the log model ({k} rows).",
        "di_pj": "Pearson residuals: {h} (n = {n})", "di_px": "Fitted count", "di_py": "Pearson residual",
        "di_hj": "Deviance residuals, Model 1a (n = {n})", "di_hx": "Deviance residual", "di_hy": "Households",
        "di_qj": "Q-Q plot of linear-model residuals", "di_qx": "Theoretical normal quantile", "di_qy": "Standardized residual",
    },
}

def _pasang(rt, form, b):
    """regresi.hitung dengan objek model terpasang ikut disimpan di tiap hasil (kunci res, y, X)."""
    fit0, jalan0, rek = regresi._fit, regresi._jalan, []

    def fit(jenis, y, X):
        res = fit0(jenis, y, X)
        rek.append((jenis, y, X, res))
        return res

    def jalan(*a, **k):
        rek.clear()
        r = jalan0(*a, **k)
        if r["koef"].empty:
            return r
        terms = list(r["koef"]["istilah"].unique())
        for jenis, y, X, res in reversed(rek):
            if jenis == r["jenis"] and list(X.columns) == terms and len(y) == r["n"]:
                r.update(res=res, y=y, X=X)
                break
        return r

    regresi._fit, regresi._jalan = fit, jalan
    try:
        return regresi.hitung(rt, form, b)[0]
    finally:
        regresi._fit, regresi._jalan = fit0, jalan0


def _kuat(r, utama=None):
    """Prediktor numerik terkuat (p Wald terkecil) di model r; utama dipakai bila ada."""
    d = r["koef"]
    d = d[d["istilah"].map(lambda t: MM.get(t, ("",))[0] == "num")]
    if d.empty:
        return None
    return utama if utama in set(d["istilah"]) else d.groupby("istilah")["p"].min().idxmin()


def _nama(k, b):
    """(nama, satuan) prediktor dari label model, mis. ('Lama tinggal', 'tahun')."""
    m = re.match(r"(.+?) \(per (?:10 )?(.+)\)$", MM[k][3 + IDX[b]])
    return (m[1], m[2]) if m else (MM[k][3 + IDX[b]], "")


def _baris(X, k, grid, ubah=None):
    """Matriks desain kurva: kolom k menyapu grid, kolom lain di rata-rata (biner: modus), ubah menimpa kolom tertentu."""
    m = X.mean()
    m = m.where(~X.isin([0, 1]).all(), (m >= 0.5).astype(float))
    D = pd.DataFrame(np.tile(m.to_numpy(), (len(grid), 1)), columns=X.columns)
    D[k] = grid
    for c, v in (ubah or {}).items():
        D[c] = v
    return D


def _lin(res, D):
    """Prediktor linier dan galat bakunya dari matriks desain D (tanpa konstanta)."""
    A = sm.add_constant(D, has_constant="add")[list(res.params.index)].to_numpy(float)
    return A @ np.asarray(res.params, float), np.sqrt(np.einsum("ij,jk,ik->i", A, np.asarray(res.cov_params(), float), A))


def _spasi(ys, gap):
    """Geser posisi label agar berjarak minimal gap; urutan tetap, rata-rata pergeseran dipusatkan."""
    ys = np.asarray(ys, float)
    o = np.argsort(ys, kind="stable")
    p = ys[o].copy()
    for i in range(1, len(p)):
        p[i] = max(p[i], p[i - 1] + gap)
    p -= (p - ys[o]).mean()
    out = np.empty_like(p)
    out[o] = p
    return out


def _label(ax, ys, teks, warna, lebar=17):
    """Label langsung di tepi kanan sumbu: titik warna dan teks tinta, posisi vertikal digeser agar tidak bertabrakan."""
    lo, hi = ax.get_ylim()
    baris = max(len(textwrap.wrap(t, lebar)) or 1 for t in teks)
    tinggi = ax.get_position().height * ax.figure.get_figheight() * 72
    p = _spasi(ys, (baris * 11.5 + 5) / tinggi * (hi - lo))
    tr = ax.get_yaxis_transform()
    for y, t, c in zip(p, teks, warna):
        ax.plot([1.015], [y], "o", color=c, ms=6, transform=tr, clip_on=False)
        ax.annotate(textwrap.fill(t, lebar), (1.015, y), xycoords=tr, xytext=(8, 0), textcoords="offset points", va="center", fontsize=9,
                    color=gaya.TINTA, annotation_clip=False)


def _kanvas(W, H, foot, catatan, baris=1, kolom=1, kanan=0.4, atas=0.75, **kw):
    """Figur dengan margin tetap (inci); kembalikan (fig, sumbu, teks catatan kaki)."""
    teks = (catatan + "\n" if catatan else "") + textwrap.fill(foot, int(W * 14))
    bawah = 0.8 + 0.17 * (teks.count("\n") + 1)
    tinggi = H + bawah + atas
    fig, ax = plt.subplots(baris, kolom, figsize=(W, tinggi), **kw)
    fig.subplots_adjust(bottom=bawah / tinggi, top=1 - atas / tinggi, left=0.85 / W, right=1 - kanan / W)
    return fig, ax, teks


def _k(s):
    """Huruf pertama kecil (nama di tengah kalimat), singkatan seperti ART dan RT tetap."""
    return s[:1].lower() + s[1:] if s[1:2].islower() else s


def _sumbu_x(ax, X, k, b):
    """Label sumbu x dari nama dan satuan prediktor; bilangan bulat bila prediktor berupa hitungan."""
    nm, sat = _nama(k, b)
    ax.set_xlabel(f"{nm} ({sat})" if sat else nm)
    if (X[k] % 1 == 0).all() and SKALA.get(k, 1) == 1:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    return nm, sat


def _grid(X, k, n=80):
    return np.linspace(X[k].min(), X[k].max(), n)


# ---------- 1. S-kurva logit ----------
def _logit(m, b, catatan):
    r, t = m.get("1a"), T[b]
    k = _kuat(r) if r else None
    if k is None:
        return None
    X, res, s = r["X"], r["res"], SKALA.get(k, 1)
    kab = [c for c in X.columns if c.startswith("kabupaten=")]
    nol = {c: 0.0 for c in kab}
    garis = ([(r["ref"]["kabupaten"], nol)] + [(c.split("=", 1)[1], {**nol, c: 1.0}) for c in kab]) if kab else [(t["semua"], {})]
    g, q = _grid(X, k), X[k].quantile([0.1, 0.9]).to_numpy()
    fig, ax, foot = _kanvas(8.2, 4.4, t["prediksi"] + " " + t["tahan"] + t["pita"] + t["logit_f"], catatan, kanan=1.9)
    ringkas, akhir = [], []
    for i, (nama, ubah) in enumerate(garis):
        c = gaya.KATEGORI[i]
        eta, se = _lin(res, _baris(X, k, g, ubah))
        ax.fill_between(g * s, expit(eta - Z * se), expit(eta + Z * se), color=c, alpha=0.14, lw=0)
        ax.plot(g * s, expit(eta), color=c, lw=2.2)
        e2, s2 = _lin(res, _baris(X, k, q, ubah))
        ringkas.append({"nama": nama, "p": expit(e2).tolist(), "lo": expit(e2 - Z * s2).tolist(), "hi": expit(e2 + Z * s2).tolist()})
        akhir.append((expit(eta[-1]), nama, c))
    ax.plot(X[k] * s, np.full(len(X), -0.025), "|", color=gaya.SUMBU, alpha=0.3, ms=5)
    ax.set_xlim(g[0] * s, g[-1] * s)
    ax.set_ylim(-0.05, 1.03)
    ax.set_yticks(np.linspace(0, 1, 5))
    nm, sat = _sumbu_x(ax, X, k, b)
    ax.set_ylabel(t["logit_y"])
    ax.set_title(textwrap.fill(t["logit_j"].format(x=_k(nm), n=len(X)), 80), pad=8)
    _label(ax, [a[0] for a in akhir], [a[1] for a in akhir], [a[2] for a in akhir])
    return fig, foot, {"x": nm, "satuan": sat, "kunci": k, "n": len(X), "xp": (q * s).tolist(), "garis": ringkas}


# ---------- 2. ROC dan kalibrasi ----------
def _roc(y, p):
    y = np.asarray(y)[np.argsort(-np.asarray(p), kind="stable")]
    return np.r_[0, np.cumsum(1 - y)] / (len(y) - y.sum()), np.r_[0, np.cumsum(y)] / y.sum()


def _desil(y, p, g):
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["k"] = pd.qcut(d["p"].rank(method="first"), g, labels=False)
    return d.groupby("k").agg(p=("p", "mean"), y=("y", "mean"))


def _roc_kal(m, b, catatan):
    ada = [(k, m[k]) for k in ("1a", "1b") if k in m]
    if not ada:
        return None
    t = T[b]
    fig, (a1, a2), foot = _kanvas(10.4, 4.2, t["roc_f"], catatan,
                                  kolom=2, kanan=0.3)
    fig.subplots_adjust(wspace=0.32)
    ringkas = {}
    for i, (k, r) in enumerate(ada):
        c, y = gaya.KATEGORI[i], r["y"]
        p = r["res"].predict(sm.add_constant(r["X"], has_constant="add"))
        auc = regresi._auc(y, p)
        a1.plot(*_roc(y, p), color=c, lw=2.2, label=t["model"].format(k=k, a=auc) + f" (n = {len(y)})")
        d = _desil(y, p, 10 if len(y) >= 100 else 5)
        a2.plot(d["p"], d["y"], "-o", color=c, lw=1.5, ms=5, label=f"Model {k} (n = {len(y)})")
        ringkas[k] = {"auc": auc, "n": len(y), "selisih_rata": float((d["p"] - d["y"]).abs().mean()), "selisih_maks": float((d["p"] - d["y"]).abs().max()),
                      "desil": len(d)}
    for a, jx, jy, jj in ((a1, "roc_x", "roc_y", "roc_j"), (a2, "kal_x", "kal_y", "kal_j")):
        a.plot([0, 1], [0, 1], ls="--", color=gaya.SUMBU, lw=1)
        a.set_xlim(-0.02, 1.02)
        a.set_ylim(-0.02, 1.02)
        a.set_aspect("equal", adjustable="box")
        a.set_xlabel(t[jx])
        a.set_ylabel(t[jy])
        a.legend(loc="lower right", fontsize=9, labelcolor=gaya.TINTA)
    a1.set_title(t["roc_j"], pad=8)
    a2.set_title(t["kal_j"], pad=8)
    return fig, foot, ringkas


# ---------- 3 dan 4. Kurva ordinal dan multinomial ----------
def _ordinal(hasil, b, catatan):
    ada = [r for r in hasil if r["kode"] == "2" and "res" in r and _kuat(r)]
    r = next((x for x in ada if x["hasil"] == HASIL["b_pendapatan_rt"][IDX[b]]), ada[0] if ada else None)
    if r is None:
        return None
    t, k = T[b], _kuat(r)
    X, res, s = r["X"], r["res"], SKALA.get(k, 1)
    g, q = _grid(X, k), X[k].quantile([0.1, 0.9]).to_numpy()
    prob = lambda v: np.asarray(res.model.predict(np.asarray(res.params, float), exog=_baris(X, k, v).to_numpy(float)))   # noqa: E731
    P, Pq = prob(g), prob(q)
    kat, warna = r["kategori"], gaya.warna_urut(P.shape[1])
    h = re.sub(r" [(].*", "", r["hasil"])
    fig, ax, foot = _kanvas(8.2, 4.4, t["prediksi"] + " " + t["tahan"] + " " + t["ord_f"], catatan, kanan=2.1)
    ax.stackplot(g * s, P.T, colors=warna, edgecolor="white", linewidth=0.6)
    ax.set_xlim(g[0] * s, g[-1] * s)
    ax.set_ylim(0, 1)
    ax.grid(False)
    nm, sat = _sumbu_x(ax, X, k, b)
    ax.set_ylabel(t["ord_y"])
    ax.set_title(textwrap.fill(t["ord_j"].format(h=_k(h), x=_k(nm), n=len(X)), 75), pad=8)
    _label(ax, P[-1].cumsum() - P[-1] / 2, kat, warna, 20)
    return fig, foot, {"hasil": h, "x": nm, "satuan": sat, "n": len(X), "xp": (q * s).tolist(), "kategori": kat, "p_rendah": Pq[0].tolist(), "p_tinggi": Pq[1].tolist()}


def _multinomial(hasil, b, catatan):
    r = next((x for x in hasil if x["kode"] == "3" and "res" in x and _kuat(x)), None)
    if r is None:
        return None
    t, k = T[b], _kuat(r, "lama")
    X, res, s = r["X"], r["res"], SKALA.get(k, 1)
    g, q = _grid(X, k), X[k].quantile([0.1, 0.9]).to_numpy()
    prob = lambda v: np.asarray(res.predict(sm.add_constant(_baris(X, k, v), has_constant="add")))   # noqa: E731
    P, Pq = prob(g), prob(q)
    kat = r["kategori"]
    fig, ax, foot = _kanvas(8.2, 4.4, t["prediksi"] + " " + t["tahan"] + " " + t["mnl_f"], catatan, kanan=2.1)
    warna = gaya.KATEGORI[:P.shape[1]]
    for j, c in enumerate(warna):
        ax.plot(g * s, P[:, j], color=c, lw=2.2)
    ax.set_xlim(g[0] * s, g[-1] * s)
    ax.set_ylim(0, min(1.0, P.max() * 1.1 + 0.02))
    nm, sat = _sumbu_x(ax, X, k, b)
    ax.set_ylabel(t["ord_y"])
    ax.set_title(textwrap.fill(t["mnl_j"].format(x=_k(nm), n=len(X)), 75), pad=8)
    _label(ax, P[-1], kat, warna, 20)
    return fig, foot, {"x": nm, "satuan": sat, "n": len(X), "xp": (q * s).tolist(), "kategori": kat, "p_rendah": Pq[0].tolist(), "p_tinggi": Pq[1].tolist()}


# ---------- 5. Kurva Poisson ----------
def _poisson_model(hasil, b):
    nama = [HASIL[q][IDX[b]] for q in ("jumlah_koping", "b_bulan_air_kurang")]
    return [r for n in nama for r in hasil if r["kode"] == "4" and r["hasil"] == n and "res" in r]


def _poisson(hasil, b, catatan):
    ps = [(r, _kuat(r)) for r in _poisson_model(hasil, b)]
    ps = [(r, k) for r, k in ps if k]
    if not ps:
        return None
    t, rng = T[b], np.random.default_rng(0)
    fig, ax, foot = _kanvas(5.2 * len(ps), 4.2, t["prediksi"] + " " + t["tahan"] + t["pita"] + " " + t["poi_f"], catatan, kolom=len(ps), kanan=0.3, squeeze=False)
    fig.subplots_adjust(wspace=0.28)
    ringkas = []
    for a, (r, k) in zip(ax[0], ps):
        X, y, res, s = r["X"], r["y"].to_numpy(float), r["res"], SKALA.get(k, 1)
        g, q = _grid(X, k), np.array([X[k].min(), X[k].max()])
        eta, se = _lin(res, _baris(X, k, g))
        e2, s2 = _lin(res, _baris(X, k, q))
        gx = X[k].to_numpy() * s
        jx = rng.uniform(-1, 1, len(X)) * 0.015 * np.ptp(gx) if X[k].nunique() <= 15 else 0
        top = max(np.percentile(y, 99) + 1, np.exp(eta + Z * se).max() * 1.15)
        a.scatter(gx + jx, y + 0.12 * rng.uniform(-1, 1, len(y)), s=14, color=gaya.SUMBU, alpha=0.4, lw=0, zorder=1)
        a.fill_between(g * s, np.exp(eta - Z * se), np.exp(eta + Z * se), color=gaya.KATEGORI[0], alpha=0.18, lw=0, zorder=2)
        a.plot(g * s, np.exp(eta), color=gaya.KATEGORI[0], lw=2.4, zorder=3)
        a.set_xlim(g[0] * s - 0.03 * (g[-1] - g[0]) * s, g[-1] * s + 0.03 * (g[-1] - g[0]) * s)
        a.set_ylim(-0.4, top)
        nm, sat = _sumbu_x(a, X, k, b)
        a.set_ylabel(t["poi_y"])
        a.set_title(textwrap.fill(f"{re.sub(r' [(].*', '', r['hasil'])} (n = {len(X)})", 44), pad=8)
        if (y > top).any():
            a.text(0.99, 0.97, t["di_atas"].format(k=int((y > top).sum())), transform=a.transAxes, ha="right", va="top", fontsize=8, color=gaya.TINTA2)
        ringkas.append({"hasil": re.sub(r" [(].*", "", r["hasil"]), "x": nm, "satuan": sat, "n": len(X), "xp": (q * s).tolist(),
                        "mu": np.exp(e2).tolist(), "lo": np.exp(e2 - Z * s2).tolist(), "hi": np.exp(e2 + Z * s2).tolist(), "irr": float(np.exp(res.params[k] / s))})
    return fig, foot, ringkas


# ---------- 6. Regresi linier ----------
def _linier(rt, b):
    """Dua regresi OLS (HC1): biaya air per bulan ~ jumlah ART dan bulan kurang air ~ skor dampak; y di-log bila miring ke kanan dan positif."""
    spek = [(rt.get("b_biaya_air"), rt.get("d_jumlah_art"), True), (rt.get("b_bulan_air_kurang"), skor_dampak(rt), False)]
    out = []
    for i, (y, x, boleh_log) in enumerate(spek):
        if y is None or x is None:
            continue
        d = pd.DataFrame({"y": pd.to_numeric(y, errors="coerce"), "x": pd.to_numeric(x, errors="coerce")}).dropna()
        miring = len(d) >= MIN_N and skew(d["y"]) > 1
        nol = int((d["y"] <= 0).sum()) if boleh_log and miring else 0
        d = d[d["y"] > 0] if boleh_log and miring else d
        if len(d) < MIN_N or d["x"].nunique() < 3 or d["y"].nunique() < 3:
            continue
        lg = boleh_log and miring
        res = sm.OLS(np.log(d["y"]) if lg else d["y"], sm.add_constant(d["x"])).fit(cov_type="HC1")
        out.append({"i": i, "d": d, "res": res, "log": lg, "nol": nol})
    return out


def _judul_lin(t, i):
    return f"{t['lin_yn'][i]} {t['menurut']} {t['lin_xn'][i]}"


def _linier_gambar(lin, b, catatan):
    if not lin:
        return None
    t = T[b]
    fig, ax, foot = _kanvas(5.4 * len(lin), 4.2, t["lin_f"]
                            + " ".join(t["lin_nol"].format(k=m["nol"]) for m in lin if m["nol"]), catatan, kolom=len(lin), kanan=0.3, atas=1.0, squeeze=False)
    fig.subplots_adjust(wspace=0.3)
    ringkas = []
    rng = np.random.default_rng(1)
    for a, m in zip(ax[0], lin):
        d, res, i = m["d"], m["res"], m["i"]
        g = np.linspace(d["x"].min(), d["x"].max(), 60)
        eta, se = _lin(res, pd.DataFrame({"x": g}))
        f = np.exp if m["log"] else (lambda v: v)
        jit = 0.1 * rng.uniform(-1, 1, len(d)) if d["x"].nunique() <= 15 else 0
        a.scatter(d["x"] + jit, d["y"], s=16, color=gaya.SUMBU, alpha=0.4, lw=0, zorder=1)
        a.fill_between(g, f(eta - Z * se), f(eta + Z * se), color=gaya.KATEGORI[0], alpha=0.18, lw=0, zorder=2)
        a.plot(g, f(eta), color=gaya.KATEGORI[0], lw=2.4, zorder=3)
        if m["log"]:
            a.set_yscale("log")
            a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}"))
            a.minorticks_off()
        bb, (lo, hi) = float(res.params["x"]), res.conf_int().loc["x"]
        if m["log"]:
            bb, lo, hi = ((np.exp(v) - 1) * 100 for v in (bb, lo, hi))
        kunci = "lin_st_log" if m["log"] else "lin_st"
        a.text(0, 1.03, t[kunci].format(r2=res.rsquared, b=bb, lo=lo, hi=hi, n=len(d), s=t["lin_s"][i]), transform=a.transAxes, fontsize=8.5, color=gaya.TINTA, va="bottom")
        a.set_title(_judul_lin(t, i), pad=24)
        a.set_xlabel(t["lin_x"][i])
        a.set_ylabel(t["lin_y"][i])
        ringkas.append({"y": t["lin_yn"][i], "x": t["lin_xn"][i], "s": t["lin_s"][i], "n": len(d), "log": m["log"], "nol": m["nol"],
                        "r2": float(res.rsquared), "b": float(bb), "lo": float(lo), "hi": float(hi), "p": float(res.pvalues["x"]), "kecil": int((d["y"] < 1000).sum()) if i == 0 else None})
    return fig, foot, ringkas


# ---------- 7. Diagnostik ----------
def _diagnostik(m, hasil, lin, b, catatan):
    ps, a1m = _poisson_model(hasil, b), m.get("1a")
    if not (ps or a1m or lin):
        return None
    t = T[b]
    fig, ax, foot = _kanvas(13.2, 3.9, "", catatan, kolom=3, kanan=0.3)
    fig.subplots_adjust(wspace=0.32)
    ringkas = {}
    a = ax[0]
    if ps:
        res = ps[0]["res"]
        f, e = np.asarray(res.fittedvalues, float), np.asarray(res.resid_pearson, float)
        a.scatter(f, e, s=14, color=gaya.SUMBU, alpha=0.4, lw=0)
        a.axhline(0, color=gaya.SUMBU, lw=1)
        try:
            ls = lowess(e, f, frac=0.7)
            a.plot(ls[:, 0], ls[:, 1], color=gaya.KATEGORI[0], lw=2.2)
        except Exception:
            pass
        a.set_xlabel(t["di_px"])
        a.set_ylabel(t["di_py"])
        a.set_title(textwrap.fill(t["di_pj"].format(h=re.sub(r" [(].*", "", ps[0]["hasil"]), n=len(f)), 36), pad=8)
        ringkas["poisson"] = {"hasil": re.sub(r" [(].*", "", ps[0]["hasil"]), "n": len(f), "maks": float(np.abs(e).max()), "persen_besar": float((np.abs(e) > 2).mean() * 100)}
    else:
        a.set_axis_off()
    a = ax[1]
    if a1m:
        dv = np.asarray(a1m["res"].resid_dev, float)
        a.hist(dv, bins=30, color=gaya.KATEGORI[0], edgecolor="white", lw=0.6)
        a.set_xlabel(t["di_hx"])
        a.set_ylabel(t["di_hy"])
        a.set_title(t["di_hj"].format(n=len(dv)), pad=8)
        ringkas["deviance"] = {"n": len(dv), "persen_besar": float((np.abs(dv) > 2).mean() * 100), "maks": float(np.abs(dv).max())}
    else:
        a.set_axis_off()
    a = ax[2]
    if lin:
        for j, mm in enumerate(lin):
            r = np.asarray(mm["res"].resid, float)
            z = np.sort((r - r.mean()) / r.std(ddof=1))
            q = norm.ppf((np.arange(1, len(z) + 1) - 0.5) / len(z))
            c = gaya.KATEGORI[j]
            a.scatter(q, z, s=14, color=c, alpha=0.8, lw=0)
            ringkas.setdefault("qq", []).append({"y": t["lin_yn"][mm["i"]], "n": len(z), "r_qq": float(np.corrcoef(q, z)[0, 1]),
                                                 "miring": float(skew(r))})
        a.plot([-2.8, 2.8], [-2.8, 2.8], color=gaya.SUMBU, lw=1)
        a.set_xlabel(t["di_qx"])
        a.set_ylabel(t["di_qy"])
        a.set_title(t["di_qj"], pad=8)
        if len(lin) > 1:
            for j, mm in enumerate(lin):
                a.scatter([], [], s=24, color=gaya.KATEGORI[j], label=t["lin_yn"][mm["i"]])
            a.legend(loc="upper left", fontsize=8.5, labelcolor=gaya.TINTA)
    else:
        a.set_axis_off()
    return fig, foot, ringkas


def semua(rt, form, bahasa, folder, catatan=None):
    """Gambar semua kurva ke folder (PNG) dan tulis kurva.json; kembalikan daftar path PNG. Grafik tanpa model dilewati."""
    folder, b = Path(folder), bahasa
    folder.mkdir(parents=True, exist_ok=True)
    try:
        hasil = _pasang(rt, form, b)
        lin = _linier(rt, b)
    except Exception as e:
        warnings.warn(f"regresi_kurva: model tidak tersedia ({type(e).__name__}: {e})")
        hasil, lin = [], []
    m = {r["kode"]: r for r in hasil if "res" in r and r["kode"] in ("1a", "1b")}
    kerja = {"kurva_logit": lambda: _logit(m, b, catatan), "roc_kalibrasi": lambda: _roc_kal(m, b, catatan),
             "kurva_ordinal": lambda: _ordinal(hasil, b, catatan), "kurva_multinomial": lambda: _multinomial(hasil, b, catatan),
             "kurva_poisson": lambda: _poisson(hasil, b, catatan), "linier": lambda: _linier_gambar(lin, b, catatan),
             "diagnostik": lambda: _diagnostik(m, hasil, lin, b, catatan)}
    paths, ringkas = [], {}
    for nama in NAMA:
        p = folder / f"{nama}.png"
        p.unlink(missing_ok=True)
        try:
            out = kerja[nama]()
        except Exception as e:
            warnings.warn(f"regresi_kurva: {nama} dilewati ({type(e).__name__}: {e})")
            out = None
        if out:
            paths.append(gaya.simpan(out[0], p, out[1]))
            ringkas[nama] = out[2]
    (folder / JSON).write_text(json.dumps(ringkas, ensure_ascii=False, indent=1, default=lambda o: o.item()), encoding="utf-8")
    return paths
