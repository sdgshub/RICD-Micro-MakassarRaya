"""Uji silang lanjutan: persen positif dengan CI Wilson, chi-kuadrat atau Fisher dengan koreksi BH, Cramer's V."""
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from openpyxl import load_workbook
from scipy.stats import chi2_contingency, fisher_exact, norm
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

from .analysis import _kode, bobot, persen_berbobot, tulis_excel
from .config import INDIKATOR_UTAMA, POSITIF, POTONG
from .form import TEKS, label_pilihan, label_tanya, urutan
from .gaya import GRID, KATEGORI, SEKUENSIAL, SUMBU, TINTA2, plt, simpan, tinta_di_atas

MIN_N = 10
FOREST = ("track", "kabupaten", "d_jenis_kelamin")
PENANDA = "osDP^v"

T = {
    "id": {
        "sheet": ["A_persen_kelompok", "B_uji_silang", "C_catatan"],
        "ind": "Indikator", "pot": "Variabel pemotong", "kel": "Kelompok", "n": "n", "pos": "Jumlah positif",
        "pct": "Persen positif (%)", "lo": "CI Wilson 95% bawah (%)", "hi": "CI Wilson 95% atas (%)",
        "stat": "Statistik chi-kuadrat", "df": "df", "p": "p (chi-kuadrat atau Fisher)", "p_bh": "p (BH)",
        "v": "Cramer's V", "kecil": "Sel dengan harapan < 5", "uji": "Uji", "catatan": "Catatan",
        "chi2": "Chi-kuadrat", "fisher": "Fisher eksak", "tak_uji": "tidak dapat diuji (satu kategori)",
        "sel_kecil": "{} sel dengan frekuensi harapan < 5", "pakai_fisher": "; dipakai Fisher eksak (tabel 2x2)",
        "isi_catatan": [
            "Positif = jawaban dalam POSITIF (default ya); penyebut = responden yang menjawab.",
            "CI Wilson 95% untuk proporsi positif per kelompok.",
            "Chi-kuadrat tanpa koreksi kontinuitas; Fisher eksak untuk tabel 2x2 bila ada sel dengan frekuensi harapan < 5.",
            "p (BH) = koreksi Benjamini-Hochberg atas seluruh uji pada sheet B. Cramer's V = kekuatan asosiasi (0 sampai 1).",
            "Data survei sampel tanpa pembobotan. Hasilnya asosiasi pada sampel, bukan sebab-akibat."],
        "x": "Persen jawaban positif", "legenda_forest": "Kelompok",
        "judul_forest": "Persen jawaban positif menurut {} dengan CI Wilson 95% (n = {} rumah tangga)",
        "cat_forest": "Titik = persen positif dari yang menjawab; garis = CI Wilson 95%. Kelompok dengan n < 10 pada suatu "
                      "indikator tidak ditampilkan. Sampel survei tanpa pembobotan; asosiasi, bukan sebab-akibat.",
        "judul_heat": "Kekuatan asosiasi (Cramer's V) indikator dengan variabel pemotong (n = {} rumah tangga)",
        "cat_heat": "* p (BH) < 0.05; ** p (BH) < 0.01. p dari chi-kuadrat (Fisher eksak untuk tabel 2x2 dengan frekuensi harapan < 5), "
                    "dikoreksi Benjamini-Hochberg atas seluruh uji. n/a = tidak dapat dihitung (satu kategori). Track dan grup "
                    "sampel ditentukan dari riwayat mobilitas, sehingga asosiasinya dengan indikator mobilitas sebagian dibentuk "
                    "oleh desain sampel. Sampel survei tanpa pembobotan; asosiasi, bukan sebab-akibat.",
        "pot_pendek": {"track": "Track sampel", "q_grup_sampel": "Grup sampel", "kabupaten": "Kabupaten/Kota",
                       "d_jenis_kelamin": "Jenis kelamin", "q_status_rt": "Status dalam RT"},
        "ind_pendek": {"q_pernah_terdampak": "Pernah terdampak kekeringan", "b_ganti_sumber_air": "Ganti sumber air",
                       "b_beli_air": "Membeli air", "b_pendapatan_rt": "Pendapatan lebih rendah",
                       "b_hasil_panen_hilang": "Panen hilang seperempat atau lebih", "b_layanan_terganggu": "Layanan terganggu",
                       "b_bantuan_cukup": "Bantuan cukup (besar atau penuh)", "c_ada_pergi": "Ada anggota pergi",
                       "c_pindah_6h": "Seluruh RT pernah pindah", "c_ingin_pindah": "Ingin pindah tapi tidak bisa",
                       "c_rencana_pindah": "Berencana pindah (12 bulan)"},
    },
    "en": {
        "sheet": ["A_pct_by_group", "B_cross_tests", "C_notes"],
        "ind": "Indicator", "pot": "Grouping variable", "kel": "Group", "n": "n", "pos": "Positive count",
        "pct": "Percent positive (%)", "lo": "Wilson 95% CI low (%)", "hi": "Wilson 95% CI high (%)",
        "stat": "Chi-square statistic", "df": "df", "p": "p (chi-square or Fisher)", "p_bh": "p (BH)",
        "v": "Cramer's V", "kecil": "Cells with expected < 5", "uji": "Test", "catatan": "Note",
        "chi2": "Chi-square", "fisher": "Fisher exact", "tak_uji": "cannot be tested (single category)",
        "sel_kecil": "{} cells with expected count < 5", "pakai_fisher": "; Fisher exact used (2x2 table)",
        "isi_catatan": [
            "Positive = answer in POSITIF (default yes); denominator = respondents who answered.",
            "Wilson 95% CI for the positive proportion in each group.",
            "Chi-square without continuity correction; Fisher exact for 2x2 tables when any expected count is < 5.",
            "p (BH) = Benjamini-Hochberg adjustment across all tests on sheet B. Cramer's V = strength of association (0 to 1).",
            "Unweighted survey sample data. Results are associations in the sample, not cause and effect."],
        "x": "Percent positive answers", "legenda_forest": "Group",
        "judul_forest": "Percent positive answers by {} with Wilson 95% CI (n = {} households)",
        "cat_forest": "Dot = percent positive among those who answered; whisker = Wilson 95% CI. Groups with n < 10 on an "
                      "indicator are not shown. Unweighted survey sample; association, not cause and effect.",
        "judul_heat": "Strength of association (Cramer's V) between indicators and grouping variables (n = {} households)",
        "cat_heat": "* p (BH) < 0.05; ** p (BH) < 0.01. p from chi-square (Fisher exact for 2x2 tables with expected counts < 5), "
                    "adjusted by Benjamini-Hochberg across all tests. n/a = cannot be computed (single category). Track and sample "
                    "group are defined by mobility history, so their association with mobility indicators is partly built into "
                    "the sample design. Unweighted survey sample; association, not cause and effect.",
        "pot_pendek": {"track": "Sample track", "q_grup_sampel": "Sample group", "kabupaten": "Regency/City",
                       "d_jenis_kelamin": "Gender", "q_status_rt": "Household status"},
        "ind_pendek": {"q_pernah_terdampak": "Affected by drought", "b_ganti_sumber_air": "Changed water source",
                       "b_beli_air": "Bought water", "b_pendapatan_rt": "Lower income",
                       "b_hasil_panen_hilang": "Lost a quarter or more of harvest", "b_layanan_terganggu": "Services disrupted",
                       "b_bantuan_cukup": "Aid enough (mostly or fully)", "c_ada_pergi": "Member left",
                       "c_pindah_6h": "Whole household moved", "c_ingin_pindah": "Wanted to move but could not",
                       "c_rencana_pindah": "Plans to move (12 months)"},
    },
}


def wilson(k, n):
    """CI Wilson 95% dalam persen untuk k positif dari n; (nan, nan) bila n = 0."""
    if n == 0:
        return float("nan"), float("nan")
    lo, hi = proportion_confint(k, n, alpha=0.05, method="wilson")
    return lo * 100, hi * 100


def _uji(t):
    """Chi-kuadrat tanpa koreksi kontinuitas (Fisher eksak untuk 2x2 bila ada harapan < 5) dan Cramer's V."""
    t = np.asarray(t)
    kosong = {"chi2": np.nan, "df": np.nan, "p": np.nan, "v": np.nan, "kecil": 0, "uji": ""}
    if min(t.shape) < 2 or (t.sum(axis=0) == 0).any() or (t.sum(axis=1) == 0).any():
        return kosong
    chi2, p, df, harap = chi2_contingency(t, correction=False)
    kecil, uji = int((harap < 5).sum()), "chi2"
    if kecil and t.shape == (2, 2):
        p, uji = fisher_exact(t)[1], "fisher"
    return {"chi2": chi2, "df": df, "p": p, "v": float(np.sqrt(chi2 / (t.sum() * (min(t.shape) - 1)))),
            "kecil": kecil, "uji": uji}


def cramer_v(tabel):
    """Cramer's V dari tabel kontingensi; nan bila kurang dari 2x2."""
    return _uji(tabel)["v"]


def _biner(rt, q):
    """1 bila jawaban termasuk POSITIF (default ya), 0 bila lain, NaN bila tidak menjawab."""
    return _kode(rt[q]).isin(POSITIF.get(q, {"ya"})).astype(float).reindex(rt.index)


def _urut(form, g, kode):
    dasar = urutan(form, g) if g in form["tanya"] else []
    return [c for c in dasar if c in kode] + sorted(set(kode) - set(dasar))


def _hitung(rt, form, qs):
    """(a, b): a = persen positif berbobot dan CI Wilson (n efektif Kish) per indikator x kelompok, n dan k mentah;
    b = uji tanpa bobot per indikator x pemotong, p BH atas semua."""
    a, b = [], []
    for q in qs:
        y = _biner(rt, q)
        for g in POTONG:
            if g not in rt.columns or g == q:
                continue
            d = pd.DataFrame({"y": y, "g": _kode(rt[g]), "w": bobot(rt)}).dropna()
            if d.empty:
                continue
            lv = _urut(form, g, set(d["g"]))
            for c in lv:
                dc = d[d["g"] == c]
                a.append({"q": q, "g": g, "level": c, "n": len(dc), "k": int(dc["y"].sum()),
                          **dict(zip(("pct", "lo", "hi"), persen_berbobot(dc["y"] == 1, dc["w"], norm.ppf(0.975))))})
            tab = pd.crosstab(d["g"], d["y"]).reindex(index=lv, columns=[0.0, 1.0], fill_value=0)
            b.append({"q": q, "g": g, "n": len(d), **_uji(tab.to_numpy())})
    a, b = pd.DataFrame(a), pd.DataFrame(b)
    if not b.empty:
        b["p_bh"] = np.nan
        ok = b["p"].notna()
        if ok.any():
            b.loc[ok, "p_bh"] = multipletests(b.loc[ok, "p"], method="fdr_bh")[1]
    return a, b


def _lv(form, g, c, bahasa):
    return f"{TEKS[bahasa]['track']} {c}" if g == "track" else label_pilihan(form, g, c, bahasa)


def _ind(form, q, bahasa):
    return T[bahasa]["ind_pendek"].get(q) or textwrap.shorten(label_tanya(form, q, bahasa), 40, placeholder="...")


def _excel(a, b, form, bahasa, path):
    t = T[bahasa]
    ind = a["q"].map(lambda q: label_tanya(form, q, bahasa))
    pot = lambda g: label_tanya(form, g, bahasa) if g in form["tanya"] else TEKS[bahasa].get(g, g)  # noqa: E731
    tabel_a = pd.DataFrame({t["ind"]: ind, t["pot"]: a["g"].map(pot),
                            t["kel"]: [_lv(form, g, c, bahasa) for g, c in zip(a["g"], a["level"])], t["n"]: a["n"],
                            t["pos"]: a["k"], t["pct"]: a["pct"], t["lo"]: a["lo"], t["hi"]: a["hi"]})

    def catatan(r):
        if not r.uji:
            return t["tak_uji"]
        return (t["sel_kecil"].format(r.kecil) + (t["pakai_fisher"] if r.uji == "fisher" else "")) if r.kecil else ""

    tabel_b = pd.DataFrame({t["ind"]: b["q"].map(lambda q: label_tanya(form, q, bahasa)), t["pot"]: b["g"].map(pot),
                            t["n"]: b["n"], t["stat"]: b["chi2"], t["df"]: b["df"], t["p"]: b["p"], t["p_bh"]: b["p_bh"],
                            t["v"]: b["v"], t["kecil"]: b["kecil"], t["uji"]: b["uji"].map(lambda u: t.get(u, "")),
                            t["catatan"]: [catatan(r) for r in b.itertuples()]})
    sheet = dict(zip(t["sheet"], [tabel_a, tabel_b, pd.DataFrame({t["catatan"]: t["isi_catatan"]})]))
    tulis_excel(sheet, path)
    wb = load_workbook(path)  # tulis_excel membulatkan tampilan ke 1 desimal; V perlu 3
    for ws in wb:
        for c in ws[1]:
            if c.value == t["v"]:
                for kol in ws.iter_cols(min_col=c.column, max_col=c.column, min_row=2):
                    for sel in kol:
                        sel.number_format = "0.000"
    wb.save(path)
    return Path(path)


def _kanvas(lebar, tinggi, judul, catatan, contoh):
    """Figur satu sumbu: judul kiri atas, ruang di dasar untuk catatan terbungkus. Kembalikan (fig, ax, teks catatan)."""
    baris = textwrap.wrap(catatan, int(lebar * 15)) + ([contoh] if contoh else [])
    bawah = 0.16 * len(baris) + 0.1
    fig, ax = plt.subplots(figsize=(lebar, tinggi + bawah), layout="constrained")
    fig.get_layout_engine().set(rect=(0, bawah / (tinggi + bawah), 1, tinggi / (tinggi + bawah)))
    fig.suptitle("\n".join(textwrap.wrap(judul, int(lebar * 11))), x=0.01, ha="left", fontsize=11, fontweight="bold")
    return fig, ax, "\n".join(baris)


def _forest(a, g, qs, form, bahasa, folder, contoh):
    t = T[bahasa]
    sub = a[a["g"] == g]
    d = sub[sub["n"] >= MIN_N]
    if d.empty:
        return None
    lv = _urut(form, g, set(d["level"]))
    k = len(lv)
    judul = t["judul_forest"].format(t["pot_pendek"][g].lower(), int(sub.groupby("q")["n"].sum().max()))
    tinggi_baris = max(0.55, 0.19 * k + 0.2)
    fig, ax, foot = _kanvas(9, 1.1 + tinggi_baris * len(qs), judul, t["cat_forest"], contoh)
    n_q = sub.groupby("q")["n"].sum()
    ax.set_yticks(range(len(qs)), [f"{_ind(form, q, bahasa)} (n = {int(n_q.get(q, 0))})" for q in qs])
    ax.set_ylim(len(qs) - 0.5, -0.5)
    for i in range(1, len(qs), 2):
        ax.axhspan(i - 0.5, i + 0.5, color=GRID, alpha=0.45, lw=0)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    langkah = 0.7 / k
    for j, c in enumerate(lv):
        s = d[d["level"] == c].set_index("q").reindex(qs).dropna(subset=["pct"])
        y = np.array([qs.index(q) + (j - (k - 1) / 2) * langkah for q in s.index])
        ax.hlines(y, s["lo"], s["hi"], color=KATEGORI[j], lw=1.6, zorder=2)
        ax.plot(s["pct"], y, PENANDA[j], color=KATEGORI[j], ms=6, mec="white", mew=0.8, ls="", zorder=3, clip_on=False,
                label=_lv(form, g, c, bahasa))
        for yy, (_, r) in zip(y, s.iterrows()):  # label angka di luar whisker, sisi yang muat
            kanan = r["hi"] <= 88
            ax.text(r["hi"] + 1.5 if kanan else r["lo"] - 1.5, yy, f"{r['pct']:.0f}%", ha="left" if kanan else "right",
                    va="center", fontsize=8, color=TINTA2)
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_xlabel(t["x"])
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=k, title=t["pot_pendek"][g], alignment="left")
    return simpan(fig, folder / f"forest_{g}.png", foot)


def _heatmap(b, qs, rt_n, form, bahasa, folder, contoh):
    t = T[bahasa]
    kolom = [g for g in POTONG if g in set(b["g"])]
    v = b.pivot(index="q", columns="g", values="v").reindex(index=qs, columns=kolom)
    if v.isna().all().all():
        return None
    p = b.pivot(index="q", columns="g", values="p_bh").reindex(index=qs, columns=kolom)
    n_q = b.groupby("q")["n"].max()
    vmax = float(np.nanmax(v.to_numpy())) or 1.0
    fig, ax, foot = _kanvas(3.6 + 1.25 * len(kolom), 0.9 + 0.42 * len(qs), t["judul_heat"].format(rt_n), t["cat_heat"], contoh)
    im = ax.pcolormesh(np.ma.masked_invalid(v.to_numpy()), cmap=SEKUENSIAL, vmin=0, vmax=vmax, edgecolors="white", linewidth=1.5)
    ax.set_xlim(0, len(kolom))
    ax.set_ylim(len(qs), 0)
    ax.set_xticks(np.arange(len(kolom)) + 0.5, ["\n".join(textwrap.wrap(t["pot_pendek"][g], 14)) for g in kolom])
    ax.set_yticks(np.arange(len(qs)) + 0.5, [f"{_ind(form, q, bahasa)} (n = {int(n_q.get(q, 0))})" for q in qs])
    ax.xaxis.tick_top()
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for i, q in enumerate(qs):
        for j, g in enumerate(kolom):
            x = v.iloc[i, j]
            if np.isnan(x):
                ax.text(j + 0.5, i + 0.5, "n/a", ha="center", va="center", fontsize=9, color=SUMBU)
                continue
            pb = p.iloc[i, j]
            bintang = "**" if pb < 0.01 else "*" if pb < 0.05 else ""
            ax.text(j + 0.5, i + 0.5, f"{x:.2f}{bintang}", ha="center", va="center", fontsize=9,
                    color=tinta_di_atas(SEKUENSIAL(x / vmax)))
    cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cb.set_label("Cramer's V")
    cb.outline.set_visible(False)
    return simpan(fig, folder / "asosiasi.png", foot)


def semua(rt, form, bahasa, folder, catatan=None):
    """uji_silang.xlsx, forest_<potong>.png (track, kabupaten, d_jenis_kelamin), asosiasi.png; daftar path. Kosong bila tanpa data."""
    folder = Path(folder)
    qs = [q for q in INDIKATOR_UTAMA if q in rt.columns and rt[q].notna().any()]
    a, b = _hitung(rt, form, qs)
    if a.empty:
        return []
    paths = [_excel(a, b, form, bahasa, folder / "uji_silang.xlsx")]
    paths += [p for g in FOREST if g in set(a["g"]) and (p := _forest(a, g, qs, form, bahasa, folder, catatan))]
    if (p := _heatmap(b, qs, len(rt), form, bahasa, folder, catatan)):
        paths.append(p)
    return paths
