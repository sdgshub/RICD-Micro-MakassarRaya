"""Narasi berbasis data untuk bagian "Analisis lanjutan: pola multivariat" di ricd/buku.py (grafik di ricd/grafik_maju.py).

Setiap fungsi menerima D (buku.muat) dan mengembalikan interpretasi Markdown. Angka dihitung saat dijalankan dan kalimat
bercabang menurut nilainya. Data kosong menghasilkan catatan singkat, bukan galat. Tanpa nama responden atau kutipan.
"""
import textwrap

import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu
from statsmodels.stats.multitest import multipletests

from . import grafik_maju as gm
from .config import POSITIF
from .form import label_pilihan, label_tanya, urutan
from .lanjutan_grafik import _adaptasi, _satuan
from .narasi_survei import _aman, _n, _p, _sig
from .silang_lanjut import _uji
from .sintesis import KECIL, MIN_DESA, MIN_N, _ind, strategi_utama

M = "05_lanjutan/maju/"
RENDAH = 1000  # biaya air bulanan di bawah ini (Rp) dicurigai salah satuan
ARTI_KIRI = {"b_pendapatan_rt": "melaporkan pendapatan lebih rendah", "b_hasil_panen_hilang": "kehilangan sebagian hasil panen",
             "b_bantuan_cukup": "menyatakan bantuan tidak cukup sama sekali"}
ARTI_KANAN = {"b_bantuan_cukup": "menyatakan bantuan cukup sebagian besar atau sepenuhnya"}


def _dan(x):
    x = list(x)
    return x[0] if len(x) == 1 else ", ".join(x[:-1]) + " dan " + x[-1]


def _i(D, q):
    """Nama indikator dalam tanda kutip, huruf kecil, supaya terbaca di tengah kalimat."""
    return f'"{_ind(D.form, q, "id").lower()}"'


def _kel(nama, n):
    return f"{nama} ({_n(n)})"


def _rp(v):
    return f"Rp {v:,.0f}".replace(",", ".")


def _bh(p):
    """p BH (Benjamini-Hochberg) untuk deret p; NaN tetap NaN."""
    p = pd.Series(p, dtype=float)
    ok = p.notna()
    if ok.any():
        p[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return p


def _uji_ind(rt, kunci, qs, urut):
    """p BH tiap indikator: uji pada tabel kelompok x (positif, bukan positif) di antara yang menjawab."""
    p = {}
    for q in qs:
        s = rt[q].dropna()
        tab = pd.crosstab(kunci[s.index], s.isin(POSITIF.get(q, {"ya"}))).reindex(index=urut, columns=[True, False], fill_value=0)
        p[q] = _uji(tab.to_numpy())["p"]
    return _bh(pd.Series(p, dtype=float))


def _bagian_uji(D, bh, nama="indikator"):
    """Kalimat ringkas hasil uji BH atas sekumpulan indikator."""
    ok = bh.dropna()
    sig = [_i(D, q) for q in ok.index[ok < 0.05]]
    if not len(ok):
        return "Uji antarkelompok tidak dapat dihitung pada data ini."
    if sig:
        return f"Setelah koreksi BH, {len(sig)} dari {len(ok)} {nama} berbeda signifikan ({_dan(sig)}); sisanya tidak signifikan."
    return f"Tidak ada {nama} yang berbeda signifikan setelah koreksi BH (p BH terkecil {ok.min():.3f})."


def _eta(x, g):
    """Porsi ragam x yang dijelaskan kelompok g (eta kuadrat)."""
    return sum((g == k).sum() * (x[g == k].mean() - x.mean()) ** 2 for k in np.unique(g)) / ((x - x.mean()) ** 2).sum()


def _profil(D, kolom, urut, nama):
    rt = D.rt
    h = gm.indikator(rt, rt[kolom], urut) if urut else None
    if h is None:
        return None
    p, _ = h
    ns = rt[kolom].value_counts()
    rata = p.mean().sort_values()
    d = rata.iloc[-1] - rata.iloc[0]
    sel = (p.max(axis=1) - p.min(axis=1)).sort_values(ascending=False)
    q = sel.index[0]
    t = [f"Radar menampilkan {len(p)} indikator utama untuk {_dan(_kel(nama(g), ns[g]) for g in urut)}."]
    t.append(f"Rata-rata persen positif hampir sama di semua kelompok (selisih {d:.0f} poin), jadi bentuk poligon mirip." if d < 5 else
             f"Rata-rata persen positif pada {len(p)} indikator tertinggi di {nama(rata.index[-1])} ({rata.iloc[-1]:.0f}%) dan terendah di "
             f"{nama(rata.index[0])} ({rata.iloc[0]:.0f}%), selisih {d:.0f} poin.")
    t.append(f"Selisih terbesar ada pada indikator {_i(D, q)}: {nama(p.loc[q].idxmax())} {p.loc[q].max():.0f}% dan "
             f"{nama(p.loc[q].idxmin())} {p.loc[q].min():.0f}%.")
    t.append(_bagian_uji(D, _uji_ind(rt, rt[kolom], list(p.index), urut)))
    t.append("Persen dihitung dari responden yang menjawab tiap indikator; indikator yang tidak terjawab di semua kelompok atau hampir nol tidak ditampilkan.")
    return t


@_aman
def radar_kabupaten(D):
    urut = gm._kab(D.rt)[0]
    t = _profil(D, "kabupaten", urut, str)
    return t and " ".join(t)


@_aman
def radar_track(D):
    urut = [x for x in ("A", "B") if "track" in D.rt and (D.rt["track"] == x).any()]
    t = _profil(D, "track", urut, lambda x: f"Track {x}")
    if t is None:
        return None
    return " ".join([*t, "Track A dipilih dari rumah tangga yang pernah pindah atau punya anggota pergi, jadi selisih pada indikator mobilitas "
                     "mengikuti desain sampel."])


@_aman
def radar_adaptasi(D):
    h = gm.adaptasi_kabupaten_data(D.rt, D.form)
    if h is None:
        return None
    p, ns = h
    y = _adaptasi(D.rt, D.form)
    kab = D.rt.loc[y.index, "kabupaten"]
    utama = strategi_utama(D.rt.loc[y.index])
    pangsa = {g: utama[(kab == g) & (utama != "tidak")].value_counts(normalize=True) * 100 for g in p.columns}
    pangsa = {g: v for g, v in pangsa.items() if len(v)}
    kelompok = {g: v.index[0] for g, v in pangsa.items()}
    top = y.mean().idxmax()
    nama = textwrap.shorten(label_tanya(D.form, top, "id").rstrip(".").lower(), 70, placeholder="...")
    t = [f"Radar memuat {len(p)} praktik adaptasi yang paling sering dipakai oleh {int(ns.sum())} rumah tangga terdampak yang menjawab: "
         f"{_dan(_kel(g, ns[g]) for g in p.columns)}.",
         f"Praktik terbanyak di seluruh sampel adalah {nama} ({y[top].mean() * 100:.0f}% dari {int(y[top].notna().sum())} yang menjawab)."]
    if not kelompok:
        pass
    elif len(set(kelompok.values())) == 1:
        t.append(f"Kelompok strategi utama (air, pangan, atau pendapatan) sama di semua wilayah: {next(iter(kelompok.values()))}.")
    else:
        t.append("Kelompok strategi utama (praktik terbanyak per rumah tangga) berbeda antarwilayah: "
                 + _dan(f"{kelompok[g]} di {g} ({pangsa[g].iloc[0]:.0f}%)" for g in kelompok) + ".")
    sel = (p.max(axis=1) - p.min(axis=1)).idxmax()
    t.append(f"Selisih antarwilayah terbesar ada pada praktik \"{textwrap.shorten(label_tanya(D.form, sel, 'id').rstrip('.').lower(), 60, placeholder='...')}\": "
             f"{p.loc[sel].idxmax()} {p.loc[sel].max():.0f}% dan {p.loc[sel].idxmin()} {p.loc[sel].min():.0f}%; selisih ini belum diuji.")
    return " ".join(t)


@_aman
def pca_desa(D):
    h = gm.matriks_desa(D.rt)
    if h is None:
        return None
    X, n, kab = h
    skor, muat, v = gm.pca(X.to_numpy())
    top = lambda i: [(X.columns[j], muat[j, i]) for j in np.argsort(-np.abs(muat[:, i]))[:2]]  # noqa: E731
    eta = [_eta(skor[:, i], kab.to_numpy()) for i in (0, 1)]
    kosong, kecil = int(X.isna().sum().sum()), int((n < KECIL).sum())
    t = [f"PCA memakai {len(X)} desa dengan paling sedikit {MIN_DESA} responden ({int(n.sum())} responden) dan {X.shape[1]} indikator. "
         f"Dua komponen pertama menjelaskan {v[0] + v[1]:.0f}% ragam (PC1 {v[0]:.0f}%, PC2 {v[1]:.0f}%)."]
    t.append("Ringkasan dua dimensi ini cukup mewakili pola antardesa." if v[0] + v[1] >= 60 else
             "Sebagian ragam masih ada di komponen lain, jadi posisi desa pada grafik hanya gambaran kasar.")
    for i in (0, 1):
        a, b = top(i)
        t.append(f"PC{i + 1} paling terkait dengan {_i(D, a[0])} (muatan {a[1]:+.2f}) dan {_i(D, b[0])} ({b[1]:+.2f}).")
    e = max(eta)
    t.append(f"Desa dari wilayah yang sama cenderung berdekatan: wilayah menjelaskan {e * 100:.0f}% ragam skor PC{eta.index(e) + 1}." if e >= 0.5 else
             f"Desa dari wilayah berbeda bercampur: wilayah menjelaskan paling banyak {e * 100:.0f}% ragam skor satu komponen.")
    t.append(f"{kosong} nilai desa x indikator kosong (jawaban kurang dari {gm.MIN_PCA}) dan diisi rata-rata kolom." if kosong else "Semua nilai desa x indikator terisi.")
    t.append(f"{kecil} desa bernilai n kecil dan digambar sebagai lingkaran kosong." if kecil else f"Semua desa punya n paling sedikit {KECIL}.")
    return " ".join(t)


@_aman
def mca(D):
    h = gm.data_mca(D.rt)
    if h is None:
        return None
    Z, S = h
    kol, _, ine, sup = gm.mca(Z.to_numpy(), S.to_numpy())
    q, J = Z.shape[1] // 2, Z.shape[1]
    lam = (J / q - 1) * ine[0] / 100
    ctr = Z.sum().to_numpy() / Z.to_numpy().sum() * kol[:, 0] ** 2 / lam
    nama = [f"{_i(D, a)}: {'ya' if b else 'tidak'}" for a, b in Z.columns]
    plus, minus = [i for i in np.argsort(-ctr) if kol[i, 0] > 0][:2], [i for i in np.argsort(-ctr) if kol[i, 0] < 0][:2]
    pop = int((D.rt["q_pernah_terdampak"] == "ya").sum())
    asal = f" ({pop} rumah tangga terdampak)" if pop > len(Z) else ""
    t = [f"MCA memakai {q} indikator biner (positif atau tidak) dari {len(Z)} rumah tangga terdampak yang menjawab semua indikator{asal}. "
         f"Dua dimensi pertama memuat {ine[0] + ine[1]:.0f}% inersia (dimensi 1 {ine[0]:.0f}%, dimensi 2 {ine[1]:.0f}%)."]
    t.append("Inersia mentah MCA cenderung kecil, jadi pola dibaca sebagai petunjuk." if ine[0] + ine[1] < 50 else
             "Dua dimensi ini memuat lebih dari separuh inersia.")
    if plus and minus:
        t.append(f"Dimensi 1 memisahkan {_dan(nama[i] for i in plus)} di satu sisi dari {_dan(nama[i] for i in minus)} di sisi lain; "
                 "kategori yang berdekatan cenderung muncul pada rumah tangga yang sama.")
    ujung = np.abs(sup[:, :2]).max(axis=1)
    lab = [b if a == "kabupaten" else f"Track {b}" for a, b in S.columns]
    t.append("Titik wilayah dan track dekat pusat (jarak terjauh " f"{ujung.max():.2f}), jadi keduanya bukan pembeda utama pola jawaban." if ujung.max() < 0.3 else
             f"Titik {lab[int(ujung.argmax())]} paling jauh dari pusat ({ujung.max():.2f}), jadi pola jawaban sedikit berbeda menurut kelompok itu.")
    t.append("Indikator dengan jawaban kurang dari 90% atau kategori kurang dari 5 rumah tangga tidak diikutkan.")
    return " ".join(t)


@_aman
def mosaik(D):
    h = gm.tabel_mosaik(D.rt)
    if h is None:
        return None
    tab, res, harap, p = h
    N = int(tab.to_numpy().sum())
    i, j = np.unravel_index(np.abs(res).argmax(), res.shape)
    nama = gm._T["id"]["tipe"][tab.columns[j]].lower()
    ns = tab.sum(axis=1)
    kecil = int((harap < 5).sum())
    t = [f"Mosaik memuat {N} rumah tangga menurut wilayah ({_dan(_kel(g, ns[g]) for g in tab.index)}) dan tipe mobilitas.",
         f"Uji chi-kuadrat: {_p(p)}, {_sig(p)}; Cramer V = {np.sqrt(((tab.to_numpy() - harap) ** 2 / harap).sum() / (N * (min(tab.shape) - 1))):.2f}.",
         f"Sel dengan residu baku terbesar: {nama} di {tab.index[i]} ({res[i, j]:+.1f}), yaitu {tab.iat[i, j] / ns.iloc[i] * 100:.0f}% dari wilayah itu "
         f"({tab.iat[i, j]} rumah tangga) dibanding {harap[i, j] / ns.iloc[i] * 100:.0f}% bila tipe mobilitas tidak berkaitan dengan wilayah."]
    t.append(f"{kecil} dari {res.size} sel punya frekuensi harapan di bawah 5 (diarsir), jadi sel itu dibaca hati-hati." if kecil else
             "Semua sel punya frekuensi harapan paling sedikit 5.")
    t.append("Tipe ditentukan menurut urutan: seluruh rumah tangga pernah pindah, ada anggota pergi, ingin pindah, lalu tidak ada mobilitas.")
    return " ".join(t)


@_aman
def likert_divergen(D):
    rt, (urut, _, _) = D.rt, gm._kab(D.rt)
    t, ps = [], {}
    for q, (netral, arah) in gm.LIKERT.items():
        if q not in rt or not urut:
            continue
        kiri, _, kanan = gm.sisi_likert(urutan(D.form, q), netral, arah)
        n = {g: int(rt.loc[rt["kabupaten"] == g, q].notna().sum()) for g in urut}
        grup = [g for g in urut if n[g] >= gm.MIN_SEL]
        if len(grup) < 2:
            continue
        pk = pd.Series({g: rt.loc[(rt["kabupaten"] == g) & rt[q].notna(), q].isin(kiri).mean() * 100 for g in grup})
        a = rt[rt[q].notna() & rt["kabupaten"].isin(grup)]
        tab = pd.crosstab(a["kabupaten"], a[q].isin(kiri)).reindex(columns=[True, False], fill_value=0)
        ps[q] = _uji(tab.to_numpy())["p"]
        s = (f"Rumah tangga yang {ARTI_KIRI[q]}: {_dan(f'{pk[g]:.0f}% di {_kel(g, n[g])}' for g in grup)}.")
        if q in ARTI_KANAN:
            pr = pd.Series({g: rt.loc[(rt["kabupaten"] == g) & rt[q].notna(), q].isin(kanan).mean() * 100 for g in grup})
            s += f" Yang {ARTI_KANAN[q]}: {_dan(f'{pr[g]:.0f}% di {g}' for g in grup)}."
        t.append(s)
    if not t:
        return None
    bh = _bh(pd.Series(ps))
    sig = [_i(D, q) for q in bh.index[bh < 0.05]]
    t.append(f"Setelah koreksi BH, selisih antarwilayah signifikan untuk {_dan(sig)}." if sig else
             f"Selisih antarwilayah tidak signifikan setelah koreksi BH pada {len(bh)} pertanyaan (p BH terkecil {bh.min():.3f}).")
    t.append("Hanya rumah tangga yang menjawab tiap pertanyaan dihitung; pertanyaan tentang dampak dan bantuan tidak diajukan kepada semua responden.")
    return " ".join(t)


@_aman
def ridgeline(D):
    rt, (urut, _, _) = D.rt, gm._kab(D.rt)
    kol = {"d_usia": "usia", "d_lama_tinggal": "lama tinggal di desa"}
    if not urut or not all(c in rt for c in kol):
        return None
    t, ps = [], {}
    for c, nm in kol.items():
        d = {g: rt.loc[rt["kabupaten"] == g, c].dropna() for g in urut}
        d = {g: v for g, v in d.items() if len(v) >= gm.MIN_SEL}
        if len(d) < 2:
            return None
        ps[c] = kruskal(*d.values())[1]
        t.append(f"Median {nm}: {_dan(f'{v.median():.0f} tahun di {_kel(g, len(v))}' for g, v in d.items())}.")
    bh = _bh(pd.Series(ps))
    t.append(" ".join(f"Beda {kol[c]} antarwilayah (Kruskal-Wallis): {_p(bh[c])}, {_sig(bh[c])}." for c in kol))
    u, l = rt["d_usia"].dropna(), rt["d_lama_tinggal"].dropna()
    t.append(f"Usia responden berkisar {u.min():.0f} sampai {u.max():.0f} tahun; {(l < 5).mean() * 100:.0f}% dari {len(l)} responden tinggal kurang dari 5 tahun di desa.")
    return " ".join(t)


@_aman
def violin(D):
    rt = D.rt
    if "b_biaya_air" not in rt or "track" not in rt or "kabupaten" not in rt:
        return None
    b = rt["b_biaya_air"].dropna()
    ada = b[b > 0]
    if len(ada) < MIN_N:
        return None
    ns = rt.assign(b=rt["b_biaya_air"].where(rt["b_biaya_air"] > 0)).dropna(subset=["b"])
    med = ns.groupby(["kabupaten", "track"])["b"].agg(["median", "size"])
    kab = [v["b"].to_numpy() for _, v in ns.groupby("kabupaten") if len(v) >= gm.MIN_SEL]
    trk = [v["b"].to_numpy() for _, v in ns.groupby("track") if len(v) >= gm.MIN_SEL]
    ps = {"wilayah": kruskal(*kab)[1] if len(kab) > 1 else np.nan, "track": mannwhitneyu(*trk)[1] if len(trk) == 2 else np.nan}
    bh = _bh(pd.Series(ps))
    rendah = ada[ada < RENDAH]
    q1, q3 = ada.quantile([0.25, 0.75])
    t = [f"Biaya air bulanan terisi pada {len(b)} rumah tangga, {len(b) - len(ada)} di antaranya nol dan tidak digambar; {len(ada)} nilai di atas nol dihitung "
         f"(median {_rp(ada.median())}, rentang antarkuartil {_rp(q1)} sampai {_rp(q3)}).",
         "Median per kelompok: " + _dan(f"{k[0]} track {k[1]} {_rp(r['median'])} ({_n(r['size'])})" for k, r in med.iterrows()) + ".",
         f"Biaya tertinggi {_rp(ada.max())}, {ada.max() / ada.median():.0f} kali median; sebaran miring ke kanan sehingga skala log dipakai."
         if ada.max() > 5 * ada.median() else f"Biaya tertinggi {_rp(ada.max())}."]
    t.append(" ".join(f"Beda biaya menurut {k}: {_p(bh[k])}, {_sig(bh[k])}." for k in bh.index if pd.notna(bh[k])) or "Uji beda kelompok tidak dapat dihitung.")
    if len(rendah):
        t.append(f"{len(rendah)} nilai di bawah {_rp(RENDAH)} (terendah {_rp(rendah.min())}) kemungkinan salah satuan atau salah ketik; periksa data mentah sebelum dipakai.")
    t.append(f"{len(rt) - len(b)} responden lain tidak menjawab atau tidak ditanya menurut alur kuesioner.")
    return " ".join(t)


@_aman
def paralel_desa(D):
    h = gm.matriks_desa(D.rt)
    if h is None:
        return None
    X, n, kab = h
    rata = X.mean(axis=1).sort_values()
    lebar = (X.max() - X.min()).sort_values(ascending=False)
    q = lebar.index[0]
    t = [f"Koordinat paralel menampilkan {len(X)} desa pada {X.shape[1]} indikator; tiap desa punya {int(n.min())} sampai {int(n.max())} responden.",
         f"Desa dengan rata-rata persen positif tertinggi: {_dan(f'{d} ({rata[d]:.0f}%)' for d in rata.index[::-1][:2])}; terendah: {_dan(f'{d} ({rata[d]:.0f}%)' for d in rata.index[:2])}.",
         f"Rentang antardesa terlebar ada pada indikator {_i(D, q)}: {X[q].min():.0f}% di {X[q].idxmin()} sampai {X[q].max():.0f}% di {X[q].idxmax()}."]
    antar = X.groupby(kab).mean().mean(axis=1)
    dalam = X.sub(X.groupby(kab).transform("mean")).abs().mean().mean()
    t.append(f"Desa dalam satu wilayah selisih rata-rata {dalam:.0f} poin dari rata-rata wilayahnya, sedangkan rata-rata wilayah sendiri "
             f"berselisih {antar.max() - antar.min():.0f} poin; " + ("jadi variasi antardesa sama besar atau lebih besar daripada variasi antarwilayah." if dalam >= antar.max() - antar.min() else
                                                                    "jadi wilayah lebih banyak membedakan daripada desa."))
    if (n < KECIL).any():
        t.append(f"{int((n < KECIL).sum())} desa bernilai n kecil (garis putus).")
    if X.isna().any().any():
        t.append(f"{int(X.isna().sum().sum())} nilai desa x indikator kosong (jawaban kurang dari {gm.MIN_PCA}) dan garisnya terputus di indikator itu.")
    return " ".join(t)


@_aman
def slope_track(D):
    h = gm.data_slope(D.rt)
    if h is None:
        return None
    p, _ = h
    rt = D.rt
    sel = (p["A"] - p["B"]).sort_values(key=abs, ascending=False)
    bh = _uji_ind(rt, rt["track"], list(p.index), ["A", "B"])
    sig = bh[bh < 0.05].index
    q = sel.index[0]
    tr = rt["track"].value_counts()
    t = [f"Grafik membandingkan {len(p)} indikator antara Track A ({_n(tr['A'])}) dan Track B ({_n(tr['B'])}).",
         f"Selisih terbesar ada pada indikator {_i(D, q)}: Track A {p.loc[q, 'A']:.0f}% dan Track B {p.loc[q, 'B']:.0f}% ({abs(sel[q]):.0f} poin).",
         f"{int((sel.abs() < 2).sum())} indikator berselisih kurang dari 2 poin."]
    t.append(f"Setelah koreksi BH, {len(sig)} dari {bh.notna().sum()} indikator berbeda signifikan: "
             + _dan(f"{_i(D, i)} (Track {'A' if sel[i] > 0 else 'B'} lebih tinggi)" for i in sig) + "." if len(sig) else
             f"Tidak ada indikator yang berbeda signifikan setelah koreksi BH (p BH terkecil {bh.min():.3f}).")
    hilang = [i for i in gm.INDIKATOR_UTAMA if i in rt and i not in p.index]
    t.append("Track A dipilih dari rumah tangga yang pernah pindah atau punya anggota pergi, jadi selisih pada indikator mobilitas mengikuti desain sampel."
             + (f" {len(hilang)} indikator tidak ditampilkan (hanya ditanyakan pada satu track atau tidak terjawab)." if hilang else ""))
    return " ".join(t)


def _ci_gini(v, b=1000):
    g = np.random.default_rng(0)
    return np.nanpercentile([gm.gini(g.choice(v, len(v))) for _ in range(b)], [2.5, 97.5])


@_aman
def lorenz_air(D):
    rt = D.rt
    if "b_biaya_air" not in rt or "kabupaten" not in rt:
        return None
    d = {g: rt.loc[rt["kabupaten"] == g, "b_biaya_air"].dropna().to_numpy(float) for g in gm._kab(rt)[0]}
    d = {g: v for g, v in d.items() if len(v) >= gm.MIN_SEL and v.sum() > 0}
    if len(d) < 2:
        return None
    semua = np.concatenate(list(d.values()))
    g = {k: gm.gini(v) for k, v in d.items()}
    tinggi, rendah = max(g, key=g.get), min(g, key=g.get)
    atas = np.sort(semua)[::-1][:int(np.ceil(0.2 * len(semua)))].sum() / semua.sum() * 100
    kecil = (semua < RENDAH).sum()
    t = [f"Kurva Lorenz dihitung dari {len(semua)} rumah tangga yang melaporkan biaya air bulanan, bukan seluruh responden.",
         "Gini per wilayah: " + _dan(f"{k} {g[k]:.2f} (CI bootstrap 95% {_ci_gini(v)[0]:.2f} sampai {_ci_gini(v)[1]:.2f}, {_n(len(v))})" for k, v in d.items()) + ".",
         f"Pengeluaran paling merata di {rendah} dan paling timpang di {tinggi}."
         if g[tinggi] - g[rendah] >= 0.05 else "Gini hampir sama di semua wilayah.",
         ("Gini di atas 0.5 menandakan pengeluaran sangat timpang antarrumah tangga" if g[tinggi] >= 0.5 else
          "Gini antara 0.3 dan 0.5 menandakan ketimpangan sedang" if g[tinggi] >= 0.3 else "Gini di bawah 0.3 menandakan pengeluaran relatif merata")
         + f"; 20% rumah tangga dengan biaya tertinggi menanggung {atas:.0f}% total biaya air yang dilaporkan."]
    if kecil:
        t.append(f"{kecil} nilai di bawah {_rp(RENDAH)} ikut dihitung; bila itu salah satuan, Gini berubah.")
    return " ".join(t)


@_aman
def treemap_tema(D):
    s = D.segmen
    if s is None or not {"tema", "kode", "sesi"} <= set(s.columns):
        return None
    d = s.dropna(subset=["tema", "kode"])
    if len(d) < MIN_N:
        return None
    tema, kode = d["tema"].value_counts(), d["kode"].value_counts()
    top3 = tema.head(3)
    t = [f"Treemap memuat {len(d)} penerapan kode dari {d['sesi'].nunique()} sesi, {len(tema)} tema dan {len(kode)} kode; segmen yang membawa beberapa kode dihitung beberapa kali.",
         f"Tema terbesar adalah {tema.index[0]} ({tema.iloc[0]}, {tema.iloc[0] / len(d) * 100:.0f}%) dan kode terbanyak {kode.index[0]} ({kode.iloc[0]})."]
    pangsa = tema.iloc[0] / len(d)
    t.append("Satu tema memuat lebih dari seperempat penerapan kode, jadi pembicaraan cukup terpusat." if pangsa >= 0.25 else
             f"Tiga tema teratas ({_dan(top3.index)}) memuat {top3.sum() / len(d) * 100:.0f}% penerapan kode; tidak ada tema yang menonjol." if pangsa < 0.15 else
             f"Tiga tema teratas ({_dan(top3.index)}) memuat {top3.sum() / len(d) * 100:.0f}% penerapan kode.")
    if len(s) - len(d):
        t.append(f"{len(s) - len(d)} baris tanpa kode atau tema tidak dihitung.")
    t.append("Luas menunjukkan jumlah pembicaraan, bukan persen peserta; jumlah sesi berbeda antarwilayah.")
    return " ".join(t)


@_aman
def chord_kode(D):
    h = gm.pasangan_kode(D.segmen)
    if h is None:
        return None
    kode, pas, n = h
    total = len(_satuan(D.segmen))
    (a, b), w = max(pas.items(), key=lambda x: x[1])
    kuat = pd.Series({c: sum(v for p, v in pas.items() if c in p) for c in kode}).sort_values(ascending=False)
    t = [f"Chord menampilkan {len(kode)} kode teratas; {n} dari {total} segmen berkode ({n / total * 100:.0f}%) memuat paling sedikit dua dari kode ini.",
         f"Pasangan yang paling sering muncul bersama adalah {a} dan {b} ({w} segmen)."
         f" Kode dengan keterkaitan terbanyak adalah {kuat.index[0]} ({kuat.iloc[0]} pasangan segmen).",
         "Hanya sebagian kecil segmen memuat dua kode teratas atau lebih, jadi keterkaitan antarkode bersifat terbatas." if n / total < 0.2 else
         "Keterkaitan terkonsentrasi pada beberapa pasangan kode." if w / sum(pas.values()) > 0.15 else
         "Keterkaitan tersebar pada banyak pasangan kode, tanpa satu pasangan yang menonjol."]
    t.append("Ko-okurensi menunjukkan dua kode dipakai pada segmen yang sama, bukan satu kode mendahului atau menentukan yang lain.")
    return " ".join(t)


BAGIAN = [{
    "judul": "Analisis lanjutan: pola multivariat",
    "pengantar": "Bagian ini melihat banyak indikator sekaligus. Pertanyaannya: bagaimana dampak kekeringan, cara menghadapinya, dan mobilitas rumah tangga "
                 "berpola bersama di Bontoa (Kabupaten Maros), Biringkanaya dan Tallo (Kota Makassar).\n\n"
                 "Grafiknya radar, PCA, MCA, mosaik, batang Likert, ridgeline, violin, koordinat paralel, slope, kurva Lorenz, treemap, dan chord. "
                 "Semuanya menggambarkan responden dalam sampel kuota. Uji dan regresi tidak dibobot, sedangkan persen gabungan antarlokasi dibobot menurut jumlah penduduk. Hasilnya menunjukkan asosiasi, bukan hubungan satu arah.\n\n"
                 "Persen dihitung dari responden yang menjawab; pertanyaan dampak hanya diajukan kepada rumah tangga terdampak. Kelompok dengan n kurang dari 20 "
                 "ditandai n kecil. Kata signifikan hanya dipakai untuk uji dengan p BH di bawah 0.05.",
    "isi": [(M + "radar_kabupaten.png", "narasi_maju.radar_kabupaten"), (M + "radar_track.png", "narasi_maju.radar_track"),
            (M + "radar_adaptasi.png", "narasi_maju.radar_adaptasi"), (M + "pca_desa.png", "narasi_maju.pca_desa"),
            (M + "mca.png", "narasi_maju.mca"), (M + "mosaik.png", "narasi_maju.mosaik"),
            (M + "likert_divergen.png", "narasi_maju.likert_divergen"), (M + "ridgeline.png", "narasi_maju.ridgeline"),
            (M + "violin.png", "narasi_maju.violin"), (M + "paralel_desa.png", "narasi_maju.paralel_desa"),
            (M + "slope_track.png", "narasi_maju.slope_track"), (M + "lorenz_air.png", "narasi_maju.lorenz_air"),
            (M + "treemap_tema.png", "narasi_maju.treemap_tema"), (M + "chord_kode.png", "narasi_maju.chord_kode")]}]
