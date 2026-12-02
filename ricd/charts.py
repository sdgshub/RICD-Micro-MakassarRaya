"""Diagram batang survei: frekuensi, silang 100% bertumpuk, adaptasi. Gaya dari gaya.py."""
import re
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from matplotlib.transforms import ScaledTranslation

from .analysis import DESA, TEKS2, adaptasi, frekuensi, pilih_satu, silang, tabel_desa, tulis_excel
from .config import INDIKATOR_UTAMA, POTONG
from .form import TEKS, label_tanya
from .gaya import KATEGORI, LATAR, NETRAL, plt, simpan, tinta_di_atas, warna_urut
from .qualitative import heatmap


def _bungkus(teks, lebar):
    return "\n".join(textwrap.fill(b, lebar) for b in str(teks).split("\n"))


def _kanvas(labels, judul, catatan):
    """Figur dengan label baris dibungkus; tinggi mengikuti jumlah baris teks. Baris pertama di atas."""
    baris = [_bungkus(x, 40) for x in labels]
    tinggi = 1.7 + sum(0.17 * (b.count("\n") + 1) + 0.25 for b in baris)
    fig, ax = plt.subplots(figsize=(9, tinggi), layout="constrained")
    if catatan:  # sisakan ruang untuk catatan yang ditulis simpan() di dasar figur
        fig.get_layout_engine().set(rect=(0, 0.04, 1, 0.96))
    fig.suptitle(_bungkus(judul, 85), x=0.01, ha="left", fontsize=11, fontweight="bold")
    ax.set_yticks(range(len(baris)), baris)
    ax.set_ylim(len(baris) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    return fig, ax


def _sumbu_persen(ax, kanan, bahasa):
    ax.set_xlim(0, kanan)
    ax.set_xticks([t for t in ax.get_xticks() if 0 <= t <= min(kanan, 100)])
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.spines["bottom"].set_bounds(0, min(kanan, 100))
    ax.set_xlabel(TEKS[bahasa]["persen"])


def _horizontal(tabel, judul, path, catatan, bahasa):
    p = tabel["persen"].fillna(0).to_numpy()
    fig, ax = _kanvas(tabel.index, judul, catatan)
    batang = ax.barh(range(len(p)), p, height=0.55, color=KATEGORI[0])
    ax.bar_label(batang, labels=[f"{v:.0f}% ({k})" for v, k in zip(p, tabel["n"])], padding=3, fontsize=9)
    _sumbu_persen(ax, max(p.max() * 1.3, 8), bahasa)  # ruang di kanan untuk label ujung batang
    return simpan(fig, Path(path), catatan)


def batang_frekuensi(tabel, judul, path, catatan=None, *, bahasa="id"):
    """tabel: index = label pilihan, kolom n dan persen (0 sampai 100), seperti analysis.frekuensi."""
    return _horizontal(tabel, judul, path, catatan, bahasa)


def batang_adaptasi(tabel, judul, path, catatan=None, *, bahasa="id"):
    """tabel: index = label strategi, kolom n (ya) dan persen; diurutkan dari yang terbesar."""
    return _horizontal(tabel.sort_values("persen", ascending=False, kind="stable"), judul, path, catatan, bahasa)


def batang_silang(persen_df, judul, path, legenda_judul, catatan=None, *, bahasa="id", nominal=False):
    """100% bertumpuk per kelompok (baris persen_df); kolom = pilihan jawaban. nominal=True: warna KATEGORI (tanpa urutan)."""
    d = persen_df.fillna(0)
    d = d.loc[:, d.sum() > 0]
    if d.shape[1] > len(KATEGORI):  # sisa di luar tujuh terbesar digabung supaya warna tidak berulang
        besar = d.mean().nlargest(len(KATEGORI) - 1).index
        d = d.loc[:, d.columns.isin(besar)].assign(**{TEKS[bahasa]["lainnya"]: d.loc[:, ~d.columns.isin(besar)].sum(axis=1)})
    fig, ax = _kanvas(d.index, judul, catatan)
    kiri = np.zeros(len(d))
    # dua jawaban: biru lawan abu; lebih dari dua: jawaban berjenjang, jadi ramp terang ke gelap sesuai urutan form
    warna = [KATEGORI[0], NETRAL] if d.shape[1] == 2 else KATEGORI[:d.shape[1]] if nominal else warna_urut(d.shape[1])
    if nominal and str(d.columns[-1]).startswith(("Lainnya", "Other")):  # sisa tanpa kategori: abu, bukan warna identitas
        warna = [*warna[:-1], NETRAL]
    for i, kol in enumerate(d.columns):
        v = d[kol].to_numpy()
        # celah 2px CSS (1.5 pt) warna latar antar segmen
        ax.barh(range(len(d)), v, left=kiri, height=0.62, color=warna[i], edgecolor=LATAR, linewidth=1.5,
                label=_bungkus(kol, 30))
        for r, (l, w) in enumerate(zip(kiri, v)):
            if w >= 8:
                ax.text(l + w / 2, r, f"{w:.0f}%", ha="center", va="center", color=tinta_di_atas(warna[i]), fontsize=9)
        kiri += v
    _sumbu_persen(ax, 100, bahasa)
    terpanjang = max(len(b) for kol in d.columns for b in _bungkus(kol, 30).split("\n"))
    # legenda milik sumbu (bukan figur) supaya layout memperhitungkannya dan catatan di dasar figur tidak tertimpa
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0), bbox_transform=ax.transAxes + ScaledTranslation(0, -0.6, fig.dpi_scale_trans),
              title=legenda_judul, ncol=min(len(d.columns), 4 if terpanjang <= 20 else 3 if terpanjang <= 30 else 2))
    return simpan(fig, Path(path), catatan)


def _slug(s):
    return re.sub(r"[^a-z0-9_]+", "-", str(s).lower()).strip("-")


def per_desa(rt, form, bahasa, folder, contoh=False):
    """100% bertumpuk tiap select_one menurut desa/kelurahan; tulis per_desa.xlsx dan grafik/desa_<q>.png. Daftar path."""
    t, folder = TEKS[bahasa], Path(folder)
    catatan = t["contoh"] if contoh else None
    tabel = {q: v for q, v in tabel_desa(rt, form, bahasa).items() if q not in ("q_bersedia", "q_setuju_rekam")}
    # strategi adaptasi: satu heatmap % ya (desa x strategi), bukan 20 grafik
    per = {d: adaptasi(g, form, bahasa) for d, g in rt.groupby("desa", sort=False)}
    adapt = pd.DataFrame({d: a["persen"] for d, a in per.items()})
    adapt = adapt[[d for d in DESA if d in adapt]]
    adapt.columns = [f"{d} (n={int(per[d]['n_jawab'].max())})" for d in adapt.columns]  # n = yang menjawab blok adaptasi
    tulis_excel({**tabel, "adaptasi_desa": adapt.round(1)}, folder / "per_desa.xlsx")
    paths = []
    if not adapt.empty:
        adapt.index.name, adapt.columns.name = TEKS2[bahasa]["strategi"], TEKS2[bahasa]["desa"]
        paths.append(heatmap(adapt.round(0), TEKS2[bahasa]["judul_adaptasi"] + f"\n{TEKS2[bahasa]['menurut']} "
                             f"{TEKS2[bahasa]['desa'].lower()}", folder / "grafik" / "desa_adaptasi.png", catatan, maks_baris=len(adapt)))
    for q, tab in ((q, v) for q, v in tabel.items() if not q.startswith("b_adapt_")):
        n = tab[t["n"]]
        pr = tab[[c for c in tab.columns if c.endswith(" (%)")]].rename(columns=lambda c: c[:-4])
        pr.index = [f"{x} (n={k})" for x, k in zip(pr.index, n)]
        judul = f"{label_tanya(form, q, bahasa)}\n{TEKS2[bahasa]['menurut']} {TEKS2[bahasa]['desa'].lower()} (n = {n.sum()})"
        paths.append(batang_silang(pr, judul, folder / "grafik" / f"desa_{_slug(q)}.png", t["jawaban"], catatan, bahasa=bahasa))
    return paths


def semua_diagram(rt, form, bahasa, folder, contoh=False, folder_silang=None):
    """Frekuensi tiap select_one, adaptasi, dan silang INDIKATOR_UTAMA x POTONG (tanpa data dilewati). Daftar path PNG."""
    t, folder = TEKS[bahasa], Path(folder)
    folder_silang = Path(folder_silang) if folder_silang else folder
    catatan = t["contoh"] if contoh else None
    paths = []
    for q in pilih_satu(rt, form):
        f = frekuensi(rt, form, q, bahasa)
        if q.startswith("b_adapt_") or f["n"].sum() == 0:  # strategi adaptasi punya diagram gabungan
            continue
        judul = f"{label_tanya(form, q, bahasa)} (n = {f['n'].sum()})"
        paths.append(batang_frekuensi(f, judul, folder / f"frek_{_slug(q)}.png", catatan, bahasa=bahasa))
    a = adaptasi(rt, form, bahasa)
    if not a.empty and a["n_jawab"].sum() > 0:
        paths.append(batang_adaptasi(a, TEKS2[bahasa]["judul_adaptasi"], folder / "adaptasi.png", catatan, bahasa=bahasa))
    for q in INDIKATOR_UTAMA:
        for g in POTONG:
            if g == q:
                continue
            j, pr, _ = silang(rt, form, q, g, bahasa)
            if j.empty:
                continue
            pr.index = [f"{x} (n={n})" for x, n in zip(pr.index, j.sum(axis=1))]
            judul = f"{label_tanya(form, q, bahasa)}\n{TEKS2[bahasa]['menurut']} {j.index.name} (n = {j.to_numpy().sum()})"
            paths.append(batang_silang(pr, judul, folder_silang / f"silang_{_slug(q)}_{_slug(g)}.png", t["jawaban"], catatan,
                                       bahasa=bahasa))
    return paths
