"""Diagram teknis mutu data lapangan: laju kirim, durasi, kuota sel, alasan keluar, beban enumerator. Gaya dari gaya.py.

Nama enumerator disamarkan jadi E01, E02, ... (urut jumlah submission); nama asli tidak pernah masuk figur.
"""
import textwrap
from pathlib import Path

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter

from .gaya import KATEGORI, LATAR, NETRAL, SEKUENSIAL, SUMBU, plt, simpan, tinta_di_atas
from .periksa import JK, _t

BATAS_DURASI = 90  # menit; di atasnya dihitung sebagai catatan, tidak digambar

TEKS = {
    "id": {"bulan": ("Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"),
           "kum_judul": "Submission kumulatif per kecamatan (n = {n})", "kum_y": "Submission kumulatif",
           "kum_x": "Tanggal kirim (WIB)", "target": "Target {x} ({v})", "target_leg": "Target kuota 400",
           "dur_judul": "Durasi wawancara (n = {n})", "dur_x": "Durasi (menit)", "dur_y": "Jumlah submission",
           "median": "Median {m} menit", "lebih": "{k} submission lebih dari {b} menit tidak digambar (terlama {mx} menit)",
           "kuota_judul": "Capaian per sel kuota: final / kuota 400 (n final = {n})", "terisi": "Terisi (%)",
           "per_judul": "Alasan dikeluarkan dan peringatan (n submission = {n})", "per_x": "Jumlah submission",
           "keluar": "Alasan dikeluarkan", "peringatan": "Peringatan (belum dikeluarkan)", "kosong": "Tidak ada temuan",
           "enu_judul": "Beban kerja dan durasi per enumerator (n = {n} submission, {e} enumerator, nama disamarkan)",
           "beban": "Jumlah submission", "durasi_med": "Median durasi (menit)"},
    "en": {"bulan": ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"),
           "kum_judul": "Cumulative submissions by subdistrict (n = {n})", "kum_y": "Cumulative submissions",
           "kum_x": "Submission date (WIB)", "target": "Target {x} ({v})", "target_leg": "Quota 400 target",
           "dur_judul": "Interview duration (n = {n})", "dur_x": "Duration (minutes)", "dur_y": "Submissions",
           "median": "Median {m} min", "lebih": "{k} submissions over {b} min not drawn (longest {mx} min)",
           "kuota_judul": "Progress by quota cell: final / quota 400 (final n = {n})", "terisi": "Filled (%)",
           "per_judul": "Exclusion reasons and warnings (n submissions = {n})", "per_x": "Submissions",
           "keluar": "Exclusion reason", "peringatan": "Warning (not excluded)", "kosong": "No findings",
           "enu_judul": "Workload and duration by enumerator (n = {n} submissions, {e} enumerators, names anonymised)",
           "beban": "Submissions", "durasi_med": "Median duration (minutes)"},
}


def _kanvas(judul, catatan, tinggi, lebar=9, **kw):
    fig, ax = plt.subplots(figsize=(lebar, tinggi), layout="constrained", **kw)
    if catatan:  # sisakan ruang untuk catatan yang ditulis simpan() di dasar figur
        fig.get_layout_engine().set(rect=(0, 0.04, 1, 0.96))
    fig.suptitle(judul, x=0.01, ha="left", fontsize=11, fontweight="bold")
    return fig, ax


def _label_ujung(fig, ax, item, jarak=12):
    """item: (y data, teks). Teks di tepi kanan sumbu, digeser vertikal seperlunya supaya tidak bertumpuk."""
    fig.draw_without_rendering()
    g = jarak / (ax.get_window_extent().height / fig.dpi * 72)
    urut = sorted(item)
    p = [ax.transAxes.inverted().transform(ax.transData.transform((0, y)))[1] for y, _ in urut]
    for _ in range(200):  # relaksasi: pasangan yang terlalu dekat didorong berlawanan arah sampai jarak cukup
        for i in range(1, len(p)):
            if (k := g - (p[i] - p[i - 1])) > 0:
                p[i - 1] -= k / 2
                p[i] += k / 2
    for (_, teks), y in zip(urut, p):
        ax.annotate(teks, (1, y), xycoords="axes fraction", xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, annotation_clip=False)


def kurva_kumulatif(cek, capaian, bahasa, path, catatan=None):
    """Garis submission kumulatif per kecamatan (waktu WIB) dan garis putus target kuota 400, dilabel di ujung kanan."""
    t = TEKS[bahasa]
    target = capaian.groupby("kecamatan", sort=False)["kuota_400"].sum()
    c = cek[cek["kecamatan"].isin(target.index)].dropna(subset=["_submission_time"])
    waktu = c["_submission_time"] + pd.Timedelta(hours=7)
    akhir = waktu.max()
    fig, ax = _kanvas(t["kum_judul"].format(n=len(c)), catatan, 4.6)
    item = []
    for i, (kec, tgt) in enumerate(target.items()):
        w = np.sort(waktu[c["kecamatan"] == kec].to_numpy())
        n = len(w)
        ax.step([*w, akhir], [*range(1, n + 1), n], where="post", color=KATEGORI[i], lw=1.8, label=kec)
        ax.axhline(tgt, color=KATEGORI[i], lw=1, ls="--", alpha=0.7)
        item += [(n, f"{kec} ({n})"), (tgt, t["target"].format(x=kec, v=int(tgt)))]
    ax.set_ylim(0, max(target.max(), c["kecamatan"].value_counts().max()) * 1.08)
    ax.set_xlim(waktu.min(), akhir)
    ax.xaxis.set_major_locator(MaxNLocator(7, steps=[1, 2, 5, 10], integer=True))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{(d := mdates.num2date(x)).day} {t['bulan'][d.month - 1]}"))
    ax.set_xlabel(t["kum_x"])
    ax.set_ylabel(t["kum_y"])
    ax.grid(axis="x", visible=False)
    h, _ = ax.get_legend_handles_labels()
    ax.legend([*h, Line2D([], [], color=SUMBU, lw=1, ls="--")], [*target.index, t["target_leg"]], loc="lower left",
              bbox_to_anchor=(0, 1), ncol=4)  # di atas sumbu: tidak menimpa garis dan tidak bentrok dengan judul
    _label_ujung(fig, ax, item)
    return simpan(fig, Path(path), catatan)


def durasi(cek, bahasa, path, catatan=None):
    """Histogram durasi wawancara sampai BATAS_DURASI menit; sisanya dicatat, median seluruh data digaris."""
    t = TEKS[bahasa]
    d = cek["durasi_menit"].dropna()
    med, lebih = d.median(), d[d > BATAS_DURASI]
    fig, ax = _kanvas(t["dur_judul"].format(n=len(d)), catatan, 4)
    ax.hist(d[d <= BATAS_DURASI], bins=np.arange(0, BATAS_DURASI + 1, 3), color=KATEGORI[0], edgecolor=LATAR, linewidth=1.5)
    ax.grid(axis="x", visible=False)
    ax.set_xlim(0, BATAS_DURASI)
    ax.set_xlabel(t["dur_x"])
    ax.set_ylabel(t["dur_y"])
    ax.axvline(min(med, BATAS_DURASI), color=SUMBU, lw=1.2, ls="--")
    ax.annotate(t["median"].format(m=f"{med:.1f}"), (min(med, BATAS_DURASI), 1), xycoords=("data", "axes fraction"),
                xytext=(5, -4), textcoords="offset points", va="top", fontsize=9)
    if len(lebih):
        ax.annotate(t["lebih"].format(k=len(lebih), b=BATAS_DURASI, mx=f"{lebih.max():.0f}"), (1, 1),
                    xycoords="axes fraction", xytext=(-4, -20), textcoords="offset points", ha="right", va="top",
                    fontsize=9, color=SUMBU)
    return simpan(fig, Path(path), catatan)


def kuota_sel(capaian, bahasa, path, catatan=None):
    """Peta panas desa (dikelompokkan per kecamatan) x 4 sel track-jenis kelamin; isi final/kuota_400, warna = porsi terisi."""
    t = TEKS[bahasa]
    sel = [(tr, jk) for tr in ("A", "B") for jk in JK]
    xs = [0, 1, 2.25, 3.25]
    baris, y = [], 0  # (y, label, kepala kelompok)
    pos = {}
    for kec, g in capaian.groupby("kecamatan", sort=False):
        baris.append((y, kec, True))
        for desa in g["desa"].unique():
            baris.append((y + 1, f"   {desa}", False))
            pos[desa] = y + 1
            y += 1
        y += 1
    fig, ax = _kanvas(t["kuota_judul"].format(n=int(capaian["final"].sum())), catatan, 1.9 + 0.3 * len(baris), lebar=7.5)
    for r in capaian.itertuples():
        porsi = min(r.final / r.kuota_400, 1) if r.kuota_400 else 0
        warna = SEKUENSIAL(porsi)
        x = xs[sel.index((r.track, r.jenis_kelamin))]
        ax.add_patch(Rectangle((x - 0.5, pos[r.desa] - 0.5), 1, 1, facecolor=warna, edgecolor=LATAR, linewidth=1.5))
        ax.text(x, pos[r.desa], f"{r.final}/{r.kuota_400}", ha="center", va="center", fontsize=9, color=tinta_di_atas(warna))
    ax.set_xlim(-0.5, xs[-1] + 0.5)
    ax.set_ylim(y - 0.5, -0.5)
    ax.set_yticks([b[0] for b in baris], [b[1] for b in baris])
    for lab, (_, _, kepala) in zip(ax.get_yticklabels(), baris):
        lab.set_fontweight("bold" if kepala else "normal")
    ax.set_xticks(xs, [f"Track {tr}\n{_t(jk, bahasa)}" for tr, jk in sel])
    ax.xaxis.tick_top()
    ax.grid(False)
    ax.tick_params(length=0)
    ax.set_frame_on(False)
    cb = fig.colorbar(plt.cm.ScalarMappable(Normalize(0, 1), SEKUENSIAL), ax=ax, shrink=0.6, aspect=25, label=t["terisi"])
    cb.ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    cb.outline.set_visible(False)
    return simpan(fig, Path(path), catatan)


def _hitung(seri):
    return seri.fillna("").str.split(r";\s*", regex=True).explode().str.strip().loc[lambda s: s != ""].value_counts()


def peringatan(cek, bahasa, path, catatan=None):
    """Batang horizontal jumlah submission per alasan dikeluarkan (biru) dan peringatan (abu), diurutkan terbanyak."""
    t = TEKS[bahasa]
    tabel = pd.concat([_hitung(cek["alasan_keluar"]).rename_axis("kode").reset_index(name="n").assign(tipe=0),
                       _hitung(cek["peringatan"]).rename_axis("kode").reset_index(name="n").assign(tipe=1)])
    tabel = tabel.sort_values("n", ascending=False, kind="stable").reset_index(drop=True)
    fig, ax = _kanvas(t["per_judul"].format(n=len(cek)), catatan, 1.8 + 0.4 * max(len(tabel), 1))
    warna = [KATEGORI[0], NETRAL]
    if tabel.empty:
        ax.text(0.5, 0.5, t["kosong"], ha="center", va="center", transform=ax.transAxes)
        return simpan(fig, Path(path), catatan)
    ax.set_yticks(range(len(tabel)), ["\n".join(textwrap.wrap(_t(k, bahasa), 36)) for k in tabel["kode"]])
    ax.bar_label(ax.barh(range(len(tabel)), tabel["n"], height=0.6, color=[warna[i] for i in tabel["tipe"]]), padding=3, fontsize=9)
    ax.set_ylim(len(tabel) - 0.5, -0.5)
    ax.set_xlim(0, tabel["n"].max() * 1.15)
    ax.set_xlabel(t["per_x"])
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ada = sorted(tabel["tipe"].unique())
    if len(ada) > 1:
        ax.legend([Rectangle((0, 0), 1, 1, color=warna[i]) for i in ada], [t[("keluar", "peringatan")[i]] for i in ada],
                  loc="lower right")
    return simpan(fig, Path(path), catatan)


BUKAN_ENUMERATOR = {"pak", "rizkia"}  # tim: enumerator hanya 10 (22 Nov 2026); submission dialihkan ke co-enumerator
KOREKSI_ENUMERATOR = {904936679: "hasna"}  # "Pak Aji", co kosong: form berikutnya di perangkat yang sama milik Hasna


def nama_enumerator(rt):
    """Nama depan enumerator per _id (ejaan nama lengkap beragam), setelah koreksi BUKAN_ENUMERATOR dan KOREKSI_ENUMERATOR."""
    depan = lambda k: rt.set_index("_id")[k].astype("string").str.replace(r"\s+", " ", regex=True).str.strip().str.casefold().str.split().str[0]  # noqa: E731
    nama = depan("a_enumerator")
    nama = nama.where(~nama.isin(BUKAN_ENUMERATOR), depan("a_coenumerator"))
    nama.update(pd.Series(KOREKSI_ENUMERATOR, dtype="string"))
    return nama


def enumerator(cek, rt, bahasa, path, catatan=None):
    """Beban kerja dan median durasi per enumerator: dua panel berbagi sumbu y. Nama dinormalkan lalu disamarkan E01, E02."""
    t = TEKS[bahasa]
    nama = nama_enumerator(rt)
    d = cek.assign(enum=cek["_id"].map(nama)).loc[lambda x: x["enum"].notna() & (x["enum"] != "")]
    g = d.groupby("enum").agg(n=("_id", "size"), median=("durasi_menit", "median")).reset_index()
    g = g.sort_values(["n", "enum"], ascending=[False, True]).reset_index(drop=True)
    kode = [f"E{i:02d}" for i in range(1, len(g) + 1)]
    fig, (a, b) = _kanvas(t["enu_judul"].format(n=len(d), e=len(g)), catatan, 1.8 + 0.3 * len(g), ncols=2, sharey=True)
    for ax, kol, judul, fmt in ((a, "n", t["beban"], "{:.0f}"), (b, "median", t["durasi_med"], "{:.1f}")):
        ax.bar_label(ax.barh(range(len(g)), g[kol], height=0.6, color=KATEGORI[0]), labels=[fmt.format(v) for v in g[kol]],
                     padding=3, fontsize=9)
        ax.set_xlim(0, max(g[kol].max() * 1.2, 1))
        ax.set_xlabel(judul)
        ax.grid(axis="y", visible=False)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    a.set_yticks(range(len(g)), kode)
    a.set_ylim(len(g) - 0.5, -0.5)
    return simpan(fig, Path(path), catatan)


def semua(cek, rt, capaian, bahasa, folder, catatan=None):
    """Tulis kelima diagram teknis ke folder; kembalikan daftar path PNG."""
    f = Path(folder)
    return [kurva_kumulatif(cek, capaian, bahasa, f / "kurva_kumulatif.png", catatan),
            durasi(cek, bahasa, f / "durasi.png", catatan),
            kuota_sel(capaian, bahasa, f / "kuota_sel.png", catatan),
            peringatan(cek, bahasa, f / "peringatan.png", catatan),
            enumerator(cek, rt, bahasa, f / "enumerator.png", catatan)]
