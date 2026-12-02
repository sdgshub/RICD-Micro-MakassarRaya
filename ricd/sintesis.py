"""Sintesis lintas sumber: dampak kekeringan, strategi penanganan, dan mobilitas di tiga wilayah kajian."""
import re
import textwrap
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.path import Path as Jalur
from scipy.cluster import hierarchy

from . import label_en
from .config import INDIKATOR_UTAMA, POSITIF, TRIANGULASI
from .form import label_pilihan, label_tanya
from .gaya import BIRU, KATEGORI, LATAR, NETRAL, SEKUENSIAL, SUMBU, TINTA, plt, simpan, tinta_di_atas, warna_urut

# lima dampak yang dihitung; skor = berapa yang "positif" (aturan POSITIF), responden tidak terdampak = 0
DAMPAK = ["b_beli_air", "b_ganti_sumber_air", "b_layanan_terganggu", "b_pendapatan_rt", "b_hasil_panen_hilang"]
BATAS_RENDAH = 2  # skor 1..BATAS_RENDAH = rendah, di atasnya = tinggi
# kelompok strategi dari b_adapt_*; urutan = pemenang bila jumlah praktik sama
ADAPTASI = {"air": [f"b_adapt_{c}" for c in "efghijkl"], "pangan": [f"b_adapt_{c}" for c in "abcd"],
            "pendapatan": [f"b_adapt_{c}" for c in "mnopqrst"]}
URUT_KAB = ["Kabupaten Maros", "Kota Makassar"]
MIN_N = 20     # baris minimum agar diagram dibuat
MIN_SEL = 5    # jawaban minimum agar persen satu sel ditampilkan
MIN_DESA = 5   # responden minimum per desa
KECIL = 20     # desa/kelompok di bawah ini ditandai n kecil
TOP_TEMA, TOP_KODE = 12, 14
LAIN = "~lain"
_AWALAN = re.compile(r"^(desa|ds\.?|kelurahan|kel\.?)\s+", re.I)

_IND = {
    "q_pernah_terdampak": ("Pernah terdampak kekeringan", "Ever affected by drought"),
    "b_ganti_sumber_air": ("Ganti sumber air", "Changed water source"),
    "b_beli_air": ("Membeli air (dampak)", "Bought water (impact)"),
    "b_pendapatan_rt": ("Pendapatan turun", "Income fell"),
    "b_hasil_panen_hilang": ("Hasil panen hilang", "Harvest lost"),
    "b_layanan_terganggu": ("Layanan terganggu", "Services disrupted"),
    "b_bantuan_cukup": ("Bantuan cukup", "Aid mostly sufficient"),
    "c_ada_pergi": ("Ada anggota pergi", "Member left"),
    "c_pindah_6h": ("Seluruh RT pindah", "Whole household moved"),
    "c_ingin_pindah": ("Ingin pindah, tak bisa", "Wanted to move, could not"),
    "c_rencana_pindah": ("Rencana pindah 12 bulan", "Plans to move in 12 months"),
}
_TEMA_EN = {
    "Praktik menghadapi kekeringan": "Drought coping practices", "Kelembagaan": "Institutions",
    "Kebijakan dan tata kelola risiko": "Policy and risk governance", "Sumber air": "Water sources",
    "Sebaran spasial": "Spatial spread", "Profil peserta dan wilayah": "Participant and area profile",
    "Waktu dan riwayat": "Timing and history", "Bantuan": "Assistance", "Dampak": "Impacts",
    "Verifikasi": "Verification", "Kode baru": "New codes", "Bahaya lain": "Other hazards",
    "Mobilitas dan imobilitas": "Mobility and immobility", "Pengaturan air": "Water management",
    "Kelompok paling terdampak": "Most affected groups", "Penyebab": "Causes", "Relasi kuasa": "Power relations",
    "Definisi kekeringan": "Drought definition", "Harapan dan kebutuhan": "Hopes and needs",
    "Program pihak lain": "Programs by other parties", "Persiapan household survey": "Household survey preparation"}

_T = {
    "id": {
        "kepala_dampak": ["Tingkat dampak", "Strategi utama", "Mobilitas"], "legenda_dampak": "Tingkat dampak",
        "tingkat": {"nol": "Tidak ada dampak (0)", "rendah": "Rendah (1-{b})", "tinggi": "Tinggi ({c}-5)"},
        "adapt": {"air": "Air", "pangan": "Pangan", "pendapatan": "Pendapatan dan pertanian", "tidak": "Tidak ada strategi"},
        "grup": {"1": "A1 Seluruh RT pindah", "2": "A2 Anggota pergi jangka panjang", "3": "A3 Anggota pergi sementara",
                 "4": "B4 Ingin pindah, tak bisa", "5": "B5 Memilih tinggal"},
        "judul_dampak": "Dampak kekeringan, strategi penanganan utama, dan mobilitas (n={n} rumah tangga)",
        "cat_dampak": "Tingkat dampak = jumlah dari lima dampak (beli air, ganti sumber air, layanan terganggu, pendapatan turun, hasil panen "
                      "hilang); responden yang tidak terdampak dihitung 0. Strategi utama = kelompok dengan praktik terbanyak (air {a} praktik, "
                      "pangan {p}, pendapatan dan pertanian {i}); seri dimenangkan air, pangan, lalu pendapatan. Skor komposit: hubungan antarkolom "
                      "adalah asosiasi, bukan sebab-akibat. Track A = pernah ada yang pergi, Track B = tetap tinggal.",
        "judul_tema": "Segmen KII dan FGD per wilayah, tema, dan kode (n={n} segmen)", "kepala_tema": ["Wilayah", "Tema", "Kode"],
        "cat_tema": "Satuan: segmen berkode, bukan orang. {t} tema dan {k} kode teratas ditampilkan, sisanya digabung. Warna pita = wilayah.",
        "tema_lain": "Tema lain", "kode_lain": "Kode lain", "legenda_wilayah": "Wilayah",
        "judul_desa": "Persen positif indikator per desa, dikelompokkan menurut kemiripan (n={n} responden di {v} desa)",
        "cat_desa": "Persen = bagian jawaban positif dari yang menjawab; pertanyaan dampak hanya ditanyakan pada yang terdampak. Sel dengan kurang dari {m} "
                    "jawaban dikosongkan (n/a). † n desa kurang dari {k}: persen tidak stabil, baca hati-hati. Pengelompokan: rata-rata jarak Euclid, sel "
                    "kosong diisi rata-rata kolom.", "cat_desa_x": " Desa dengan n kurang dari {d} dihilangkan ({x} desa).",
        "positif": "Positif (%)", "wilayah_strip": "Wilayah",
        "judul_grup": "Persen positif indikator per grup sampel (n={n} responden)",
        "cat_grup": "Sel dengan kurang dari {m} jawaban dikosongkan (n/a). Pertanyaan dampak hanya ditanyakan pada yang terdampak. Grup sampel "
                    "disaring dari status mobilitas, jadi baris mobilitas tidak independen dari kolom. † n kurang dari {k}.",
        "judul_skor": "Skor dampak kekeringan (0-5) menurut wilayah (n={n} rumah tangga)",
        "cat_skor": "Skor komposit = jumlah dari lima dampak (beli air, ganti sumber air, layanan terganggu, pendapatan turun, hasil panen hilang), "
                    "dengan bobot sama; yang tidak terdampak dihitung 0. Rata-rata dengan interval kepercayaan 95% bootstrap (2000 ulangan). Perbedaan "
                    "antarwilayah adalah asosiasi, bukan sebab-akibat.",
        "bagian": "Bagian rumah tangga (%)", "rata": "Rata-rata skor (0-5)", "skor": "Skor", "semua": "Semua wilayah",
        "judul_konv": "Konvergensi survei dan KII/FGD per kode dan wilayah (n={n} rumah tangga; {s} segmen pada kode yang ditampilkan)",
        "cat_konv": "Angka = persen positif survei. Penanda = bobot kualitatif: bagian segmen wilayah itu yang memuat kode tersebut, tinggi bila "
                    "di atas median semua sel kode x wilayah ({q:.1%}), angka kecil = jumlah segmen. Bingkai tebal = survei (di atas atau di bawah median "
                    "{s:.0f}%) dan bobot kualitatif tidak searah. Asosiasi, bukan sebab-akibat.",
        "kuat": "Bobot kualitatif tinggi", "lemah": "Bobot kualitatif rendah", "beda": "Survei dan kualitatif tidak searah",
        "judul_waktu": "Tahun anggota rumah tangga pergi (n={n} anggota)",
        "cat_waktu": "Tahun dibaca dari isian bebas (empat angka pertama); {x} isian tanpa tahun tidak dihitung. Sebelum {a} digabung. Form hanya "
                     "menyimpan tahun, tanpa bulan. Tahun terakhir mungkin belum penuh.",
        "tahun": "Tahun pergi", "anggota": "Anggota yang pergi (jumlah)", "seg": "segmen",
        "judul_bubble": "Segmen KII dan FGD per tema dan wilayah (n={n} segmen)",
        "cat_bubble": "Luas lingkaran sebanding dengan jumlah segmen berkode (angka di samping lingkaran); satuan segmen, bukan orang.",
        "luas": "Jumlah segmen (luas)"},
    "en": {
        "kepala_dampak": ["Impact level", "Main coping", "Mobility"], "legenda_dampak": "Impact level",
        "tingkat": {"nol": "No impact (0)", "rendah": "Low (1-{b})", "tinggi": "High ({c}-5)"},
        "adapt": {"air": "Water", "pangan": "Food", "pendapatan": "Income and farming", "tidak": "No strategy"},
        "grup": {"1": "A1 Whole household moved", "2": "A2 Member left long-term", "3": "A3 Member left temporarily",
                 "4": "B4 Wanted to move, could not", "5": "B5 Chose to stay"},
        "judul_dampak": "Drought impact, main coping group, and mobility (n={n} households)",
        "cat_dampak": "Impact level = count of five impacts (bought water, changed water source, services disrupted, income fell, harvest lost); "
                      "respondents not affected count as 0. Main coping = the group with the most practices (water {a} practices, food {p}, income "
                      "and farming {i}); ties go to water, then food, then income. Composite score: links between columns are associations, not "
                      "cause and effect. Track A = someone left, Track B = stayed.",
        "judul_tema": "KII and FGD segments by area, theme, and code (n={n} segments)", "kepala_tema": ["Area", "Theme", "Code"],
        "cat_tema": "Unit: coded segment, not people. Top {t} themes and {k} codes shown, the rest pooled. Ribbon colour = area.",
        "tema_lain": "Other themes", "kode_lain": "Other codes", "legenda_wilayah": "Area",
        "judul_desa": "Indicator positive share by village, clustered by similarity (n={n} respondents in {v} villages)",
        "cat_desa": "Percent = positive answers among those who answered; impact questions are asked only of affected households. Cells with fewer "
                    "than {m} answers are blank (n/a). † village n below {k}: percentages are unstable, read with care. Clustering: average linkage on "
                    "Euclidean distance, blank cells filled with the column mean.", "cat_desa_x": " Villages with n below {d} are dropped ({x} villages).",
        "positif": "Positive (%)", "wilayah_strip": "Area",
        "judul_grup": "Indicator positive share by sample group (n={n} respondents)",
        "cat_grup": "Cells with fewer than {m} answers are blank (n/a). Impact questions are asked only of affected households. Sample groups are "
                    "screened on mobility status, so mobility rows are not independent of the columns. † n below {k}.",
        "judul_skor": "Drought impact score (0-5) by area (n={n} households)",
        "cat_skor": "Composite score = count of five impacts (bought water, changed water source, services disrupted, income fell, harvest lost), "
                    "equal weights; households not affected count as 0. Means with bootstrap 95% confidence intervals (2000 resamples). Differences "
                    "between areas are associations, not cause and effect.",
        "bagian": "Share of households (%)", "rata": "Mean score (0-5)", "skor": "Score", "semua": "All areas",
        "judul_konv": "Survey and KII/FGD convergence by code and area (n={n} households; {s} segments on the codes shown)",
        "cat_konv": "Number = survey positive share. Marker = qualitative weight: share of that area's segments carrying the code, strong when "
                    "above the median of all code x area cells ({q:.1%}), small number = segment count. Thick frame = survey (above or below the "
                    "{s:.0f}% median) and qualitative weight disagree. Associations, not cause and effect.",
        "kuat": "Strong qualitative weight", "lemah": "Weak qualitative weight", "beda": "Survey and qualitative diverge",
        "judul_waktu": "Year household members left (n={n} members)",
        "cat_waktu": "Year read from free text (first four-digit number); {x} entries without a year are not counted. Years before {a} are pooled. "
                     "The form records the year only, no month. The latest year may be incomplete.",
        "tahun": "Year left", "anggota": "Members who left (count)", "seg": "segments",
        "judul_bubble": "KII and FGD segments by theme and area (n={n} segments)",
        "cat_bubble": "Circle area is proportional to coded segments (number beside each circle); unit is segment, not people.",
        "luas": "Segments (area)"},
}


def _kab_urut(kab):
    kab = set(kab)
    return [k for k in URUT_KAB if k in kab] + sorted(kab - set(URUT_KAB))


def _nama_kab(rt, urut):
    """Nama wilayah beserta kecamatan modus dari a_kecamatan (bila ada)."""
    if "a_kecamatan" not in rt:
        return {k: k for k in urut}
    kec = rt["a_kecamatan"].astype("string").str.lower().str.replace(r"kecamatan|kecamtan|\s", "", regex=True)
    out = {}
    for k in urut:
        m = kec[rt["kabupaten"] == k].mode()
        out[k] = f"{k} ({m.iloc[0].title()})" if len(m) else k
    return out


def _ind(form, q, bahasa):
    if q in _IND:
        return _IND[q][bahasa == "en"]
    teks = textwrap.shorten(label_tanya(form, q, bahasa).rstrip("."), 44, placeholder="...")
    return teks + (" (practice)" if bahasa == "en" else " (strategi)") if q.startswith("b_adapt_") else teks


def _grup(form, g, bahasa):
    return _T[bahasa]["grup"].get(g) or label_pilihan(form, "q_grup_sampel", g, bahasa)


def _fmt(teks, **kw):
    return teks.format(**kw)


def skor_dampak(rt):
    """Skor 0..5 per rumah tangga (jumlah dampak positif); NaN bila dampak tidak terjawab dan terdampak tidak 'tidak'."""
    ada = [q for q in DAMPAK if q in rt]
    if not ada:
        return pd.Series(np.nan, index=rt.index)
    skor = sum(rt[q].isin(POSITIF.get(q, {"ya"})).astype(int) for q in ada)
    terjawab = rt[ada].notna().any(axis=1)
    if "q_pernah_terdampak" in rt:
        terjawab |= rt["q_pernah_terdampak"] == "tidak"
    return skor.where(terjawab)


def strategi_utama(rt):
    """Kelompok strategi dengan praktik 'ya' terbanyak (air, pangan, pendapatan); 'tidak' bila tidak ada."""
    jml = pd.DataFrame({g: sum((rt[q] == "ya").astype(int) for q in qs if q in rt) if any(q in rt for q in qs) else 0
                        for g, qs in ADAPTASI.items()}, index=rt.index)
    return jml.idxmax(axis=1).where(jml.max(axis=1) > 0, "tidak")


def _bungkus(teks, lebar):
    return "<br>".join(textwrap.wrap(str(teks), lebar))


def _rgba(w, a=0.4):
    r, g, b = (round(255 * c) for c in to_rgb(w))
    return f"rgba({r},{g},{b},{a})"


def _html(jalur, tingkat, warna, judul, catatan, path):
    """Sankey plotly: jalur = satu baris per kombinasi (kolom tiap tingkat, n); tingkat = [(judul, kolom, urut, nama)]."""
    idx, lab, wr = {}, [], []
    for i, (_, kol, urut, nama) in enumerate(tingkat):
        for k in urut:
            n = int(jalur.loc[jalur[kol] == k, "n"].sum())
            if n:
                idx[i, k] = len(lab)
                lab.append(_bungkus(f"{nama.get(k, k)} ({n})", 28))
                wr.append(warna[k] if i == 0 else NETRAL)
    s, t, v, c = [], [], [], []
    for i in range(len(tingkat) - 1):
        a, b = tingkat[i][1], tingkat[i + 1][1]
        for (x, y), n in jalur.groupby([a, b])["n"].sum().items():
            s.append(idx[i, x]), t.append(idx[i + 1, y]), v.append(int(n))
            c.append(_rgba(warna[x]) if i == 0 else "rgba(137, 135, 129, 0.35)")
    kecil = dict(showarrow=False, xref="paper", yref="paper", font=dict(size=11, color=TINTA))
    L = len(tingkat)
    notasi = [dict(kecil, x=i / (L - 1), y=1.03, yanchor="bottom", text=f"<b>{h}</b>",
                   xanchor="left" if i == 0 else "right" if i == L - 1 else "center") for i, (h, *_) in enumerate(tingkat)]
    notasi.append(dict(kecil, x=0, y=-0.06, xanchor="left", yanchor="top", text=_bungkus(catatan, 150)))
    fig = go.Figure(go.Sankey(node=dict(label=lab, color=wr, pad=14, thickness=16, line=dict(color=LATAR, width=1)),
                              link=dict(source=s, target=t, value=v, color=c), textfont=dict(color=TINTA, size=12)))
    fig.update_layout(title=dict(text=judul, x=0, font=dict(size=16, color=TINTA)), annotations=notasi, paper_bgcolor=LATAR,
                      plot_bgcolor=LATAR, font=dict(color=TINTA), margin=dict(l=16, r=16, t=100, b=130), height=700)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    label_en.plotly(fig, path)
    fig.write_html(path, include_plotlyjs="cdn")
    return path


def _aluvial(ax, jalur, tingkat, warna):
    """Pita alluvial statis; pita diwarnai menurut simpul tingkat pertama, simpul diurut menurut `urut`."""
    L = len(tingkat)
    tot = [jalur.groupby(k)["n"].sum() for _, k, _, _ in tingkat]
    simpul = [[k for k in urut if tot[i].get(k, 0) > 0] for i, (_, _, urut, _) in enumerate(tingkat)]
    rank = [{k: r for r, k in enumerate(ks)} for ks in simpul]
    N = tot[0].sum()
    jarak = 0.03 * N
    tinggi = N + jarak * (max(map(len, simpul)) - 1)
    lebar, x = 0.03, np.arange(L) / (L - 1)
    atas = {}
    for i, ks in enumerate(simpul):
        y = (tinggi + N + jarak * (len(ks) - 1)) / 2
        for k in ks:
            h = tot[i][k]
            atas[i, k] = y
            ax.add_patch(Rectangle((x[i] - lebar / 2, y - h), lebar, h, fc=warna[k] if i == 0 else SUMBU, ec=LATAR, lw=0.5))
            teks = f"{tingkat[i][3].get(k, k)} ({int(h)})"
            kiri, kanan = i == 0, i == L - 1
            ax.text(x[i] + (-1 if kiri else 1) * (lebar / 2 + 0.008), y - h / 2, teks, fontsize=8.5, color=TINTA, va="center",
                    ha="right" if kiri else "left", bbox=None if kiri or kanan else dict(fc=LATAR, ec="none", alpha=0.85, pad=1.2))
            y -= h + jarak
        ax.text(x[i], tinggi * 1.03, tingkat[i][0], ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=TINTA)
    asal = tingkat[0][1]
    for i in range(L - 1):
        a, b = tingkat[i][1], tingkat[i + 1][1]
        f = jalur.groupby(list(dict.fromkeys([a, b, asal])))["n"].sum().reset_index()
        f["ra"], f["rb"], f["r0"] = f[a].map(rank[i]), f[b].map(rank[i + 1]), f[asal].map(rank[0])
        kursor, ya, yb = {}, {}, {}
        for ix, r in f.sort_values(["rb", "r0"]).iterrows():
            ya[ix] = kursor.setdefault(("k", r[a]), atas[i, r[a]])
            kursor[("k", r[a])] -= r["n"]
        for ix, r in f.sort_values(["ra", "r0"]).iterrows():
            yb[ix] = kursor.setdefault(("m", r[b]), atas[i + 1, r[b]])
            kursor[("m", r[b])] -= r["n"]
        xa, xb = x[i] + lebar / 2, x[i + 1] - lebar / 2
        xm = (xa + xb) / 2
        for ix, r in f.iterrows():
            n, p, q = r["n"], ya[ix], yb[ix]
            v = [(xa, p), (xm, p), (xm, q), (xb, q), (xb, q - n), (xm, q - n), (xm, p - n), (xa, p - n), (xa, p)]
            c = [Jalur.MOVETO, Jalur.CURVE4, Jalur.CURVE4, Jalur.CURVE4, Jalur.LINETO, Jalur.CURVE4, Jalur.CURVE4, Jalur.CURVE4, Jalur.CLOSEPOLY]
            ax.add_patch(PathPatch(Jalur(v, c), fc=warna[r[asal]], ec="none", alpha=0.5))
    ax.set_xlim(-0.4, 1.4)
    ax.set_ylim(0, tinggi * 1.09)
    ax.set_axis_off()


def _bingkai(fig, judul, catatan, handles=None, judul_legenda=None, kanan=1.0, atas=0.0):
    """Judul kiri atas, legenda dan catatan kaki di bawah; ruangnya disisakan lewat tight_layout."""
    H, W = fig.get_figheight(), fig.get_figwidth()
    baris = textwrap.wrap(catatan, int(W * 14))
    y = 0.32
    fig.text(0.01, y / H, "\n".join(baris), fontsize=8, color=SUMBU, va="bottom", linespacing=1.35)
    y += 0.15 * len(baris) + 0.12
    if handles:
        fig.legend(handles=handles, title=judul_legenda, loc="lower left", bbox_to_anchor=(0.005, y / H), ncol=len(handles),
                   fontsize=8.5, title_fontsize=8.5, alignment="left", labelcolor=TINTA)
        y += 0.55
    j = textwrap.wrap(judul, int(W * 10))
    fig.suptitle("\n".join(j), x=0.01, y=1 - 0.1 / H, ha="left", va="top", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, y / H, kanan, 1 - (0.15 + 0.2 * len(j) + atas) / H))


def _png_aluvial(jalur, tingkat, warna, judul, catatan_teks, judul_legenda, path, catatan, tinggi_fig):
    fig, ax = plt.subplots(figsize=(12, tinggi_fig))
    _aluvial(ax, jalur, tingkat, warna)
    _, kol, urut, nama = tingkat[0]
    ada = set(jalur[kol])
    _bingkai(fig, judul, catatan_teks, [Patch(fc=warna[k], alpha=0.6, label=nama.get(k, k)) for k in urut if k in ada], judul_legenda)
    return simpan(fig, Path(path), catatan)


def sankey_dampak(rt, form, bahasa, folder, catatan=None):
    """dampak -> strategi utama -> mobilitas (HTML interaktif + PNG alluvial); [] bila data terlalu sedikit."""
    if "q_grup_sampel" not in rt:
        return []
    t = _T[bahasa]
    d = pd.DataFrame({"s": skor_dampak(rt), "adapt": strategi_utama(rt), "grup": rt["q_grup_sampel"]}).dropna(subset=["s", "grup"])
    if len(d) < MIN_N:
        return []
    d["dampak"] = np.select([d["s"] == 0, d["s"] <= BATAS_RENDAH], ["nol", "rendah"], "tinggi")
    jalur = d.groupby(["dampak", "adapt", "grup"]).size().reset_index(name="n")
    kw = dict(b=BATAS_RENDAH, c=BATAS_RENDAH + 1)
    tingkat = [(t["kepala_dampak"][0], "dampak", ["nol", "rendah", "tinggi"], {k: v.format(**kw) for k, v in t["tingkat"].items()}),
               (t["kepala_dampak"][1], "adapt", [*ADAPTASI, "tidak"], t["adapt"]),
               (t["kepala_dampak"][2], "grup", sorted(d["grup"].unique()), {g: _grup(form, g, bahasa) for g in d["grup"].unique()})]
    warna = {"nol": NETRAL, "rendah": BIRU[3], "tinggi": BIRU[5]}
    judul = t["judul_dampak"].format(n=len(d))
    cat = t["cat_dampak"].format(**{k: len(v) for k, v in zip("api", ADAPTASI.values())})
    f = Path(folder)
    return [_html(jalur, tingkat, warna, judul, cat, f / "sankey_dampak.html"),
            _png_aluvial(jalur, tingkat, warna, judul, cat, t["legenda_dampak"], f / "sankey_dampak.png", catatan, 7)]


def sankey_tema(segmen, bahasa, folder, catatan=None):
    """wilayah -> tema -> kode teratas (PNG alluvial, satuan segmen)."""
    kol = ["kabupaten", "tema", "kode"]
    if segmen is None or not set(kol) <= set(segmen.columns):
        return []
    d = segmen.dropna(subset=kol)
    if len(d) < MIN_N:
        return []
    t = _T[bahasa]
    en = bahasa == "en"
    nama_tema = lambda v: _TEMA_EN.get(v, v) if en else v  # noqa: E731
    tema = d["tema"].value_counts().index[:TOP_TEMA]
    kode = d["kode"].value_counts().index[:TOP_KODE]
    d = d.assign(tema=d["tema"].where(d["tema"].isin(tema), LAIN), kode=d["kode"].where(d["kode"].isin(kode), LAIN))
    jalur = d.groupby(kol).size().reset_index(name="n")
    urut_tema = [*tema, LAIN]
    bobot = jalur.assign(r=jalur["tema"].map({k: i for i, k in enumerate(urut_tema)}) * jalur["n"]).groupby("kode")[["r", "n"]].sum()
    urut_kode = [*(bobot["r"] / bobot["n"]).drop(LAIN, errors="ignore").sort_values().index, LAIN]
    kab = _kab_urut(d["kabupaten"])
    nama_t = {**{k: nama_tema(k) for k in tema}, LAIN: t["tema_lain"]}
    tingkat = [(t["kepala_tema"][0], "kabupaten", kab, {}), (t["kepala_tema"][1], "tema", urut_tema, nama_t),
               (t["kepala_tema"][2], "kode", urut_kode, {LAIN: t["kode_lain"]})]
    warna = dict(zip(kab, KATEGORI))
    p = _png_aluvial(jalur, tingkat, warna, t["judul_tema"].format(n=len(d)), t["cat_tema"].format(t=TOP_TEMA, k=TOP_KODE),
                     t["legenda_wilayah"], Path(folder) / "sankey_tema.png", catatan, 9)
    return [p]


def _desa(rt):
    """Nama desa terbersih: awalan desa/kelurahan dibuang, ejaan mirip (rasio 0,8) digabung ke yang tersering."""
    if "a_desa" not in rt:
        return rt["kabupaten"]
    a = rt["a_desa"].astype("string").str.strip()
    kunci = a.str.lower().str.replace(_AWALAN, "", regex=True).str.replace(r"[^a-z]", "", regex=True)
    kanon = []
    for k in kunci.value_counts().index:
        if k and not any(SequenceMatcher(None, k, c).ratio() >= 0.8 for c in kanon):
            kanon.append(k)
    peta = {k: next(c for c in kanon if SequenceMatcher(None, k, c).ratio() >= 0.8) for k in kunci.dropna().unique() if k}
    grup = kunci.map(peta)
    nama = a.str.replace(_AWALAN, "", regex=True).str.title().groupby(grup).agg(lambda s: s.mode().iloc[0])
    return grup.map(nama)


def _matriks(rt, kunci, qs, urut):
    """(persen positif, jawaban) indikator x kelompok; persen kosong bila jawaban kurang dari MIN_SEL."""
    p = pd.DataFrame(np.nan, index=qs, columns=urut)
    n = pd.DataFrame(0, index=qs, columns=urut)
    for q in qs:
        for g in urut:
            s = rt.loc[kunci == g, q].dropna()
            n.loc[q, g] = len(s)
            if len(s) >= MIN_SEL:
                p.loc[q, g] = 100 * s.isin(POSITIF.get(q, {"ya"})).mean()
    return p, n


def _peta(ax, p, origin="upper"):
    """Heatmap persen 0..100 dengan angka tercetak; NaN = n/a."""
    v = p.to_numpy(float)
    im = ax.imshow(np.ma.masked_invalid(v), cmap=SEKUENSIAL, vmin=0, vmax=100, aspect="auto", origin=origin)
    for i, j in np.ndindex(v.shape):
        x = v[i, j]
        ax.text(j, i, "n/a" if np.isnan(x) else f"{x:.0f}", ha="center", va="center", fontsize=8.5,
                color=SUMBU if np.isnan(x) else tinta_di_atas(SEKUENSIAL(x / 100)))
    ax.set_xticks(range(v.shape[1]))
    ax.set_yticks(range(v.shape[0]))
    ax.set_xticks(np.arange(-0.5, v.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, v.shape[0]), minor=True)
    ax.grid(False)
    ax.grid(which="minor", color=LATAR, linewidth=1.5)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def _skala(fig, ax, im, label, atas=True):
    """Skala warna 0..100: horizontal di atas heatmap, atau vertikal di kanan bila label sumbu x ada di atas. Dipanggil setelah tight_layout."""
    cax = ax.inset_axes([0, 1.1, 0.28, 0.02] if atas else [1.04, 0, 0.03, 0.3])
    c = fig.colorbar(im, cax=cax, orientation="horizontal" if atas else "vertical", ticks=[0, 50, 100])
    c.outline.set_visible(False)
    c.ax.tick_params(labelsize=8, length=2)
    (cax.set_title if atas else cax.set_ylabel)(label, fontsize=8, color=TINTA, **({"loc": "left", "pad": 4} if atas else {}))


def heatmap_desa(rt, form, bahasa, folder, catatan=None):
    """Desa x indikator (% positif), baris dikelompokkan scipy (rata-rata jarak Euclid) dengan dendrogram."""
    if "kabupaten" not in rt:
        return []
    t = _T[bahasa]
    desa = _desa(rt)
    jml = desa.value_counts()
    ok = list(jml[jml >= MIN_DESA].index)
    if len(ok) < 3:
        return []
    qs = [q for q in INDIKATOR_UTAMA if q in rt]
    p, _ = _matriks(rt, desa, qs, ok)
    p = p.T.dropna(axis=1, how="all")
    Z = hierarchy.linkage(p.fillna(p.mean()).to_numpy(), "average")
    daun = hierarchy.dendrogram(Z, no_plot=True)["leaves"]
    p = p.iloc[daun]
    kab = rt.groupby(desa)["kabupaten"].agg(lambda s: s.mode().iloc[0])
    urut = _kab_urut(kab[p.index])
    warna = dict(zip(urut, KATEGORI))
    nv = len(p)
    fig = plt.figure(figsize=(10.5, 0.36 * nv + 3.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 0.2, 8], wspace=0)
    ad, asr, ah = (fig.add_subplot(g) for g in gs)
    hierarchy.dendrogram(Z, ax=ad, orientation="left", no_labels=True, color_threshold=0, above_threshold_color=SUMBU)
    ad.set_axis_off()
    asr.barh(range(nv), 1, height=1, color=[warna[kab[v]] for v in p.index])
    asr.set_ylim(-0.5, nv - 0.5)
    asr.set_axis_off()
    im = _peta(ah, p, origin="lower")
    ah.set_xticks(range(p.shape[1]), [_ind(form, q, bahasa) for q in p.columns], rotation=40, ha="right", rotation_mode="anchor")
    ah.set_yticks(range(nv), [f"{v} (n={jml[v]}){'†' if jml[v] < KECIL else ''}" for v in p.index])
    ah.yaxis.tick_right()
    ad.set_ylim(0, 10 * nv)
    x = int((jml < MIN_DESA).sum())
    cat = t["cat_desa"].format(m=MIN_SEL, k=KECIL) + (t["cat_desa_x"].format(d=MIN_DESA, x=x) if x else "")
    _bingkai(fig, t["judul_desa"].format(n=int(jml[ok].sum()), v=nv), cat, [Patch(fc=warna[k], label=k) for k in urut],
             t["wilayah_strip"], atas=0.6)
    _skala(fig, ah, im, t["positif"])
    return [simpan(fig, Path(folder) / "heatmap_desa.png", catatan)]


def heatmap_kelompok(rt, form, bahasa, folder, catatan=None):
    """Indikator x grup sampel (% positif), n per grup di label kolom."""
    if "q_grup_sampel" not in rt or len(rt) < MIN_N:
        return []
    t = _T[bahasa]
    grup = rt["q_grup_sampel"]
    urut = sorted(grup.dropna().unique())
    qs = [q for q in INDIKATOR_UTAMA if q in rt]
    p, _ = _matriks(rt, grup, qs, urut)
    jml = grup.value_counts()
    fig, ax = plt.subplots(figsize=(1.3 * len(urut) + 4.2, 0.4 * len(qs) + 3.2))
    im = _peta(ax, p)
    ax.set_xticks(range(len(urut)), [f"{textwrap.fill(_grup(form, g, bahasa), 16)}\n(n={jml[g]}){'†' if jml[g] < KECIL else ''}" for g in urut],
                  fontsize=8.5)
    ax.set_yticks(range(len(qs)), [_ind(form, q, bahasa) for q in qs])
    ax.xaxis.tick_top()
    _bingkai(fig, t["judul_grup"].format(n=int(jml.sum())), t["cat_grup"].format(m=MIN_SEL, k=KECIL), kanan=0.93)
    _skala(fig, ax, im, t["positif"], atas=False)
    return [simpan(fig, Path(folder) / "heatmap_kelompok.png", catatan)]


def _ci_rata(x, rng, b=2000):
    m = rng.choice(x, (b, len(x))).mean(axis=1)
    return np.percentile(m, [2.5, 97.5])


def skor_dampak_diagram(rt, bahasa, folder, catatan=None):
    """Sebaran skor dampak 0-5 per wilayah (bagian bertumpuk) dan rata-rata dengan CI bootstrap 95%."""
    if "kabupaten" not in rt:
        return []
    t = _T[bahasa]
    d = pd.DataFrame({"s": skor_dampak(rt), "kab": rt["kabupaten"]}).dropna()
    if len(d) < MIN_N:
        return []
    kab = _kab_urut(d["kab"])
    nama = _nama_kab(rt, kab)
    baris = [*kab, None]
    rng = np.random.default_rng(0)
    y = np.arange(len(baris))[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, sharey=True, figsize=(11, 0.75 * len(baris) + 3.2), gridspec_kw={"width_ratios": [3, 2]})
    warna = warna_urut(6)
    for yi, k in zip(y, baris):
        s = d["s"] if k is None else d.loc[d["kab"] == k, "s"]
        bag = 100 * s.value_counts(normalize=True).reindex(range(6), fill_value=0)
        kiri = 0
        for sk, v in bag.items():
            a1.barh(yi, v, left=kiri, height=0.6, color=warna[sk], edgecolor=LATAR, linewidth=1)
            if v >= 6:
                a1.text(kiri + v / 2, yi, f"{v:.0f}", ha="center", va="center", fontsize=8.5, color=tinta_di_atas(warna[sk]))
            kiri += v
        lo, hi = _ci_rata(s.to_numpy(float), rng)
        m = s.mean()
        a2.errorbar(m, yi, xerr=[[m - lo], [hi - m]], fmt="o", color=KATEGORI[0], ecolor=KATEGORI[0], capsize=3, ms=6)
        a2.annotate(f"{m:.2f} [{lo:.2f}-{hi:.2f}]", (hi, yi), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5, color=TINTA)
    a1.set_yticks(y, [f"{t['semua'] if k is None else nama[k]}\nn={len(d) if k is None else (d['kab'] == k).sum()}" for k in baris])
    a1.set_xlim(0, 100)
    a1.set_xlabel(t["bagian"])
    a2.set_xlim(0, 5)
    a2.set_xlabel(t["rata"])
    for a in (a1, a2):
        a.set_axisbelow(True)
        a.grid(axis="y", visible=False)
        a.tick_params(axis="y", length=0)
    a1.set_ylim(-0.6, len(baris) - 0.4)
    _bingkai(fig, t["judul_skor"].format(n=len(d)), t["cat_skor"],
             [Patch(fc=warna[s], label=str(s)) for s in range(6)], t["skor"])
    return [simpan(fig, Path(folder) / "skor_dampak.png", catatan)]


def konvergensi(rt, segmen, form, bahasa, folder, catatan=None):
    """Pasangan kode x indikator (config.TRIANGULASI) x wilayah: persen survei, bobot kualitatif, tanda bila tak searah."""
    if "kabupaten" not in rt or segmen is None or not {"kabupaten", "kode"} <= set(segmen.columns) or min(len(rt), len(segmen)) < MIN_N:
        return []
    t = _T[bahasa]
    kab = [k for k in _kab_urut(rt["kabupaten"].dropna()) if k in set(segmen["kabupaten"])]
    pasang = [(c, q) for c, qs in TRIANGULASI.items() for q in qs if q in rt]
    if len(kab) < 2 or not pasang:
        return []
    qs = [q for _, q in pasang]
    p, _ = _matriks(rt, rt["kabupaten"], qs, kab)
    seg = segmen.groupby(["kabupaten", "kode"]).size().unstack(fill_value=0).reindex(index=kab, columns=list(TRIANGULASI), fill_value=0)
    bagian = seg.div(segmen.groupby("kabupaten").size().reindex(kab), axis=0)
    med_q, med_s = np.median(bagian.to_numpy()), np.nanmedian(p.to_numpy(float))
    nama = _nama_kab(rt, kab)
    fig = plt.figure(figsize=(10.5, 0.34 * len(pasang) + 3.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.7, 1.0], wspace=0.0)
    ak = fig.add_subplot(gs[0])
    am = fig.add_subplot(gs[1], sharey=ak)
    im = _peta(am, pd.DataFrame([[p.loc[q, k] for k in kab] for _, q in pasang], columns=kab))
    am.set_xticks(range(len(kab)), [f"{textwrap.fill(nama[k], 18)}\nn={(rt['kabupaten'] == k).sum()}, {seg.loc[k].sum()} {t['seg']}" for k in kab], fontsize=8.5)
    am.xaxis.tick_top()
    am.set_yticks([])
    ak.set_axis_off()
    for i, (c, q) in enumerate(pasang):
        if i == 0 or pasang[i - 1][0] != c:
            ak.text(0, i, c, fontsize=8.5, fontweight="bold", va="center", color=TINTA)
            if i:
                for a in (ak, am):
                    a.axhline(i - 0.5, color=SUMBU, linewidth=0.8)
        ak.text(0.36, i, _ind(form, q, bahasa), fontsize=8.5, va="center", color=TINTA)
        for j, k in enumerate(kab):
            v, n, b = p.loc[q, k], seg.loc[k, c], bagian.loc[k, c]
            if np.isnan(v):
                continue
            tinggi_q = n > 0 and b >= med_q
            w = tinta_di_atas(SEKUENSIAL(v / 100))
            if n:
                am.scatter(j + 0.33, i, s=34, facecolor=w if tinggi_q else "none", edgecolor=w, linewidth=1.2, zorder=3)
            am.text(j + 0.25, i, str(n), ha="right", va="center", fontsize=7, color=w)
            if (v >= med_s) != tinggi_q:
                am.add_patch(Rectangle((j - 0.46, i - 0.46), 0.92, 0.92, fill=False, ec=TINTA, lw=2.4, zorder=4))
                am.add_patch(Rectangle((j - 0.42, i - 0.42), 0.84, 0.84, fill=False, ec=LATAR, lw=0.9, zorder=4))
    ak.set_xlim(0, 1)
    am.set_ylim(len(pasang) - 0.5, -0.5)
    ak.set_ylim(len(pasang) - 0.5, -0.5)
    handles = [Line2D([], [], marker="o", ls="", mfc=SUMBU, mec=SUMBU, label=t["kuat"]),
               Line2D([], [], marker="o", ls="", mfc="none", mec=SUMBU, label=t["lemah"]),
               Patch(fc=LATAR, ec=TINTA, lw=2, label=t["beda"])]
    _bingkai(fig, t["judul_konv"].format(n=len(rt), s=int(seg.to_numpy().sum())),
             t["cat_konv"].format(q=med_q, s=med_s), handles, None, kanan=0.93)
    _skala(fig, am, im, t["positif"], atas=False)
    return [simpan(fig, Path(folder) / "konvergensi.png", catatan)]


def waktu_pergi(rt, pergi, bahasa, folder, catatan=None):
    """Tahun anggota pergi menurut wilayah (batang bertumpuk); form hanya menyimpan tahun, jadi bukan heatmap tahun x bulan."""
    if pergi is None or not {"_id", "c_tahun_pergi"} <= set(pergi.columns) or not {"_id", "kabupaten"} <= set(rt.columns):
        return []
    t = _T[bahasa]
    tahun = pergi["c_tahun_pergi"].astype("string").str.extract(r"((?:19|20)\d\d)")[0].astype(float)
    d = pergi.assign(tahun=tahun).merge(rt[["_id", "kabupaten"]], on="_id").dropna(subset=["tahun", "kabupaten"])
    if len(d) < MIN_N:
        return []
    awal = 2010
    d["th"] = d["tahun"].clip(lower=awal).astype(int)
    tab = pd.crosstab(d["th"], d["kabupaten"]).reindex(range(awal, d["th"].max() + 1), fill_value=0)
    kab = _kab_urut(tab.columns)
    fig, ax = plt.subplots(figsize=(10, 5.6))
    bawah = np.zeros(len(tab))
    for k, w in zip(kab, KATEGORI):
        ax.bar(range(len(tab)), tab[k], bottom=bawah, color=w, edgecolor=LATAR, linewidth=1, width=0.75, label=k)
        bawah += tab[k].to_numpy()
    for i, v in enumerate(bawah):
        ax.annotate(str(int(v)), (i, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5, color=TINTA)
    ax.set_xticks(range(len(tab)), [f"≤{awal}" if y == awal else str(y) for y in tab.index], rotation=45)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel(t["tahun"])
    ax.set_ylabel(t["anggota"])
    ax.set_ylim(0, bawah.max() * 1.12)
    _bingkai(fig, t["judul_waktu"].format(n=len(d)), t["cat_waktu"].format(x=len(pergi) - len(d), a=awal + 1),
             [Patch(fc=w, label=k) for k, w in zip(kab, KATEGORI)], t["legenda_wilayah"])
    return [simpan(fig, Path(folder) / "waktu_pergi.png", catatan)]


def bubble_tema(segmen, bahasa, folder, catatan=None):
    """Matriks gelembung tema x wilayah; luas = jumlah segmen, angka tercetak."""
    if segmen is None or not {"kabupaten", "tema"} <= set(segmen.columns):
        return []
    d = segmen.dropna(subset=["kabupaten", "tema"])
    if len(d) < MIN_N:
        return []
    t = _T[bahasa]
    tab = pd.crosstab(d["tema"], d["kabupaten"])
    tab = tab.loc[tab.sum(axis=1).sort_values(ascending=False).index, _kab_urut(tab.columns)]
    nama = (lambda v: _TEMA_EN.get(v, v)) if bahasa == "en" else str
    maks, besar = tab.to_numpy().max(), 900
    fig, ax = plt.subplots(figsize=(9.5, 0.36 * len(tab) + 3))
    for i, tm in enumerate(tab.index):
        for j, k in enumerate(tab.columns):
            n = tab.loc[tm, k]
            if n:
                s = besar * n / maks
                ax.scatter(j, i, s=s, color=BIRU[2], edgecolor=LATAR, linewidth=1)
                ax.annotate(str(n), (j, i), xytext=(np.sqrt(s / np.pi) + 4, 0), textcoords="offset points", va="center", fontsize=8.5, color=TINTA)
    ax.set_xticks(range(tab.shape[1]), [f"{textwrap.fill(k, 14)}\nn={tab[k].sum()}" for k in tab.columns])
    ax.set_yticks(range(len(tab)), [f"{nama(tm)} (n={tab.loc[tm].sum()})" for tm in tab.index])
    ax.set_xlim(-0.5, tab.shape[1] - 0.5)
    ax.set_ylim(len(tab) - 0.5, -0.5)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    sk = [maks, max(maks // 2, 1), max(maks // 10, 1)]
    leg = [Line2D([], [], marker="o", ls="", mfc=BIRU[2], mec=LATAR, ms=2 * np.sqrt(besar * v / maks / np.pi), label=str(v)) for v in sk]
    ax.legend(handles=leg, title=t["luas"], loc="upper left", bbox_to_anchor=(1.01, 1), labelspacing=2.2, borderpad=1.2, handletextpad=2.2, alignment="left",
              fontsize=8.5, title_fontsize=8.5, labelcolor=TINTA)
    _bingkai(fig, t["judul_bubble"].format(n=len(d)), t["cat_bubble"])
    return [simpan(fig, Path(folder) / "bubble_tema.png", catatan)]


def semua(rt, pergi, segmen, form, bahasa, folder, catatan=None):
    """Seluruh diagram sintesis ke `folder`; yang datanya terlalu sedikit dilewati. Mengembalikan daftar path."""
    Path(folder).mkdir(parents=True, exist_ok=True)
    hasil = [*sankey_dampak(rt, form, bahasa, folder, catatan), *sankey_tema(segmen, bahasa, folder, catatan),
             *heatmap_desa(rt, form, bahasa, folder, catatan), *heatmap_kelompok(rt, form, bahasa, folder, catatan),
             *skor_dampak_diagram(rt, bahasa, folder, catatan), *konvergensi(rt, segmen, form, bahasa, folder, catatan),
             *waktu_pergi(rt, pergi, bahasa, folder, catatan), *bubble_tema(segmen, bahasa, folder, catatan)]
    return hasil
