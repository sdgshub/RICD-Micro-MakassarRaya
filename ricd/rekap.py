"""Rekap Word hasil analisis mikro Makassar Raya, satu berkas per bahasa, isi mengikuti notebook (ricd/buku.py) ditambah
ringkasan eksekutif, pendahuluan, penghubung antarbagian, keterangan gambar, penutup, dan lampiran semua grafik lain.

Grafik disematkan dari output/<bahasa>/ tanpa dikompres. Teks tambahan (dua bahasa) ditulis agent ke
data/rekap/teks.json; yang belum ada dilewati, sehingga rekap tetap bisa dibuat.

    python -m ricd.rekap potong   chunk per kelompok bagian -> logs/rekap/chunk_NN.json, bahan ringkasan -> logs/rekap/fakta.json
    python -m ricd.rekap gabung   gabungkan logs/rekap/*.out.json ke data/rekap/teks.json
    python -m ricd.rekap buat     tulis output/id dan output/en .docx
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

from . import buku, buku_en, label_en, profil
from .config import OUT, PROC, ROOT
from .form import baca_form, label_tanya

TEKS = ROOT / "data" / "rekap" / "teks.json"
KERJA = ROOT / "logs" / "rekap"
GAYA = ROOT.parent / "Makassar Raya" / "input" / "reference_style.docx"
RAPIKAN = ROOT.parent / "Makassar Raya" / "scripts" / "rapikan_docx.py"
NAMA = {"id": "Rekap Hasil - RICD Micro-Level Drought Analysis Makassar Raya.docx",
        "en": "Results Summary - RICD Micro-Level Drought Analysis Makassar Raya.docx"}
LEWATI = {"00_data_check/grafik/enumerator.png"}  # beban kerja enumerator: internal tim, tidak masuk rekap (22 Nov 2026)
KELOMPOK = [(1, 2), (3,), (4, 5), (6, 7), (8,), (9, 10), (11,)]  # bagian per chunk, sekitar 5.000 sampai 15.000 karakter
L = {"id": {"judul": "Rekap Hasil Analisis Mikro Kekeringan RICD", "sub": "Makassar Raya, Sulawesi Selatan. SDGs Hub UI untuk IOM Indonesia",
            "isi": "Daftar Isi", "ringkas": "Ringkasan eksekutif", "pendahuluan": "Pendahuluan", "penutup": "Penutup",
            "gambar": "Gambar", "lampiran": "Lampiran", "lamp_a": "Lampiran A. Grafik lain dari pipeline",
            "lamp_b": "Lampiran B. Daftar berkas keluaran", "folder": "Folder", "isi_folder": "Isi",
            "pengantar_a": "Lampiran ini memuat grafik yang tidak dibahas di badan rekap, supaya seluruh keluaran pipeline "
                           "dapat dilihat di satu tempat. Cara membacanya sama dengan grafik sejenis di badan rekap."},
     "en": {"judul": "Results Summary, RICD Micro-Level Drought Analysis", "sub": "Makassar Raya, South Sulawesi. SDGs Hub UI for IOM Indonesia",
            "isi": "Contents", "ringkas": "Executive summary", "pendahuluan": "Introduction", "penutup": "Conclusion",
            "gambar": "Figure", "lampiran": "Appendix", "lamp_a": "Appendix A. Other charts from the pipeline",
            "lamp_b": "Appendix B. List of output files", "folder": "Folder", "isi_folder": "Contents",
            "pengantar_a": "This appendix holds the charts that the body of the summary does not discuss, so that every "
                           "output of the pipeline can be seen in one place. They read like the similar charts in the body."}}
FOLDER = {  # (folder, isi id, isi en)
    "00_data_check": ("Pemeriksaan mutu data, status responden, grafik kuota dan durasi",
                      "Data quality checks, respondent status, quota and duration charts"),
    "01_deskriptif": ("Frekuensi tiap pertanyaan (deskriptif.xlsx), grafik total, per desa, dan profil responden",
                      "Frequencies for every question (deskriptif.xlsx), total, per-village and respondent profile charts"),
    "02_cross_section": ("Tabel silang dan uji (chi-kuadrat atau Fisher, p BH, Cramer's V), forest plot",
                         "Cross tables and tests (chi-square or Fisher, BH p, Cramer's V), forest plots"),
    "03_tematik": ("Matriks kode KII/FGD, ko-okurensi, frekuensi kata, word cloud, cakupan pertanyaan",
                   "KII/FGD code matrices, co-occurrence, word frequency, word clouds, question coverage"),
    "04_triangulasi": ("Triangulasi survei dan KII/FGD", "Survey and KII/FGD triangulation"),
    "05_lanjutan": ("Sankey interaktif (HTML), jaringan kode dan kata, sintesis, grafik multivariat",
                    "Interactive Sankey (HTML), code and word networks, synthesis, multivariate charts"),
    "06_regresi": ("Model regresi (regresi.xlsx), forest plot, kurva, ROC, diagnostik",
                   "Regression models (regresi.xlsx), forest plots, curves, ROC, diagnostics"),
    "07_uji_statistik": ("Sebaran, normalitas, uji beda, margin of error", "Distribution, normality, difference tests, margin of error"),
    "08_stakeholder": ("Pemetaan pemangku kepentingan dan actor network KII", "KII stakeholder mapping and actor network"),
}
DATA_CHECK = {"durasi": ("Durasi wawancara", "Interview duration"), "enumerator": ("Submission per enumerator", "Submissions per enumerator"),
              "kuota_sel": ("Capaian kuota per sel desa x track x jenis kelamin", "Quota achievement per village x track x gender cell"),
              "kurva_kumulatif": ("Kurva kumulatif submission", "Cumulative submission curve"),
              "peringatan": ("Peringatan pemeriksaan mutu data", "Data quality check warnings")}
LAIN = {"03_tematik/heatmap_auto.png": ("Kode otomatis jawaban terbuka survei menurut kabupaten/kota",
                                        "Automatic codes of open survey answers by regency/city"),
        "03_tematik/heatmap_kab.png": ("Kode KII/FGD menurut kabupaten/kota", "KII/FGD codes by regency/city"),
        "03_tematik/heatmap_koo.png": ("Matriks ko-okurensi kode KII/FGD", "KII/FGD code co-occurrence matrix"),
        "03_tematik/heatmap_sesi.png": ("Kode KII/FGD menurut sesi", "KII/FGD codes by session"),
        "05_lanjutan/jaringan_kata_survei/jaringan_kata.png": ("Jaringan kata jawaban terbuka survei", "Word network of open survey answers"),
        "05_lanjutan/jaringan_kode/jaringan_kode.png": ("Jaringan ko-okurensi kode KII/FGD", "KII/FGD code co-occurrence network"),
        "08_stakeholder/11_chord_relasi.png": ("Chord diagram relasi antaraktor kunci", "Chord diagram of relations among key actors"),
        "01_deskriptif/per_desa/grafik/desa_adaptasi.png": ("Strategi adaptasi menurut desa", "Adaptation strategies by village"),
        "08_stakeholder/01_peta_berlapis.png": ("Peta pemangku kepentingan berlapis: peran aktor dan dimensi RICD",
                                                "Layered stakeholder map: actor roles and RICD dimensions"),
        "08_stakeholder/09_alur_teknis.png": ("Alur permohonan dan penyaluran bantuan kekeringan, Kabupaten Bandung",
                                              "Drought assistance request and distribution flow, Bandung Regency"),
        "08_stakeholder/10_kerangka_kausal.png": ("Kerangka kausal kekeringan, koping, dan mobilitas",
                                                  "Causal framework of drought, coping and mobility"),
        "03_tematik/wordcloud_kii_fgd.png": ("Word cloud kutipan KII dan FGD", "Word cloud of KII and FGD quotes"),
        "03_tematik/wordcloud_survei.png": ("Word cloud jawaban terbuka survei", "Word cloud of open survey answers")}
POLA_SILANG = re.compile(r"(desa|silang)_.+|profil_\d+_(desa|track)")  # judul grafik ini hanya bunyi pertanyaan
POTONG = {"kabupaten": ("kabupaten/kota", "regency/city"), "track": ("track sampel", "sample track"),
          "q_grup_sampel": ("grup sampel", "sample group"), "q_status_rt": ("status dalam rumah tangga", "status in household"),
          "d_jenis_kelamin": ("jenis kelamin", "gender")}


def asal():
    """Teks Indonesia dan Inggris per kunci notebook (sama dengan notebook id dan en)."""
    return {"id": buku_en.asal(), "en": buku_en.teks()}


def judul_grafik():
    """{(bahasa, path relatif): keterangan} dari judul yang tertulis di grafik itu sendiri (label_en.JUDUL, saat RICD_PANEN)."""
    hasil = {}
    for baris in label_en.JUDUL.read_text().splitlines() if label_en.JUDUL.exists() else []:
        r = json.loads(baris)
        p = Path(r["path"])
        if "status" in p.parts or not {"id", "en"} & set(p.parts):
            continue
        b = "en" if "en" in p.parts else "id"
        rel = p.relative_to(OUT / b).as_posix() if p.is_absolute() else str(p).split(f"{b}/", 1)[-1]
        satu = lambda x: x.split("\n")[0].strip().rstrip(":")  # noqa: E731
        panel = list(dict.fromkeys(satu(x) for x in r["panel"]))
        ket = satu(r["utama"]) if r["utama"] else "; ".join(panel[:3]) + (
            (f" dan {len(panel) - 3} panel lain" if b == "id" else f" and {len(panel) - 3} other panels") if len(panel) > 3 else "")
        if ket:
            hasil[(b, rel)] = ket
    return hasil


def keterangan(rel, b, jg):
    if rel in LAIN or POLA_SILANG.fullmatch(Path(rel).stem):
        return keterangan_lain(rel, b)
    return jg.get((b, rel)) or keterangan_lain(rel, b)


def gambar_buku():
    return {png for b in buku.BAGIAN for png, _ in b["isi"] if png}


def keterangan_lain(rel, b):
    """Keterangan grafik lampiran dari nama berkas dan label pertanyaan Kobo; tanpa agent."""
    i = 0 if b == "id" else 1
    nama = Path(rel).stem
    if rel in LAIN:
        return LAIN[rel][i]
    if nama in DATA_CHECK:
        return DATA_CHECK[nama][i]
    form = baca_form()
    tanya = lambda q: f'"{label_tanya(form, q, b)}"' if label_tanya(form, q, b).endswith("?") else label_tanya(form, q, b)  # noqa: E731
    if m := re.fullmatch(r"(frek|desa)_(.+)", nama):
        return tanya(m[2]) + ((" menurut desa" if b == "id" else " by village") if m[1] == "desa" else "")
    if m := re.fullmatch(r"silang_(.+?)_(kabupaten|track|q_grup_sampel|q_status_rt|d_jenis_kelamin)", nama):
        return f"{tanya(m[1])} " + ("menurut " if b == "id" else "by ") + POTONG[m[2]][i]
    if m := re.fullmatch(r"profil_(\d+)_(desa|track)", nama):
        rt = pd.read_csv(PROC / "rumah_tangga_final.csv", low_memory=False)
        v = list(profil.profil(rt, b)[1])[int(m[1]) - 1]
        return f"{v} " + ("menurut " if b == "id" else "by ") + (("desa", "track sampel") if b == "id" else ("village", "sample track"))[m[2] == "track"]
    return nama.replace("_", " ")


def potong():
    """Chunk untuk agent penulis-rekap: tiap bagian dengan pengantar dan narasi tiap gambar (bahasa Indonesia)."""
    t = asal()["id"]
    KERJA.mkdir(parents=True, exist_ok=True)
    for i, kel in enumerate(KELOMPOK, 1):
        isi = [{"bagian": j, "judul": t[f"judul:{j}"], "pengantar": t[f"pengantar:{j}"],
                "sebelum": t.get(f"judul:{j - 1}"), "sesudah": t.get(f"judul:{j + 1}"),
                "gambar": [{"png": png, "teks": t[f]} for png, f in buku.BAGIAN[j - 1]["isi"]]} for j in kel]
        (KERJA / f"chunk_{i:02d}.json").write_text(json.dumps(isi, ensure_ascii=False, indent=1))
    d = buku.muat()
    s = d.cek["status"].value_counts()
    fakta = {"ringkas_data": t["ringkas"], "pembuka": buku.PEMBUKA, "final": int(s.get("final", 0)),
             "submission": len(d.cek), "segmen_kii_fgd": len(d.segmen), "sesi": sorted(d.segmen["sesi"].unique().tolist()),
             "bagian": [t[f"judul:{j}"] for j in range(1, len(buku.BAGIAN) + 1)]}
    (KERJA / "fakta.json").write_text(json.dumps(fakta, ensure_ascii=False, indent=1))
    return f"{len(KELOMPOK)} chunk -> {KERJA}"


def gabung():
    k = json.loads(TEKS.read_text()) if TEKS.exists() else {"bagian": {}, "gambar": {}}
    tolak = []
    for p in sorted(KERJA.glob("*.out.json")):
        o = json.loads(p.read_text())
        for kunci in ("bagian", "gambar"):
            for x, v in o.get(kunci, {}).items():
                if not (isinstance(v, dict) and {"id", "en"} <= set(v)):
                    tolak.append(f"{p.name} {kunci} {x}")
                elif kunci == "bagian" and buku_en.galat(json.dumps(v["id"]), json.dumps(v["en"])):
                    tolak.append(f"{p.name} bagian {x}: {buku_en.galat(json.dumps(v['id']), json.dumps(v['en']))}")
                else:
                    k[kunci][str(x)] = v
        for x in ("ringkas", "pendahuluan", "penutup"):
            if x in o:
                if buku_en.galat(o[x]["id"], o[x]["en"]):
                    tolak.append(f"{p.name} {x}: {buku_en.galat(o[x]['id'], o[x]['en'])}")
                else:
                    k[x] = o[x]
    TEKS.parent.mkdir(parents=True, exist_ok=True)
    TEKS.write_text(json.dumps(k, ensure_ascii=False, indent=1))
    return "\n".join(tolak + [f"{len(tolak)} ditolak; bagian {len(k['bagian'])}, gambar {len(k['gambar'])}"])


def _md(b):
    t, L_ = asal()[b], L[b]
    k = json.loads(TEKS.read_text()) if TEKS.exists() else {"bagian": {}, "gambar": {}}
    ambil = lambda x: label_en.wilayah(buku_en.kode(x)) if b == "en" else x  # noqa: E731
    jg = judul_grafik()
    o = []  # judul dan subjudul lewat metadata pandoc supaya tampil sebelum daftar isi
    for kunci in ("ringkas", "pendahuluan"):
        o.append(f"# {L_[kunci]}\n\n{ambil(k[kunci][b]) if kunci in k else ''}\n")
    for j, bag in enumerate(buku.BAGIAN, 1):
        kb = k["bagian"].get(str(j), {}).get(b, {})
        o.append(f"# {j}. {t[f'judul:{j}']}\n")
        if kb.get("penghubung"):
            o.append(ambil(kb["penghubung"]) + "\n")
        o.append(t[f"pengantar:{j}"] + "\n")
        for n, (png, f) in enumerate(bag["isi"], 1):
            if png and not (OUT / b / png).exists():
                continue  # grafik tidak ada (mis. KII belum dikode): narasinya hanya catatan kosong, tidak masuk rekap
            if png:
                ket = keterangan(png, b, jg)
                o.append(f"![{L_['gambar']} {j}.{n}. {ambil(ket)}]({png}){{width=16cm}}\n")
            o.append(t[f].replace("\n#", "\n####") + "\n")
        if kb.get("temuan"):
            o.append("**" + ("Poin kunci" if b == "id" else "Key points") + "**\n\n" + "\n".join(f"- {ambil(x)}" for x in kb["temuan"]) + "\n")
    o.append(f"# {L_['penutup']}\n\n{ambil(k['penutup'][b]) if 'penutup' in k else ''}\n")
    o.append(f"\\newpage\n\n# {L_['lamp_a']}\n\n{L_['pengantar_a']}\n")
    pakai, n = gambar_buku(), 0
    for p in sorted(x for x in (OUT / b).rglob("*.png") if x.relative_to(OUT / b).as_posix() not in pakai | LEWATI):
        n += 1
        rel = p.relative_to(OUT / b).as_posix()  # Windows: garis miring maju, sama dengan kunci BAGIAN dan LEWATI
        o.append(f"![{L_['gambar']} A.{n}. {keterangan(rel, b, jg)}]({rel}){{width=16cm}}\n")
    o.append(f"# {L_['lamp_b']}\n\n| {L_['folder']} | {L_['isi_folder']} | " + ("Berkas" if b == "id" else "Files") + " |\n|---|---|---|")
    for f, (a, e) in FOLDER.items():
        berkas = sorted({x.suffix for x in (OUT / b / f).rglob("*") if x.is_file() and x.suffix != ".DS_Store"})
        jumlah = sum(1 for x in (OUT / b / f).rglob("*") if x.is_file() and x.name != ".DS_Store")
        o.append(f"| `{f}` | {a if b == 'id' else e} | {jumlah} ({', '.join(s.lstrip('.') for s in berkas)}) |")
    return "\n".join(o) + "\n"


def isi_daftar(docx, judul):
    """Isi field daftar isi dengan judul bab (terbaca tanpa pembaruan) dan minta Word memperbarui nomor halaman saat dibuka.
    Isi zip lain disalin apa adanya, jadi gambar tidak berubah."""
    import zipfile
    from xml.sax.saxutils import escape
    sementara = docx.with_suffix(".tmp")
    with zipfile.ZipFile(docx) as zi, zipfile.ZipFile(sementara, "w") as zo:
        for it in zi.infolist():
            data = zi.read(it.filename)
            if it.filename == "word/document.xml":
                isi = "".join(f'<w:p><w:pPr><w:pStyle w:val="TOC1"/></w:pPr><w:r><w:t xml:space="preserve">{escape(j)}</w:t></w:r></w:p>'
                              for j in judul)
                lama = '<w:fldChar w:fldCharType="separate"/><w:fldChar w:fldCharType="end"/></w:r></w:p>'
                assert data.decode().count(lama) == 1, "field daftar isi pandoc berubah bentuk"
                data = data.decode().replace(lama, '<w:fldChar w:fldCharType="separate"/></w:r></w:p>' + isi +
                                             '<w:p><w:r><w:fldChar w:fldCharType="end"/></w:r></w:p>').encode()
            elif it.filename == "word/settings.xml" and b"updateFields" not in data:
                data = data.replace(b"</w:settings>", b'<w:updateFields w:val="true"/></w:settings>')
            zo.writestr(it, data)
    sementara.replace(docx)


def buat():
    hasil = []
    for b in ("id", "en"):
        md = KERJA / f"rekap_{b}.md"
        KERJA.mkdir(parents=True, exist_ok=True)
        md.write_text(_md(b))
        docx = OUT / b / NAMA[b]
        subprocess.run(["pandoc", str(md), "-o", str(docx), "--toc", "--toc-depth=1", "-M", f"toc-title={L[b]['isi']}",
                        "-M", f"title={L[b]['judul']}", "-M", f"subtitle={L[b]['sub']}",
                        "--reference-doc", str(GAYA), f"--resource-path={OUT / b}"], check=True)
        subprocess.run([sys.executable, str(RAPIKAN), str(docx)], check=True, capture_output=True)
        isi_daftar(docx, [x[2:] for x in md.read_text().splitlines() if x.startswith("# ")])
        hasil.append(str(docx))
    return "\n".join(hasil)


if __name__ == "__main__":
    perintah = {"potong": potong, "gabung": gabung, "buat": buat}.get("".join(sys.argv[1:2]))
    print(perintah() if perintah else __doc__)
