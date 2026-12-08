"""Pipeline survei rumah tangga RICD Micro-Level Drought Makassar Raya (Kobo form v4) + triangulasi KII/FGD.

    python run.py fetch       tarik submission baru dari Kobo (inkremental)
    python run.py analisis    periksa, seleksi 400 responden, lalu olah (API + data/raw/upload)
    python run.py semua       fetch lalu analisis
    python run.py status      selama turlap: status data dan olah semua yang bersedia, tanpa pembersihan/seleksi
                              (output/status/id, output/status/en)
    python run.py contoh      buat data contoh lalu analisis (uji tanpa Kobo)

Output per bahasa (output/id, output/en), dibagi per kategori:
    00_data_check  01_deskriptif  02_cross_section  03_tematik  04_triangulasi  05_lanjutan  06_regresi  07_uji_statistik
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

from ricd import (analysis, buku, buku_en, charts, label_en, clean, contoh, grafik_maju, instrumen, kobo, lanjutan, lanjutan_grafik, periksa, profil,
                  qualitative,
                  regresi, regresi_kurva, sejarah, silang_lanjut, sintesis, stakeholder, teknis, tematik_grafik, triangulasi, uji_data)
from ricd.config import BAHASA, OUT, PROC, ROOT, TANGGAL_MULAI
from ricd.form import TEKS, baca_form


def analisis(pakai_contoh=False, status=False):
    form = baca_form()
    subs = kobo.muat(contoh=pakai_contoh)
    if not pakai_contoh:  # aset Kobo sama dengan Bandung Raya: hanya submission sejak survei Makassar
        subs = [s for s in subs if str(s.get("_submission_time", "")) >= TANGGAL_MULAI]
    if not subs:
        sys.exit("Belum ada data. Jalankan 'python run.py fetch', taruh ekspor Kobo di data/raw/upload/, "
                 "atau coba 'python run.py contoh'.")

    # 1. ingestion -> tabel datar (masih memuat data pribadi, hanya dipakai di memori)
    rt, pergi = clean.ratakan(subs, form)
    # 2. pemeriksaan mutu dan seleksi responden final
    cek = periksa.periksa(rt, pergi, form)
    capaian = None
    if status:  # selama turlap: semua yang bersedia diolah, hasil pemeriksaan hanya dicatat, data/processed tidak ditimpa
        final = set(cek.loc[~cek["alasan_keluar"].str.contains("tidak_bersedia"), "_id"])
        if not pakai_contoh:  # progres turlap di README ikut diperbarui tiap status
            periksa.tulis_progres(*periksa.seleksi(cek), ROOT / "README.md")
    else:
        cek, capaian = periksa.seleksi(cek)
        final = set(cek.loc[cek["status"] == "final", "_id"])
    # 3. data bersih tanpa data pribadi
    rt_pub = analysis.pasang_bobot(clean.publik(rt[rt["_id"].isin(final)]), cek)  # bobot populasi angka gabungan (v7)
    pergi_pub = clean.publik(pergi[pergi["_id"].isin(final)])
    if not status:
        PROC.mkdir(parents=True, exist_ok=True)
        rt_pub.to_csv(PROC / "rumah_tangga_final.csv", index=False)
        pergi_pub.to_csv(PROC / "anggota_pergi_final.csv", index=False)
        cek.drop(columns=[c for c in cek.columns if c.startswith("_nama")], errors="ignore").to_csv(
            PROC / "status_responden.csv", index=False)
        if not pakai_contoh:
            periksa.tulis_progres(cek, capaian, ROOT / "README.md")

    segmen = qualitative.baca_segmen()
    teks = qualitative.teks_terbuka(rt_pub, form)
    with ProcessPoolExecutor(len(BAHASA)) as ex:  # satu chunk per bahasa, paralel
        list(ex.map(_olah, BAHASA, *([x] * len(BAHASA) for x in (status, pakai_contoh, form, cek, capaian, rt, rt_pub,
                                                                pergi_pub, segmen, teks))))

    if not (status or pakai_contoh):
        print(buku.buat())
        print(buku_en.buat())  # teks yang berubah tampil berbahasa Indonesia sampai diterjemahkan (ricd/buku_en.py)
    hitung = f"bersedia {len(final)}" if status else str(cek["status"].value_counts().to_dict())
    print(f"{datetime.now():%Y-%m-%d %H:%M} masuk {len(rt)}, {hitung}, {len(pergi_pub)} anggota pergi (diolah), "
          f"{len(segmen)} segmen KII/FGD -> {OUT / 'status' if status else OUT}")


def _olah(b, status, pakai_contoh, form, cek, capaian, rt, rt_pub, pergi_pub, segmen, teks):
    """Seluruh keluaran satu bahasa; id dan en tidak saling bergantung sehingga dijalankan paralel."""
    o, catatan = (OUT / "status" if status else OUT) / b, TEKS[b]["contoh"] if pakai_contoh else None
    if status:
        periksa.laporan_status(cek, rt, form, b, o / "00_status")
    else:
        periksa.laporan_mutu(cek, capaian, b, o / "00_data_check")
        teknis.semua(cek, rt, capaian, b, o / "00_data_check" / "grafik", catatan)
        uji_data.semua(rt_pub, cek, form, b, o / "07_uji_statistik", catatan)
    analysis.tulis_excel(analysis.deskriptif(rt_pub, form, b), o / "01_deskriptif" / "deskriptif.xlsx")
    charts.semua_diagram(rt_pub, form, b, o / "01_deskriptif" / "grafik", contoh=pakai_contoh,
                         folder_silang=o / "02_cross_section" / "grafik")
    charts.per_desa(rt_pub, form, b, o / "01_deskriptif" / "per_desa", contoh=pakai_contoh)
    profil.semua(rt_pub, b, o / "01_deskriptif" / "profil", catatan)
    sejarah.semua(rt_pub, b, o / "01_deskriptif" / "sejarah", catatan)
    analysis.tulis_silang(analysis.tabel_silang(rt_pub, form, b), o / "02_cross_section" / "cross_section.xlsx", b)
    silang_lanjut.semua(rt_pub, form, b, o / "02_cross_section" / "uji", catatan)
    qualitative.ringkasan_tematik(segmen, rt_pub, form, b, o / "03_tematik", contoh=pakai_contoh)
    stakeholder.semua(rt_pub, segmen, o / "08_stakeholder", catatan)
    tematik_grafik.semua(segmen, b, o / "03_tematik" / "grafik", catatan)
    analysis.tulis_excel({"cakupan": instrumen.cakupan(segmen, instrumen.baca_instrumen())},
                         o / "03_tematik" / "cakupan_pertanyaan.xlsx")
    if len(segmen):
        lanjutan.word_cloud(segmen["kutipan"], o / "03_tematik" / "wordcloud_kii_fgd.png", catatan=None)
    if len(teks):
        lanjutan.word_cloud(teks["jawaban"], o / "03_tematik" / "wordcloud_survei.png", catatan=catatan)
    tri = triangulasi.triangulasi(rt_pub, segmen, form, b)
    analysis.tulis_excel({"triangulasi": tri}, o / "04_triangulasi" / "triangulasi.xlsx")
    triangulasi.diagram_triangulasi(tri, b, o / "04_triangulasi" / "triangulasi.png", catatan)
    lanjutan.sankey_survei(rt_pub, pergi_pub, form, b, o / "05_lanjutan" / "sankey_survei.html")
    lanjutan.sankey_tema(segmen, b, o / "05_lanjutan" / "sankey_tema.html")
    lanjutan.jaringan_kode(segmen, b, o / "05_lanjutan" / "jaringan_kode")
    lanjutan_grafik.semua(rt_pub, pergi_pub, segmen, form, b, o / "05_lanjutan" / "grafik", catatan)
    sintesis.semua(rt_pub, pergi_pub, segmen, form, b, o / "05_lanjutan" / "sintesis", catatan)
    grafik_maju.semua(rt_pub, pergi_pub, segmen, form, b, o / "05_lanjutan" / "maju", catatan)
    regresi.semua(rt_pub, form, b, o / "06_regresi", catatan)
    regresi_kurva.semua(rt_pub, form, b, o / "06_regresi", catatan)
    if len(teks):
        lanjutan.jaringan_kata(teks["jawaban"], b, o / "05_lanjutan" / "jaringan_kata_survei")
    label_en.excel(o)  # label kategori Excel versi en; id hanya dipanen


if __name__ == "__main__":
    perintah = sys.argv[1] if len(sys.argv) > 1 else "semua"
    if perintah not in ("fetch", "analisis", "semua", "contoh", "status"):
        sys.exit(__doc__)
    if perintah in ("fetch", "semua"):
        print(kobo.sinkron())
    if perintah == "contoh":
        contoh.simpan_contoh()
    if perintah != "fetch":
        analisis(pakai_contoh=perintah == "contoh", status=perintah == "status")
