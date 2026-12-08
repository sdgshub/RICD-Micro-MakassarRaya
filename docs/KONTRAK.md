# Kontrak antarmodul

Dipakai bersama oleh semua modul di `ricd/`. Ubah di sini dulu sebelum mengubah bentuk data.

## Sumber data mentah (`ricd/kobo.py`)

- `sinkron() -> dict` tarik submission baru dari Kobo API v2 (inkremental, berdasarkan `_submission_time`), gabung dengan `data/raw/submissions.json` berdasarkan `_id`, simpan kembali. Kembalikan `{"lama": n, "baru": n, "total": n}`.
- `baca_upload() -> list[dict]` baca ekspor Kobo manual di `data/raw/upload/*.xlsx|*.csv` (header XML, tanpa nama grup). Sheet `c_rep_pergi` (bila ada) digabung ke induknya lewat `_submission__id` atau `_parent_index`.
- `muat(contoh=False) -> list[dict]` gabungan API + upload tanpa duplikat `_id`. `contoh=True` membaca `data/raw/contoh_submissions.json`.
- Format satu submission sama dengan JSON Kobo: kunci boleh berawalan path grup (`grp_dampak/b_beli_air`); repeat `c_rep_pergi` berupa list of dict.

## Data contoh (`ricd/contoh.py`)

- `buat_contoh(form, n=440, seed=1, masalah=None) -> list[dict]` submission palsu berformat JSON Kobo (dengan path grup), semua tipe pertanyaan terisi, repeat 0 sampai 3 baris bila `c_ada_pergi == "ya"`, jawaban teks memuat kata dari `KATA_KUNCI`. Desa, kecamatan, `q_grup_sampel`, `d_jenis_kelamin` mengikuti sel `form/kuota_sampel.csv` (ejaan desa bervariasi), `start`/`end` berdurasi 15 sampai 60 menit. Bila `masalah` benar (default: hanya saat `n >= 420`) disisipkan 13 tidak bersedia, 5 duplikat, 4 durasi < 10 menit, 3 desa di luar lokasi, 2 usia tidak valid, 2 uji coba, hanya di sel yang masih menyisakan 400 final. Tulis ke `data/raw/contoh_submissions.json` lewat `simpan_contoh()`.

## Tabel bersih (`ricd/clean.py`)

`ratakan(subs, form) -> (rt, pergi)`:
- `rt`: satu baris per rumah tangga. Kolom = nama pertanyaan (tanpa path grup) berisi KODE pilihan (bukan label), `_id`, `_submission_time`. Kolom tambahan:
  - `kabupaten` dari `a_kecamatan` lewat `KECAMATAN_KABUPATEN` (fallback teks `a_kabupaten` yang dirapikan)
  - `track` dari `q_grup_sampel` lewat `TRACK`
  - select_multiple: kolom asli tetap (kode dipisah spasi) + dummy `"{q}__{kode}"` berisi 0/1 (NaN bila pertanyaan tidak dijawab)
  - integer dikonversi ke angka
- `pergi`: satu baris per anggota yang pergi (repeat), kolom `_id` (induk), `urutan`, lalu nama pertanyaan repeat.
- `publik(df) -> df` buang kolom `PII` dan meta Kobo selain `_id`, `_submission_time`. Hanya hasil `publik` yang boleh ditulis ke `data/processed` dan `output`.

## Pemeriksaan dan seleksi (`ricd/periksa.py`)

Input: `rt`, `pergi` dari `clean.ratakan` SEBELUM `publik` (butuh nama, `start`, `end`, `_uuid`). Keluaran tidak memuat nama atau enumerator.
- `baku_desa(teks, daftar) -> str | None` desa kuota paling mirip (difflib, cutoff 0.85).
- `periksa(rt, pergi, form) -> cek`: satu baris per `_id`: `_submission_time, desa_baku, kecamatan, track, jenis_kelamin, kelengkapan, durasi_menit, alasan_keluar, peringatan, status` (`valid`/`dikeluarkan`). Kode di `periksa.KELUAR` dan `periksa.PERINGATAN`, dipisah `"; "`. Penolak hanya diberi `tidak_bersedia` (alasan lain tidak bermakna untuk mereka).
- `kuota_sel(path, target) -> DataFrame` kuota 420 dan kuota 400 (largest remainder) per desa x track x jenis kelamin.
- `seleksi(cek, kuota_path, target) -> (cek, capaian)`: status `final`/`cadangan`/`dikeluarkan`, kolom `alasan_status`; `capaian` per sel: `kuota_420, kuota_400, masuk, valid, final, kurang`. Kelebihan sel mengisi sisa target desa yang sama; bila total masih di bawah `target`, cadangan terbaik desa lain menutupnya.
- `laporan_mutu(cek, capaian, bahasa, folder, catatan=None) -> (xlsx, png)` menulis `folder/data_check.xlsx` dan `folder/grafik/capaian_desa.png`.

## Analisis survei (`ricd/analysis.py`) dan diagram (`ricd/charts.py`)

Semua fungsi menerima `bahasa` ("id" atau "en") dan memakai `form.label_tanya`, `form.label_pilihan`, `form.TEKS`.
- `deskriptif(rt, form, bahasa) -> dict[str, DataFrame]` sheet: `frekuensi` (long: pertanyaan, pilihan, n, persen), `pilihan_ganda`, `numerik`, `adaptasi` (% ya per strategi b_adapt_*).
- `silang(rt, form, q, potong, bahasa) -> (jumlah, persen, p_chi2)`; persen per baris kelompok.
- `tabel_silang(rt, form, bahasa) -> dict[str, DataFrame]` semua select_one x setiap `POTONG`.
- `persen_positif(rt, q) -> float` sesuai `POSITIF` (default "ya").
- Diagram ditulis ke `output/{bahasa}/grafik/*.png`; judul memuat penanda `TEKS[bahasa]["contoh"]` bila `contoh=True`.

## Kualitatif dan triangulasi (`ricd/qualitative.py`, `ricd/triangulasi.py`)

- `baca_segmen(dirs=QUAL_DIRS) -> DataFrame` dari sheet "Segmen berkode" semua `Kodifikasi*.xlsx`: kolom `sesi, kode (satu per baris), kutipan, makna, jenis (KII/FGD), kabupaten, tema` (tema = `topik_analisis` dari sheet "Codebook"). Kosong (DataFrame tanpa baris) bila tidak ada file.
- Output gaya NVivo: matriks kode x sesi, ko-okurensi kode, frekuensi kata, word cloud (kualitatif dan teks terbuka survei).
- `teks_terbuka(rt, form) -> DataFrame` long: `_id, kabupaten, track, pertanyaan, jawaban, kode_otomatis` (dari `KATA_KUNCI`).
- `triangulasi(rt, segmen, form, bahasa) -> DataFrame` per kabupaten x kode di `TRIANGULASI`: indikator survei (persen positif, n), jumlah segmen kualitatif, sesi, contoh kutipan.

## Instrumen KII/FGD (`ricd/instrumen.py`, folder `instrumen/`)

- `baca_instrumen() -> DataFrame` gabungan `instrumen/pertanyaan_fgd.csv` dan `pertanyaan_kii.csv`: instrumen, bagian, nomor, pertanyaan_id (teks persis dokumen sumber), pertanyaan_en (terjemahan kerja), kode (kode codebook dipisah "; "), sumber.
- `baca_codebook() -> DataFrame` dari `instrumen/codebook.csv` (kode, topik_analisis, definisi, topik_en, definisi_en).
- `cakupan(segmen, instrumen) -> DataFrame` per pertanyaan: jumlah segmen KII/FGD untuk kodenya dan status tergali / belum tergali / tanpa kode.

## Analisis lanjutan (`ricd/lanjutan.py`)

- `sankey_survei(rt, pergi, form, bahasa, path_html)` alur `track -> q_grup_sampel -> c_alasan_kering -> c_tujuan` (rumah tangga dan anggota yang pergi), plotly HTML interaktif.
- `sankey_tema(segmen, bahasa, path_html)` alur `kabupaten -> jenis (KII/FGD) -> tema -> kode` dari segmen kualitatif.
- `jaringan_kode(segmen, bahasa, folder)` jaringan ko-okurensi kode (kode yang muncul pada segmen yang sama atau sesi yang sama), networkx: PNG + GraphML (dibuka di Gephi) + tabel sentralitas (degree, betweenness, komunitas).
- `jaringan_kata(teks_series, bahasa, folder)` jaringan kata yang muncul bersama dalam satu jawaban (setelah `STOPWORDS`), PNG + GraphML + tabel.
- `word_cloud(teks_series, path)` PNG, palet biru sekuensial.

## Gaya diagram

Pakai `ricd/gaya.py` (palet, rcParams, `simpan(fig, path, catatan)`).

matplotlib, PNG 200 dpi. Palet kategori urutan tetap: `#2a78d6 #eb6834 #1baf7a #eda100 #e87ba4 #008300 #6250d6 #e34948` (lolos validator dataviz; tiga warna terang wajib diberi label angka). Sekuensial biru `#cde2fb` sampai `#0d366b`. Tinta `#0b0b0b`, sekunder `#52514e`, sumbu `#898781`, grid `#e1e0d9`, latar `#fcfcfb`. Satu sumbu y saja; batang tipis dengan celah 2px warna latar; label angka di ujung batang; legenda untuk 2 seri atau lebih; teks tidak memakai warna seri.
