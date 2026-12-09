# Proses data survei: ingestion, pemeriksaan, pembersihan, seleksi

Target sampel 420 rumah tangga di 15 desa/kelurahan (Bontoa di Kabupaten Maros; Biringkanaya dan Tallo di Kota Makassar; Sampling Makassar 420 HH, v7). Yang dianalisis 400.

Selama turlap dipakai `run.py status`: semua submission yang bersedia diolah, hasil pemeriksaan hanya dicatat, belum ada yang dikeluarkan atau diseleksi. Pemeriksaan dan seleksi di bawah dijalankan dengan `run.py analisis` setelah turlap selesai. Semua ambang di bawah diatur di `ricd/config.py`.

```mermaid
flowchart TB
    A[Kobo API + ekspor manual] --> B[ingestion<br/>ratakan JSON, repeat jadi tabel anggota pergi]
    B --> C{pemeriksaan<br/>per submission}
    C -->|alasan keluar| D[dikeluarkan]
    C -->|lolos| E[valid<br/>peringatan dicatat]
    E --> F{seleksi per sel<br/>desa x track x jenis kelamin}
    F -->|dalam kuota 400| G[final]
    F -->|kuota sel penuh| H[cadangan]
    G --> I[buang data pribadi<br/>data/processed]
    I --> J[analisis]
```

## 1. Ingestion (`ricd/kobo.py`, `ricd/clean.py`)

- API Kobo v2 ditarik inkremental (`_submission_time >= waktu terakhir`), digabung ke arsip lokal berdasarkan `_id`. Submission yang diedit di Kobo menimpa versi lama.
- Ekspor Kobo manual di `data/raw/upload/` ikut dibaca; bila `_id` sama dengan data API, data API yang dipakai.
- JSON diratakan: satu baris per rumah tangga, repeat `c_rep_pergi` menjadi tabel anggota yang pergi. Pilihan disimpan sebagai kode, select_multiple dipecah ke kolom dummy, angka dikonversi.
- Kolom turunan: `kabupaten` (dari kecamatan), `track` (A = grup sampel 1 sampai 3, pernah pindah; B = grup 4 dan 5, tidak pindah).

## 2. Pemeriksaan (`ricd/periksa.py`)

Alasan keluar (submission tidak dipakai):

| Kode | Aturan |
|---|---|
| `tidak_bersedia` | `q_bersedia` = tidak |
| `uji_coba` | dikirim sebelum `TANGGAL_MULAI`, atau nama enumerator/responden memuat kata test, tes, coba |
| `duplikat` | `_uuid` sama, atau nama responden + desa + usia sama (yang paling lengkap lalu paling awal dipertahankan) |
| `di_luar_lokasi` | desa tidak cocok dengan 15 desa kuota (pencocokan ejaan longgar, ambang 0,85) |
| `wajib_kosong` | salah satu pertanyaan `WAJIB` kosong |
| `kelengkapan_rendah` | proporsi pertanyaan terjawab di bawah `MIN_KELENGKAPAN` (0,8) |
| `usia_tidak_valid` | `d_usia` di luar 18 sampai 100 |

Peringatan (submission tetap valid, dipakai sebagai urutan kualitas saat seleksi):

| Kode | Aturan |
|---|---|
| `art_tidak_wajar` | jumlah anggota rumah tangga di bawah 1 atau di atas 20 |
| `bulan_lebih_12` | bulan kekurangan air atau makanan lebih dari 12 |
| `biaya_air_ekstrem` | biaya air per bulan di atas Q3 + 3 x IQR |
| `track_tidak_konsisten` | track A tetapi tidak ada anggota pergi dan rumah tangga tidak pernah pindah |
| `jumlah_pergi_beda` | jumlah baris anggota pergi tidak sama dengan `c_jumlah_pergi` |
| `durasi_panjang` | durasi lebih dari 180 menit |

## 3. Seleksi 400 dari 420

1. Kuota 420 per sel (desa x track x jenis kelamin) diambil dari `form/kuota_sampel.csv` (Sampling Makassar 420 HH, v7: 60 sel, Bontoa 200, Biringkanaya 115, Tallo 105).
2. Kuota 400 per sel dihitung dengan skala 400/420 dan metode largest remainder, sama dengan metode di Sampling Design, sehingga totalnya tepat 400.
3. Di tiap sel, submission valid diurutkan: peringatan paling sedikit, kelengkapan tertinggi, lalu yang paling awal masuk. Urutan teratas sampai kuota sel menjadi `final`; sisanya `cadangan`.
4. Kelebihan di sel lain pada desa yang sama mengisi kekurangan sel sampai target desa tercapai.
5. Bila total final masih di bawah 400 (satu desa kurang), cadangan terbaik dari desa lain menutup sisanya, jadi total tetap 400. Margin kesalahan tiap lokasi tetap di bawah 10%.
6. Kekurangan per sel tetap dicatat di sheet capaian kuota supaya tim bisa menambah wawancara di sel itu.

## 4. Pembersihan dan output

- Hanya responden `final` yang dianalisis.
- Kolom pribadi (`PII` di config: nama, enumerator, GPS, foto, `_uuid`) dibuang sebelum apa pun ditulis ke `data/processed` dan `output`.
- `data/processed/status_responden.csv` mencatat status tiap `_id` (final, cadangan, dikeluarkan) beserta alasannya, tanpa nama.
- `output/{id,en}/00_data_check/data_check.xlsx` berisi ringkasan, status per responden, dan capaian kuota; `grafik/capaian_desa.png` membandingkan kuota 400 dengan jumlah final per desa.
