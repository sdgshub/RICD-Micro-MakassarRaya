# Instrumen KII dan FGD

Daftar pertanyaan lapangan sebagai data terstruktur, supaya analisis tematik merujuk ke pertanyaan asli. Teks pertanyaan disalin dari dokumen sumber tanpa diubah.

## Isi folder

| Berkas | Isi |
|---|---|
| `pertanyaan_fgd.csv` | 63 baris, instrumen `FGD` (Panduan FGD 51 baris, ToR FGD 12 baris) |
| `pertanyaan_kii.csv` | 70 baris: `KII_desa` 10, `KII_instansi` 16, `Kuesioner_KII` 44 |
| `codebook.csv` | 24 kode analisis, salinan codebook ditambah `topik_en` dan `definisi_en` |
| `sumber/` | Dokumen sumber apa adanya (acuan untuk uji teks persis) |

Dokumen di `sumber/`: `Panduan_FGD_Kekeringan.txt`, `ToR_FGD.txt`, `ToR_KII_Pemerintah_Desa.txt`, `ToR_Wawancara_Instansi.txt`, `Kuesioner_KII_Kekeringan.txt`, `codebook_kekeringan.csv`. Asalnya `Hasil Transkrip Turlap 10-12 Okt 2026/konteks/`.

Dibaca lewat `ricd/instrumen.py`: `baca_instrumen()`, `baca_codebook()`, `cakupan(segmen, instrumen)`.

## Kolom

- `instrumen`: `FGD`, `KII_desa`, `KII_instansi`, atau `Kuesioner_KII`.
- `bagian`: judul bagian atau subtema persis dari dokumen (Panduan dan Kuesioner: "BAGIAN C. ..."; ToR: "1. Pengalaman kolektif ...").
- `nomor`: nomor butir persis dari dokumen. Pertanyaan lanjutan memakai huruf (`20a`). Butir ToR tidak bernomor, jadi diberi urutan `subtema.butir` (`2.1`, `2.2`).
- `pertanyaan_id`: teks persis dari dokumen, termasuk tanda baca aslinya (butir 16 dan 24 Kuesioner memuat tanda pisah panjang dari dokumen).
- `pertanyaan_en`: terjemahan kerja bahasa Inggris. Bukan teks resmi. Acuan tetap teks Indonesia.
- `kode`: satu atau lebih kode `codebook.csv`, dipisah `; `. Kosong bila tidak ada yang cocok. Penautan ini penilaian peneliti, bukan bagian dokumen sumber; ubah bila tidak sesuai.
- `sumber`: nama berkas di `sumber/`.

## Hal yang perlu diketahui

- Butir ToR bukan kalimat tanya. `ToR_FGD`, `ToR_KII_Pemerintah_Desa`, dan `ToR_Wawancara_Instansi` hanya memuat butir "Ruang Lingkup" per subtema (topik yang digali), tanpa daftar pertanyaan. Butir itu dimasukkan apa adanya sebagai baris; instrumen `KII_desa` dan `KII_instansi` hanya terdiri dari butir seperti ini. Bagian Tujuan, Keluaran, dan lainnya di ToR tidak dimasukkan.
- Panduan FGD dan Kuesioner KII dimasukkan seluruhnya, termasuk butir administratif (persetujuan, rekaman, GPS, lokasi, nama petugas, profil peserta). Butir administratif tidak punya kode, kecuali profil peserta (`PROFIL`).
- Catatan untuk pencatat di bawah butir (misalnya "Catat definisi kekeringan ...", "Unggah foto ...", "Pilih jenis kelompok ...") bukan pertanyaan, jadi tidak dimasukkan. Satu pengecualian: "Kemudian susunlah sesuai urutan yang biasanya digunakan oleh keluarga." di bawah butir 20 Panduan FGD ditujukan ke peserta, jadi dimasukkan sebagai `20a`. Di Kobo form versi lebih baru kalimat ini menjadi `hint` butir 20.
- Pilihan jawaban (YA/TIDAK, Laki-laki/Perempuan) tidak dimasukkan sebagai baris.

## Cakupan (`cakupan`)

Per pertanyaan: `jumlah_fgd`, `jumlah_kii`, `jumlah_segmen` (jumlah segmen berkode yang memakai salah satu kode pertanyaan itu; segmen berkode ganda dihitung sekali), dan `status`:

- `tergali`: minimal satu segmen.
- `belum tergali`: tidak ada segmen.
- `tanpa kode`: pertanyaan tanpa kode (butir administratif), tidak bisa diukur. Status ini tambahan supaya butir administratif tidak tampak "belum tergali".

`status` dihitung dari gabungan FGD dan KII. Untuk bacaan lebih ketat (pertanyaan FGD hanya dihitung dari segmen FGD), pakai `jumlah_fgd` atau `jumlah_kii`. Karena satu kode bisa dipakai banyak pertanyaan, cakupan menunjukkan topik tergali, bukan bahwa pertanyaan itu ditanyakan satu per satu.

Kode `BAHAYA-LAIN` tidak tertaut ke pertanyaan mana pun (tidak ada pertanyaan tentang bahaya lain di dokumen). Kode `BARU-*` pada segmen tidak ada di codebook dan tidak ikut dihitung.

## Verifikasi hitungan

Dihitung terhadap dokumen sumber (diuji di `tests/test_instrumen.py`):

| Sumber | Butir di dokumen | Baris di CSV |
|---|---|---|
| `Panduan_FGD_Kekeringan.txt` | 50 bernomor (1 sampai 50) | 51 (50 ditambah `20a`) |
| `ToR_FGD.txt` | 6 subtema, 12 butir | 12 |
| `ToR_KII_Pemerintah_Desa.txt` | 5 subtema, 10 butir | 10 |
| `ToR_Wawancara_Instansi.txt` | 7 subtema, 16 butir | 16 |
| `Kuesioner_KII_Kekeringan.txt` | 44 bernomor (1 sampai 44) | 44 |

## Pembanding: Kobo form lama

Hanya untuk cek, bukan sumber. Dibandingkan per teks pertanyaan (huruf kecil, tanpa tanda baca).

- `RICD_Drought_KII_KoboForm_v2.xlsx`: 45 butir, Kuesioner 44. Ke-44 butir Kuesioner ada dengan teks sama. Selisih satu: Kobo menambah `q_waktu_wawancara` ("Hari/Tanggal/Waktu"); di dokumen hanya ada kolom "Tanggal" di baris penutup.
- `RICD_Drought_FGD_KoboForm.xlsx`: 24 butir, Panduan 50. Kobo ini versi lama dan jauh lebih pendek: tidak memuat butir 1 sampai 3, 5 sampai 12, 14, 20, 30, 31, 34 sampai 45, 49. Kobo memuat dua butir yang tidak ada di Panduan: `q_kondisi_pindah` ("Kondisi seperti apa yang dapat membuat warga pindah ke tempat lain?", di Panduan dipecah menjadi butir 30 dan 31) dan `q_upaya_kelompok` ("Apa yang dilakukan oleh kelompok Anda untuk mengurangi dampak kekeringan?", tidak ada di Panduan). Kedua butir itu sengaja tidak dimasukkan karena tidak ada di dokumen sumber.
- Pembanding tambahan di folder yang sama: `RICD_Drought_FGD_KoboForm (1).xlsx` (5 Okt) cocok dengan Panduan (selisih hanya `q_waktu_fgd`, grup peserta berulang `rpt_peserta`, dan `20a` yang menjadi hint). `RICD_Drought_KII_KoboForm.xlsx` (versi pertama) berisi pertanyaan bergaya FGD dan tidak cocok dengan Kuesioner KII.
