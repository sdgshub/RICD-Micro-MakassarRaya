"""Konfigurasi bersama. Nilai rahasia (token Kobo, path data kualitatif) dibaca dari .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

FORM = ROOT / "form" / "RICD_Drought_Household_Survey_KoboForm_v4.xlsx"
RAW = ROOT / "data" / "raw"            # submissions.json (API) dan upload/ (ekspor Kobo manual)
PROC = ROOT / "data" / "processed"     # tabel bersih tanpa data pribadi
OUT = ROOT / "output"                  # output/id dan output/en

KOBO_URL = os.getenv("KOBO_URL", "https://kf.kobotoolbox.org").rstrip("/")
KOBO_TOKEN = os.getenv("KOBO_TOKEN", "")
KOBO_ASSET_UID = os.getenv("KOBO_ASSET_UID", "")
# folder berisi "Kodifikasi*.xlsx" hasil olah notulen KII/FGD; default data/kualitatif
QUAL_DIRS = [ROOT / p for p in os.getenv("QUAL_DIRS", "data/kualitatif").split(os.pathsep) if p]  # path relatif = dari root repo

BAHASA = ("id", "en")
LABEL = {"id": "label::Bahasa Indonesia (id)", "en": "label::English (en)"}

# tidak pernah ditulis ke data/processed maupun output
PII = ["a_nama_responden", "a_enumerator", "a_coenumerator", "a_gps", "d_foto_rumah", "d_foto_kondisi",
       "d_foto_wawancara", "_geolocation", "_attachments", "_uuid", "_submitted_by", "meta/instanceID", "deviceid"]

# pemeriksaan dan seleksi responden (lihat ricd/periksa.py)
KUOTA = ROOT / "form" / "kuota_sampel.csv"   # target 420: Bontoa 5 desa x 40, Biringkanaya 5 kelurahan x 23, Tallo 5 kelurahan x 21, per desa x track x jenis kelamin (Sampling Makassar 420 HH, skenario Bontoa 200, v7)
TARGET_ANALISIS = 400                        # jumlah responden final yang dianalisis
MIN_KELENGKAPAN = 0.8                        # proporsi pertanyaan wajib terjawab
USIA_MIN, USIA_MAX = 18, 100  # di bawah 18 tidak valid (arahan 9 Des 2026)
WAJIB = ["q_grup_sampel", "a_desa", "a_kecamatan", "d_jenis_kelamin", "d_usia", "q_pernah_terdampak"]
TANGGAL_MULAI = "2026-11-20"                 # survei Makassar; submission sebelumnya (Bandung Raya) tidak dimuat

# salah ketik nama desa yang di bawah ambang kemiripan 0,85 (ejaan: huruf kecil tanpa spasi dan awalan "desa") -> desa kuota
ALIAS_DESA = {"tunimakaseang": "Tunikamaseang", "ampelake": "Ampekale", "tappibiring": "Tupabiring", "limbo": "Lembo",
              "paccarekkang": "Paccerakkang", "kemurahanpaccerakkang": "Paccerakkang"}  # Berua dan Pattalasang bukan sampel

# kecamatan lokasi kajian -> kabupaten/kota (isian a_kabupaten berupa teks bebas)
KECAMATAN_KABUPATEN = {"bontoa": "Kabupaten Maros", "biringkanaya": "Kota Makassar", "tallo": "Kota Makassar"}
# populasi (jiwa) per lokasi dan kabupaten/kota; sumber: Sampling Makassar 420 HH (BPS 2025). Dipakai untuk margin of error
# dan bobot populasi angka gabungan (v7: Bontoa 8.3% populasi tiga lokasi tetapi hampir separuh sampel)
POPULASI = {"Bontoa": 33163, "Biringkanaya": 217814, "Tallo": 148078, "Kabupaten Maros": 425791, "Kota Makassar": 1485077}

# grup sampel -> track desain survei (Data Collection: A = pernah pindah, B = tidak pindah)
TRACK = {"1": "A", "2": "A", "3": "A", "4": "B", "5": "B"}

# variabel pemotong analisis lintas kelompok (cross-section); nilai = kolom di tabel rumah tangga
POTONG = ["track", "q_grup_sampel", "kabupaten", "d_jenis_kelamin", "q_status_rt"]

# indikator utama yang dibuat diagram lintas kelompok (semua select_one tetap ditabulasi)
INDIKATOR_UTAMA = ["q_pernah_terdampak", "b_ganti_sumber_air", "b_beli_air", "b_pendapatan_rt", "b_hasil_panen_hilang",
                   "b_layanan_terganggu", "b_bantuan_cukup", "c_ada_pergi", "c_pindah_6h", "c_ingin_pindah",
                   "c_rencana_pindah"]

# jawaban yang dihitung "positif" untuk indikator persen; default {"ya"}
POSITIF = {"b_pendapatan_rt": {"agak_lebih_rendah", "jauh_lebih_rendah", "hampir_tidak_ada"},
           "b_hasil_panen_hilang": {"seperempat_setengah", "setengah_tigaperempat", "lebih_tigaperempat"},
           "b_bantuan_cukup": {"sebagian_besar", "sepenuhnya"}}

# triangulasi: kode codebook kualitatif -> indikator survei (persen positif per kabupaten)
TRIANGULASI = {
    "TEMPORAL": ["q_pernah_terdampak"],
    "SUMBER-AIR": ["b_ganti_sumber_air", "b_beli_air", "b_adapt_e", "b_adapt_k"],
    "DAMPAK-PENGHIDUPAN": ["b_pendapatan_rt", "b_hasil_panen_hilang", "b_layanan_terganggu"],
    "DAMPAK-PANGAN": ["b_adapt_a", "b_adapt_b", "b_adapt_c", "b_adapt_d"],
    "PRAKTIK": ["b_adapt_h", "b_adapt_j", "b_adapt_n", "b_adapt_o"],
    "BANTUAN": ["b_bantuan_cukup"],
    "MOBILITAS": ["c_ada_pergi", "c_pindah_6h", "c_ingin_pindah", "c_rencana_pindah"],
}

# sesi KII/FGD -> kabupaten/kota, untuk triangulasi per wilayah
# dibaca dari lokasi_sesi.csv (sesi,kabupaten) yang ditulis gabung.py folder Hasil Transkrip Makassar ke data/kualitatif
LOKASI_SESI = {r["sesi"]: r["kabupaten"] for d in QUAL_DIRS if (Path(d) / "lokasi_sesi.csv").exists()
               for r in __import__("csv").DictReader(open(Path(d) / "lokasi_sesi.csv", encoding="utf-8"))}

# kata kunci tematik untuk jawaban teks terbuka survei (pengodean otomatis awal, wajib dicek manusia)
KATA_KUNCI = {
    "SUMBER-AIR": ["sumur", "pdam", "mata air", "seke", "ledeng", "air hujan", "galon", "sab", "sumur bor", "cai"],
    "PEMBAGIAN-AIR": ["gilir", "bagi", "iuran", "antri", "selang"],
    "DAMPAK-PENGHIDUPAN": ["panen", "gagal", "penghasilan", "pendapatan", "kerja", "nganggur", "kebun", "sawah"],
    "DAMPAK-PANGAN": ["makan", "beras", "pangan", "lauk"],
    "DAMPAK-KESEHATAN": ["sakit", "batuk", "diare", "mandi", "sanitasi", "panas"],
    "BANTUAN": ["bantuan", "tangki", "dropping", "bpbd", "pemerintah", "csr"],
    "MOBILITAS": ["pindah", "merantau", "di luar", "migrasi", "pulang", "kota"],
    "PENYEBAB": ["kemarau", "hujan", "alih fungsi", "vila", "penduduk", "halodo"],
    "KELEMBAGAAN": ["rw", "rt", "desa", "kelurahan", "dinas", "pkk"],
    "HARAPAN": ["semoga", "harap", "ingin", "perbaikan", "dibangun"],
}

# kata yang dibuang dari word cloud dan frekuensi kata (Indonesia + partikel Sunda)
STOPWORDS = set("""rt rw banyak sekarang belum seperti nanti paling sendiri sama hanya mana sini mungkin tadi misalnya rata kayak gitu yang dan di ke dari ini itu dengan untuk pada ada tidak juga sudah saja atau karena jadi kalau
akan bisa lebih masih kami kita saya mereka ia dia nya pun lagi aja sih ya iya gitu kayak tapi namun agar supaya oleh
mah teh atuh wae we heeh euy nu jeung kana ka ti teu
enggak nggak gak ga nih kok banget tuh nah kan apa bu pak ee eh oh ah sama kalo udah emang memang terus lah dong deh oke baik
biasanya sampai satu tahun harus dalam punya dulu kemarin beberapa kemudian cuma terkait sana langsung berarti ibu salah
tahu dua situ lain bukan berapa mau hari pernah pasti saat sebetulnya cuman tetap kadang buat sebenarnya per agak si
hampir terjadi kebetulan semua ternyata begitu tiga maksudnya secara namanya setiap betul pas sekitar memberikan
termasuk aku sekali ketika sebagainya lima mulai bagaimana alhamdulillah selalu kali makanya puluh soalnya kayaknya
waktu dapat bikin selama antara akhirnya gini walaupun sehingga ribu masing adalah enam lihat sangat tiap juta
istilahnya suka banyaknya suatu bahwa gimana misalkan tersebut melakukan apalagi biasa empat ataupun sesuai kedua bilang
harusnya katanya lalu terutama kepada perlu pertama malah pengin sempat membuat berdasarkan ininya semuanya terlalu bagi
bapak sebagai yaitu tentang contoh boleh mempunyai adanya siapa apakah coba satunya contohnya selain delapan ngasih
sebelum itunya biar setelah menjadi loh lumayan khususnya para sampaikan berupa belas tujuh justru sedangkan kenapa
disini ingin yg sering jangan pengen no jl kel diri makin sejak sebelumnya""".split())  # isian lisan; baris akhir: kata fungsi, bilangan, keterangan umum (ditelaah 11 Nov 2026)
# kata wilayah dan nama lokasi sampel: mendominasi word cloud tanpa membawa isi kajian (permintaan user 12 Nov 2026)
STOPWORDS |= set("""agustus akhir allah an apabila april atas awal bagian bahasa bahkan bakal baru bawah bayangan beda belakang berkaitan
bersama bersangkutan berung besar bulan cara cerita cukup dasar depan desember detik dianggap dikarenakan dikasih
dikit dilakukan dilihat dirasa disebut el februari gede hal jam januari jarang jati jenis jg jika juli jumlah juni
karang kasih kata kebanyakan kecil kecuali kedepan kemana kembali kemungkinan kesini keterangan koma kurang lama
lanjut lewat luar macam malam mama maret masuk me mei melaksanakan melalui melihat membayangkan memiliki meng
mengalami menggunakan menit menitan meskipun milik minggu minimal misal mudahan nama narasumber nomor november oktober
orang otomatis pagi pakai pake pasir persen pihak ratus saling sampe sebulan sedang sedikit segi sehari sekian
sembilan seminggu semoga sepanjang september sepuluh seratus setahun setengah siang tanggal tau tempat tengah terakhir
terdapat tergantung terhadap tertentu tetapi tp ujung wangi""".split())  # putaran ketat 12 Nov 2026: kata sifat, keterangan, kata kerja umum, bulan
STOPWORDS |= set("bandung barat makassar maros sulawesi selatan sulsel kabupaten kab kota kecamatan kec wilayah daerah kelurahan provinsi".split())
STOPWORDS |= {w for b in open(KUOTA, encoding="utf-8").read().lower().splitlines()[1:] for x in b.split(",")[:3] for w in x.split()}
