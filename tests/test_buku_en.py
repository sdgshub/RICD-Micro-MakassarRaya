"""Pagar terjemahan notebook Inggris: angka, em dash, dan tabel harus utuh."""
from ricd.buku_en import galat


def test_terjemahan_sah():
    assert galat("Sebanyak 45,2% (n = 181) dari 400 responden.", "In total, 45.2% (n = 181) of 400 respondents.") is None


def test_angka_berubah_ditolak():
    assert galat("Selisih 13 poin, p = 0.313.", "A difference of 31 points, p = 0.313.").startswith("angka berbeda")
    assert galat("Tiga desa: 12 dan 15.", "Three villages: 12.") is not None


def test_em_dash_dan_tabel():
    assert galat("Air habis.", "Water ran out — again.") == "memuat em dash"
    assert galat("a\n| x |\n| y |", "a\n| x |") == "jumlah baris tabel berbeda"
    assert galat("isi", "") == "kosong"
