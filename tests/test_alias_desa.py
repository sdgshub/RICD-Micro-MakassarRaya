"""Alias salah ketik nama desa Makassar."""
from ricd.periksa import baku_desa

DAFTAR = ["Ampekale", "Tunikamaseang", "Tupabiring", "Buloa"]


def test_alias_dan_kemiripan():
    assert baku_desa("Desa Ampelake", DAFTAR) == "Ampekale"
    assert baku_desa("Tunimakaseang", DAFTAR) == "Tunikamaseang"
    assert baku_desa("Tappibiring", DAFTAR) == "Tupabiring"
    assert baku_desa("Tuppabiring", DAFTAR) == "Tupabiring"
    assert baku_desa("Pattalasang", DAFTAR) is None
