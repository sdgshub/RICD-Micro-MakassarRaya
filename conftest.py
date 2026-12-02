"""Menaruh akar repo di sys.path agar `import ricd` jalan dari pytest."""

from ricd import config

# sesi KII/FGD Makassar belum dikode; tes kualitatif memakai sesi tiruan (tidak memengaruhi run.py)
if not config.LOKASI_SESI:
    config.LOKASI_SESI.update({"FGD-Contoh-Bontoa": "Kabupaten Maros", "KII-Contoh-Maros": "Kabupaten Maros",
                               "FGD-Contoh-Tallo": "Kota Makassar", "KII-Contoh-Makassar": "Kota Makassar"})
