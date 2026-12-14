"""Menaruh akar repo di sys.path agar `import ricd` jalan dari pytest."""

from ricd import config

# tes kualitatif memakai sesi tiruan, ditambahkan di samping sesi asli dari lokasi_sesi.csv (tidak memengaruhi run.py)
config.LOKASI_SESI.update({"FGD-Contoh-Bontoa": "Kabupaten Maros", "KII-Contoh-Maros": "Kabupaten Maros",
                               "FGD-Contoh-Tallo": "Kota Makassar", "KII-Contoh-Makassar": "Kota Makassar"})
