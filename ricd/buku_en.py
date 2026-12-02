"""Notebook analisis berbahasa Inggris (output/en/analisis_mikro.ipynb), terjemahan dari notebook Indonesia.

Teks Indonesia dihitung dari data oleh ricd/narasi_*.py; di sini teks itu dipotong per chunk, diterjemahkan oleh agent
`penerjemah-buku` secara paralel, lalu disimpan di data/terjemahan/buku_en.json dengan sidik teks asalnya. Teks yang
berubah setelah data baru tampil dalam bahasa Indonesia dengan catatan sampai chunk-nya diterjemahkan ulang.

    python -m ricd.buku_en potong    tulis chunk teks yang belum diterjemahkan ke logs/terjemahan/chunk_NN.json
    python -m ricd.buku_en gabung    periksa chunk_NN.en.json, simpan yang lolos, lalu buat notebook
    python -m ricd.buku_en buat      buat notebook dari terjemahan yang ada
"""
import hashlib
import json
import re
import sys
from collections import Counter

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

from . import buku, label_en
from .config import OUT, ROOT

FOLDER = OUT / "en"
KAMUS = ROOT / "data" / "terjemahan" / "buku_en.json"
KERJA = ROOT / "logs" / "terjemahan"
UKURAN = 12000  # karakter per chunk: cukup kecil untuk satu agent, cukup besar supaya jumlah agent sedikit
TUNDA = "*Translation pending: this text changed after the latest data update and is shown in Indonesian.*\n\n"
MUAT = """from ricd import buku, buku_en
D = buku.muat(buku_en.FOLDER)
T = buku_en.teks()
buku.tulis(T['ringkas'])"""


def asal():
    """Teks Indonesia per kunci, urut seperti notebook: pembuka, ringkas, judul:i, pengantar:i, lalu nama fungsi narasi."""
    nb = nbformat.read(OUT / "id" / buku.BUKU, as_version=4)
    keluaran = {}
    for c in nb.cells:
        m = re.search(r"buku\.tulis\((.+)\(D\)\)", c.source) if c.cell_type == "code" else None
        if m:
            keluaran[m.group(1)] = "".join(o["data"]["text/markdown"] for o in c.outputs
                                           if "text/markdown" in o.get("data", {}))
    t = {"pembuka": buku.PEMBUKA, "daftar_isi": "Daftar isi", "kembali": "Kembali ke daftar isi",
         "ringkas": keluaran["buku.ringkas"]}
    for i, b in enumerate(buku.BAGIAN, 1):
        t[f"judul:{i}"], t[f"pengantar:{i}"] = b["judul"], b["pengantar"]
        for _, fungsi in b["isi"]:
            t[fungsi] = keluaran[fungsi]
    return t


def sidik(teks):
    return hashlib.sha1(teks.encode()).hexdigest()[:12]


def kamus():
    return json.loads(KAMUS.read_text()) if KAMUS.exists() else {}


def basi(t=None, k=None):
    """Kunci yang belum punya terjemahan untuk teks Indonesia saat ini."""
    t, k = t or asal(), kamus() if k is None else k
    return [x for x in t if k.get(x, {}).get("id") != sidik(t[x])]


def teks():
    """Teks Inggris per kunci; yang belum diterjemahkan memakai teks Indonesia dengan catatan."""
    t, k = asal(), kamus()
    lama = set(basi(t, k))
    return {x: (t[x] if len(t[x]) < 60 else TUNDA + t[x]) if x in lama else label_en.wilayah(kode(k[x]["en"])) for x in t}


def kode(s):
    """Kode tema huruf besar (SUMBER-AIR) diganti padanan di kamus label, supaya sama dengan grafik."""
    lab = label_en.kamus()
    return re.sub(r"\b[A-Z]{2,}(?:-[A-Z]+)*\b", lambda m: lab[m[0]] if lab.get(m[0], "").isupper() else m[0], s)


def _angka(s):
    # koma desimal disamakan dengan titik; angka di dalam kata (mis. nama variabel b1) ikut dihitung di dua sisi
    return Counter(a.replace(",", ".") for a in re.findall(r"\d+(?:[.,]\d+)*", s))


def galat(id_, en):
    """Alasan terjemahan ditolak, atau None. Pagar terhadap angka yang berubah, bukan penilaian mutu bahasa."""
    if not isinstance(en, str) or not en.strip():
        return "kosong"
    if _angka(id_) != _angka(en):
        beda = (_angka(id_) - _angka(en)) + (_angka(en) - _angka(id_))
        return f"angka berbeda: {sorted(beda)[:8]}"
    if "—" in en:
        return "memuat em dash"
    if id_.count("\n|") != en.count("\n|"):
        return "jumlah baris tabel berbeda"
    return None


def potong():
    t = asal()
    KERJA.mkdir(parents=True, exist_ok=True)
    for p in KERJA.glob("chunk_[0-9]*.json"):
        p.unlink()
    chunk, isi = [], {}
    for x in basi(t):
        if isi and sum(map(len, isi.values())) + len(t[x]) > UKURAN:
            chunk.append(isi)
            isi = {}
        isi[x] = t[x]
    chunk += [isi] if isi else []
    for i, isi in enumerate(chunk, 1):
        (KERJA / f"chunk_{i:02d}.json").write_text(json.dumps(isi, ensure_ascii=False, indent=1))
    return f"{len(chunk)} chunk, {sum(map(len, chunk))} teks belum diterjemahkan -> {KERJA}"


def gabung():
    t, k, tolak = asal(), kamus(), []
    for p in sorted(KERJA.glob("chunk_[0-9]*.en.json")):
        for x, en in json.loads(p.read_text()).items():
            if isinstance(en, str):  # titik ribuan rupiah dibaca desimal oleh pembaca Inggris
                en = re.sub(r"(Rp ?\d{1,3})((?:\.\d{3})+)\b", lambda m: m[1] + m[2].replace(".", ","), en)
            g = "kunci tidak dikenal" if x not in t else galat(t[x], en)
            if g:
                tolak.append(f"{p.name} {x}: {g}")
            else:
                k[x] = {"id": sidik(t[x]), "en": en}
    KAMUS.parent.mkdir(parents=True, exist_ok=True)
    KAMUS.write_text(json.dumps({x: k[x] for x in t if x in k}, ensure_ascii=False, indent=1))  # kunci usang dibuang
    return "\n".join(tolak + [f"{len(tolak)} ditolak, {len(basi(t, k))} dari {len(t)} teks belum diterjemahkan"])


def buat():
    """Tulis dan jalankan notebook Inggris: grafik dari output/en, teks dari kamus terjemahan."""
    T = teks()
    isi = "\n".join(f"{i}. [{T[f'judul:{i}']}](#section-{i})" for i in range(1, len(buku.BAGIAN) + 1))
    c = [new_markdown_cell(f'{T["pembuka"]}\n\n<a id="contents"></a>\n## {T["daftar_isi"]}\n\n{isi}'), new_code_cell(MUAT)]
    for i, b in enumerate(buku.BAGIAN, 1):
        c.append(new_markdown_cell(f'<a id="section-{i}"></a>\n## {i}. {T[f"judul:{i}"]}\n\n[{T["kembali"]}](#contents)'
                                   f'\n\n{T[f"pengantar:{i}"]}'))
        for png, fungsi in b["isi"]:
            c.append(new_code_cell("\n".join(([f"buku.lihat(D, {png!r})"] if png else []) + [f"buku.tulis(T[{fungsi!r}])"])))
    nb = new_notebook(cells=c, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                        "language": "python"}})
    NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    nbformat.write(nb, FOLDER / buku.BUKU)
    n = len(basi())
    return f"{FOLDER / buku.BUKU}" + (f" ({n} teks belum diterjemahkan: python -m ricd.buku_en potong)" if n else "")


if __name__ == "__main__":
    perintah = {"potong": potong, "gabung": lambda: gabung() + "\n" + buat(), "buat": buat}.get("".join(sys.argv[1:2]))
    print(perintah() if perintah else __doc__)
