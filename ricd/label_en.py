"""Label grafik bahasa Inggris: teks Indonesia yang tersisa di grafik output/en diganti per frasa lewat kamus
data/terjemahan/label_en.json. Dipanggil di titik simpan (gaya.simpan, Graphviz, Sankey HTML, word cloud), jadi
modul grafik tidak perlu diubah satu per satu.

Frasa = potongan teks di antara angka dan tanda baca, mis. "Kelembagaan (n = 392)" -> "Kelembagaan".

    RICD_PANEN=1 python run.py analisis   catat teks semua grafik ke logs/terjemahan/panen.jsonl
    python -m ricd.label_en potong        frasa yang sama persis di grafik id dan en dan belum di kamus -> chunk_label_NN.json
    python -m ricd.label_en gabung        simpan chunk_label_NN.en.json ke kamus
"""
import json
import os
import re
import sys
import textwrap

from .config import ROOT

KAMUS = ROOT / "data" / "terjemahan" / "label_en.json"
KERJA = ROOT / "logs" / "terjemahan"
PANEN = KERJA / "panen.jsonl"
JUDUL = KERJA / "judul.jsonl"
PISAH = re.compile(r"(\\n|-\s|\.\s|[\n()\[\]=%:;,/|+<>{}*#~–]|\d+(?:[.,]\d+)*|\s{2,})")
UKURAN = 250  # frasa per chunk
MENTAH = {"answer", "jawaban", "example quote", "contoh kutipan", "kutipan", "isian", "meaning", "makna"}  # kolom teks asli responden/informan
PENDEK = 60  # sel Excel yang diterjemahkan; lebih panjang = kutipan atau jawaban bebas, dibiarkan asli
_kamus = None


def kamus():
    global _kamus
    if _kamus is None:
        _kamus = json.loads(KAMUS.read_text()) if KAMUS.exists() else {}
    return _kamus


def en(path):
    return "en" in getattr(path, "parts", ())


def fragmen(s):
    return [k for k in (x.strip() for x in PISAH.split(str(s))) if sum(ch.isalpha() for ch in k) >= 2]


def teks(s):
    """Ganti tiap frasa yang ada di kamus; spasi di tepi frasa dipertahankan."""
    k = kamus()
    if not k or not isinstance(s, str):
        return s
    if "\n" in s and (utuh := next((u for u in _sambung(s.split("\n")) if u in k), None)):  # label sudah dibungkus: utuh, bungkus ulang
        return wilayah(textwrap.fill(k[utuh], max(map(len, s.splitlines())), break_long_words=False))
    out = []
    for x in PISAH.split(s):
        inti = x.strip()
        out.append(x.replace(inti, k[inti]) if inti in k else x)
    return wilayah("".join(out))


# nama wilayah di dalam nama instansi atau sesi (BPBD KBB, KII-Dinsos-KabBandung) tidak tertangkap kamus frasa
WILAYAH = [(r"\b(?:Kabupaten|Kab\.?) Bandung Barat\b|(?<![-\w(])KBB\b", "West Bandung Regency"),
           (r"\b(?:Kabupaten|Kab\.?) Bandung\b", "Bandung Regency"), (r"\bKota Bandung\b", "Bandung City"),
           (r"-KBB\b", "-WestBandungRegency"), (r"\bKabBandung\b", "BandungRegency"), (r"\bKotaBandung\b", "BandungCity"),
           (r"\b(Social Affairs Office|BPBD|DKPP) City\b", r"\1 Bandung City"),
           (r"\b(?:Kabupaten|Kab\.?) Maros\b", "Maros Regency"), (r"\bKota Makassar\b", "Makassar City")]


def wilayah(s):
    for a, b in WILAYAH:
        s = re.sub(a, b, s)
    return s



def _sambung(baris):
    """Semua cara menyambung baris label: spasi (batas kata) atau langsung (textwrap memotong kata panjang)."""
    if len(baris) == 1:
        return [baris[0].strip()]
    return [baris[0].strip() + p + r for r in _sambung(baris[1:]) for p in (" ", "")]


def panen(path, daftar):
    if os.environ.get("RICD_PANEN"):
        KERJA.mkdir(parents=True, exist_ok=True)
        with PANEN.open("a") as f:
            f.write(json.dumps({"path": str(path), "teks": [str(x) for x in daftar if str(x).strip()]}, ensure_ascii=False) + "\n")


def gambar(fig, path):
    """Panen teks figure matplotlib, lalu terjemahkan bila path di folder en."""
    from matplotlib.text import Text
    fig.canvas.draw()  # label sumbu kategori baru terisi setelah digambar
    sumbu = [(a, ax) for ax in fig.axes for a in (ax.xaxis, ax.yaxis)]
    centang = {id(t) for a, _ in sumbu for t in a.get_ticklabels()}
    lain = [t for t in fig.findobj(Text) if id(t) not in centang]
    panen(path, [t.get_text() for t in lain] + [t.get_text() for a, _ in sumbu for t in a.get_ticklabels()])
    if en(path) and kamus():
        for t in lain:
            if (b := teks(t.get_text())) != t.get_text():
                t.set_text(b)
        for a, _ in sumbu:
            lama = [t.get_text() for t in a.get_ticklabels()]
            baru = [teks(x) for x in lama]
            if baru != lama:  # set_text pada label centang tertimpa formatter saat digambar ulang
                a.set_ticks(a.get_ticklocs())
                a.set_ticklabels(baru)
    if os.environ.get("RICD_PANEN"):  # judul akhir (sudah diterjemahkan) untuk keterangan gambar di ricd/rekap.py
        panel = [j for ax in fig.axes for j in (ax.get_title(loc) for loc in ("left", "center", "right")) if j.strip()]
        with JUDUL.open("a") as f:
            f.write(json.dumps({"path": str(path), "utama": fig._suptitle.get_text() if fig._suptitle else "",
                                "panel": panel}, ensure_ascii=False) + "\n")


def dot(sumber, path):
    panen(path, re.findall(r'label="([^"]*)"', sumber))
    return re.sub(r'label="([^"]*)"', lambda m: f'label="{teks(m[1])}"', sumber) if en(path) else sumber


def plotly(fig, path):
    node = fig.data[0].node
    judul = [fig.layout.title.text or ""] + [a.text or "" for a in fig.layout.annotations]
    panen(path, list(node.label) + judul)
    if en(path):
        node.label = [teks(x) for x in node.label]
        fig.layout.title.text = teks(fig.layout.title.text)
        for a in fig.layout.annotations:
            a.text = teks(a.text)


def kata(frek, path):
    """Frekuensi kata word cloud: kata Indonesia diganti padanannya; kata yang jadi sama dijumlahkan."""
    panen(path, sorted(frek, key=frek.get, reverse=True)[:400])  # word cloud tampil 200 kata setelah padanan digabung
    if not en(path):
        return frek
    from wordcloud import STOPWORDS as HENTI_EN
    hasil = {}
    for w, n in frek.items():
        if (e := teks(w)).lower() not in HENTI_EN:  # padanan yang jadi kata fungsi Inggris (so, but, if) dibuang
            hasil[e] = hasil.get(e, 0) + n
    return hasil


def excel(folder):
    """Sel teks pendek di semua xlsx `folder`: dipanen, dan diterjemahkan bila folder en. Sel panjang (kutipan, jawaban bebas) tetap asli."""
    from openpyxl import load_workbook
    for p in sorted(folder.rglob("*.xlsx")):
        wb, isi = load_workbook(p), []
        for ws in wb.worksheets:
            mentah = {c.column for c in next(ws.iter_rows(max_row=1), ()) if str(c.value).strip().lower() in MENTAH}
            for baris in ws.iter_rows():
                for c in baris:
                    if isinstance(c.value, str) and len(c.value) <= PENDEK and c.column not in mentah:
                        isi.append(c.value)
                        if en(p) and kamus():
                            c.value = teks(c.value)
        panen(p, isi)
        if en(p):
            wb.save(p)


def potong():
    """Frasa yang muncul identik di grafik id dan pasangannya di en (artinya belum diterjemahkan)."""
    per = {}
    for baris in PANEN.read_text().splitlines():
        r = json.loads(baris)
        per.setdefault(r["path"], set()).update(f for s in r["teks"] for f in fragmen(s))
    k, frasa = kamus(), set()
    for p, isi in per.items():
        pid = p.replace(f"{os.sep}en{os.sep}", f"{os.sep}id{os.sep}")
        if pid != p:
            frasa |= {f for f in isi & per.get(pid, set()) if f not in k}
    for p in KERJA.glob("chunk_label_*.json"):
        p.unlink()
    frasa = sorted(frasa)
    for i in range(0, len(frasa), UKURAN):
        (KERJA / f"chunk_label_{i // UKURAN + 1:02d}.json").write_text(
            json.dumps(frasa[i:i + UKURAN], ensure_ascii=False, indent=0))
    return f"{len(frasa)} frasa belum diterjemahkan -> {-(-len(frasa) // UKURAN)} chunk di {KERJA}"


def gabung():
    k, tolak = dict(kamus()), []
    for p in sorted(KERJA.glob("chunk_label_*.en.json")):
        for a, b in json.loads(p.read_text()).items():
            if not isinstance(b, str) or "—" in b or re.findall(r"\d", a) != re.findall(r"\d", b):
                tolak.append(f"{p.name}: {a!r} -> {b!r}")
            else:  # padanan sama (nama tempat, kode) ikut disimpan supaya tidak ditanyakan lagi
                k[a] = b
    KAMUS.parent.mkdir(parents=True, exist_ok=True)
    KAMUS.write_text(json.dumps(dict(sorted(k.items())), ensure_ascii=False, indent=0))
    return "\n".join(tolak + [f"{len(tolak)} ditolak, kamus {len(k)} frasa"])


if __name__ == "__main__":
    perintah = {"potong": potong, "gabung": gabung}.get("".join(sys.argv[1:2]))
    print(perintah() if perintah else __doc__)
