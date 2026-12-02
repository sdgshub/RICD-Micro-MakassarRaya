"""Baca XLSForm Kobo (form v4): metadata pertanyaan dan label pilihan dalam dua bahasa."""
import pandas as pd

from .config import FORM, LABEL

LEWATI = {"note", "start", "end", "today", "deviceid", "calculate"}

# teks antarmuka output (judul sumbu, nama sheet, dll.) dalam dua bahasa
TEKS = {
    "id": {"persen": "Persen responden (%)", "n": "Jumlah", "responden": "responden", "pilihan": "Pilihan",
           "pertanyaan": "Pertanyaan", "kode": "Kode", "tema": "Tema", "sesi": "Sesi", "segmen": "Jumlah segmen",
           "kabupaten": "Kabupaten/Kota", "indikator": "Indikator survei", "kutipan": "Contoh kutipan",
           "contoh": "DATA CONTOH, bukan hasil survei", "lainnya": "Lainnya", "ya": "Ya",
           "track": "Track sampel", "kata": "Kata", "frekuensi": "Frekuensi", "jawaban": "Jawaban",
           "survei": "Survei rumah tangga", "kualitatif": "KII dan FGD"},
    "en": {"persen": "Respondents (%)", "n": "Count", "responden": "respondents", "pilihan": "Option",
           "pertanyaan": "Question", "kode": "Code", "tema": "Theme", "sesi": "Session", "segmen": "Coded segments",
           "kabupaten": "Regency/City", "indikator": "Survey indicator", "kutipan": "Example quote",
           "contoh": "SAMPLE DATA, not survey results", "lainnya": "Other", "ya": "Yes",
           "track": "Sample track", "kata": "Word", "frekuensi": "Frequency", "jawaban": "Answer",
           "survei": "Household survey", "kualitatif": "KII and FGD"},
}


def baca_form(path=FORM):
    """Kembalikan {"tanya": {name: info}, "pilihan": {list: {kode: {"id": label, "en": label}}}, "repeat": set}.

    info = {"tipe", "daftar", "grup", "repeat", "label": {"id", "en"}}; urutan dict pilihan = urutan di form.
    """
    s = pd.read_excel(path, "survey").dropna(subset=["type"])
    c = pd.read_excel(path, "choices", keep_default_na=False)  # label "None" (en) jangan dibaca sebagai NaN
    c = c[c["list_name"] != ""]
    pilihan = {}
    for _, r in c.iterrows():
        pilihan.setdefault(r["list_name"], {})[str(r["name"])] = {b: str(r[LABEL[b]]) for b in LABEL}
    tanya, repeat, tumpuk = {}, set(), []
    for _, r in s.iterrows():
        jenis = str(r["type"]).split()
        if jenis[0] in ("begin_group", "begin_repeat"):
            tumpuk.append(r["name"])
            if jenis[0] == "begin_repeat":
                repeat.add(r["name"])
            continue
        if jenis[0] in ("end_group", "end_repeat"):
            tumpuk.pop()
            continue
        if jenis[0] in LEWATI:
            continue
        tanya[r["name"]] = {"tipe": jenis[0], "daftar": jenis[1] if len(jenis) > 1 else None,
                            "grup": tumpuk[0] if tumpuk else "", "repeat": next((g for g in tumpuk if g in repeat), None),
                            "label": {b: str(r[LABEL[b]]) for b in LABEL}}
    return {"tanya": tanya, "pilihan": pilihan, "repeat": repeat}


def label_tanya(form, q, bahasa):
    return form["tanya"][q]["label"][bahasa] if q in form["tanya"] else q


def label_pilihan(form, q, kode, bahasa):
    daftar = form["tanya"].get(q, {}).get("daftar")
    return form["pilihan"].get(daftar, {}).get(str(kode), {}).get(bahasa, str(kode))


def urutan(form, q):
    return list(form["pilihan"].get(form["tanya"][q]["daftar"], {}))
