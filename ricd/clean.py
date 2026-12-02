"""Ratakan submission Kobo (JSON bersarang) menjadi tabel rumah tangga dan tabel anggota yang pergi."""
import pandas as pd

from .config import KECAMATAN_KABUPATEN, KUOTA, PII, TRACK
from .form import urutan
from .periksa import baku_desa

META = {"start", "end", "today"}
_DESA_KEC = pd.read_csv(KUOTA).set_index("desa")["kecamatan"].str.lower().to_dict()


def _nama(k):
    return k.rsplit("/", 1)[-1]


def _kab_dari_kecamatan(v):
    """Kabupaten baku dari isian kecamatan; awalan "Kecamatan" diabaikan."""
    return KECAMATAN_KABUPATEN.get(" ".join(str(v).lower().replace("kecamatan", " ").split()))


def _kab_dari_desa(v):
    """Kabupaten baku lewat desa kuota, untuk isian kecamatan yang keliru (mis. "Bandung barat")."""
    return KECAMATAN_KABUPATEN.get(_DESA_KEC.get(baku_desa(v, _DESA_KEC)))


def ratakan(subs, form):
    tanya = form["tanya"]
    baris, anggota = [], []
    for s in subs:
        b = {}
        for k, v in s.items():
            n = _nama(k)
            if n in form["repeat"]:
                for u, r in enumerate(v if isinstance(v, list) else [], 1):
                    anggota.append({"_id": s["_id"], "urutan": u, **{_nama(kk): vv for kk, vv in r.items() if _nama(kk) in tanya}})
            else:
                b[n if n in tanya else k] = v  # kunci di luar form (meta Kobo) dibiarkan apa adanya
        baris.append(b)

    rt = pd.DataFrame(baris)
    kolom = ["_id", "_submission_time"] + [q for q, i in tanya.items() if not i["repeat"]]
    rt = rt.reindex(columns=kolom + [c for c in rt.columns if c not in kolom])  # kolom stabil walau pertanyaan tak pernah dijawab
    tambahan = {}
    for q, i in tanya.items():
        if i["tipe"] == "integer" and not i["repeat"]:
            rt[q] = pd.to_numeric(rt[q], errors="coerce")
        elif i["tipe"] == "select_multiple":
            isi = rt[q].map(lambda v: str(v).split() if pd.notna(v) else [])
            for k in urutan(form, q):
                tambahan[f"{q}__{k}"] = isi.map(lambda daftar: float(k in daftar)).where(isi.map(len) > 0)
    kec = rt["a_kecamatan"].map(_kab_dari_kecamatan)
    kab = rt["a_kabupaten"].map(lambda v: " ".join(str(v).split()).title() if pd.notna(v) else None)
    # isian kabupaten teks bebas ("Kita Bogor") hanya dipakai bila kecamatan dan desa sama-sama tidak dikenali
    tambahan["kabupaten"] = kec.fillna(rt["a_desa"].map(_kab_dari_desa)).fillna(kab)
    tambahan["desa"] = rt["a_desa"].map(lambda v: baku_desa(v, _DESA_KEC))  # nama desa kuota; None bila tak dikenali
    tambahan["track"] = rt["q_grup_sampel"].map(lambda v: TRACK.get(str(v)))
    rt = rt.assign(**tambahan)

    qr = [q for q, i in tanya.items() if i["repeat"]]
    pergi = pd.DataFrame(anggota).reindex(columns=["_id", "urutan"] + qr)
    for q in qr:
        if tanya[q]["tipe"] == "integer":
            pergi[q] = pd.to_numeric(pergi[q], errors="coerce")
    return rt, pergi


def publik(df):
    """Buang PII dan meta Kobo (kunci berpath, berawalan _) kecuali _id dan _submission_time."""
    buang = [c for c in df.columns
             if c in PII or c in META or "/" in c or (c.startswith("_") and c not in ("_id", "_submission_time"))]
    return df.drop(columns=buang)
