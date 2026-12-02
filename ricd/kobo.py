"""Sumber data mentah: Kobo API v2 (inkremental) dan ekspor manual di data/raw/upload."""
import json

import pandas as pd
import requests

from .config import KOBO_ASSET_UID, KOBO_TOKEN, KOBO_URL, RAW


def _arsip():
    f = RAW / "submissions.json"
    return json.loads(f.read_text("utf-8")) if f.exists() else []


def _tarik(sejak):
    """Semua submission dengan _submission_time > sejak (semua bila sejak kosong), mengikuti paginasi 'next'."""
    url = f"{KOBO_URL}/api/v2/assets/{KOBO_ASSET_UID}/data/"
    params = {"format": "json", "limit": 1000}
    if sejak:
        params["query"] = json.dumps({"_submission_time": {"$gte": sejak}})
    hasil = []
    while url:
        r = requests.get(url, params=params, headers={"Authorization": f"Token {KOBO_TOKEN}"}, timeout=60)
        r.raise_for_status()
        j = r.json()
        hasil += j["results"]
        url, params = j.get("next"), None  # URL 'next' sudah membawa query string lengkap
    return hasil


def sinkron():
    if not KOBO_TOKEN or not KOBO_ASSET_UID:
        raise RuntimeError("KOBO_TOKEN dan KOBO_ASSET_UID harus diisi di file .env (lihat .env.example).")
    lama = {str(s["_id"]): s for s in _arsip()}
    sejak = max((s["_submission_time"] for s in lama.values() if s.get("_submission_time")), default=None)
    n_lama = len(lama)
    for s in _tarik(sejak):
        lama[str(s["_id"])] = s  # submission yang diedit di Kobo menimpa salinan lama
    RAW.mkdir(parents=True, exist_ok=True)
    f = RAW / "submissions.json"
    sementara = f.with_name(f.name + ".tmp")  # tulis dulu, lalu rename: arsip tidak pernah setengah tertulis
    sementara.write_text(json.dumps(list(lama.values()), ensure_ascii=False), encoding="utf-8")
    sementara.replace(f)
    return {"lama": n_lama, "baru": len(lama) - n_lama, "total": len(lama)}


def _baris(df):
    return [{k: v for k, v in r.items() if pd.notna(v)} for r in df.to_dict("records")]


def baca_upload():
    """Ekspor Kobo manual (header XML). Tabel repeat dikenali dari _parent_index/_submission__id dan digabung ke induknya."""
    hasil = {}
    for f in sorted((RAW / "upload").glob("*")):
        if f.suffix.lower() == ".xlsx":
            tabel = pd.read_excel(f, sheet_name=None, dtype=str)
        elif f.suffix.lower() == ".csv":  # Kobo memakai ";" sebagai pemisah, jadi biarkan pandas menebak
            tabel = {f.stem: pd.read_csv(f, dtype=str, sep=None, engine="python", encoding="utf-8-sig")}
        else:
            continue
        anak = {n: d for n, d in tabel.items() if {"_parent_index", "_submission__id"} & set(d.columns)}
        induk = next((d for n, d in tabel.items() if n not in anak), None)
        if induk is None:
            continue
        if "_id" not in induk.columns:
            raise ValueError(f"{f.name}: kolom _id tidak ada, bukan ekspor Kobo yang utuh.")
        subs = _baris(induk)
        per_id = {s["_id"]: s for s in subs}
        per_idx = {s["_index"]: s for s in subs if "_index" in s}
        for nama, d in anak.items():
            for r in _baris(d):
                p = per_id.get(r.get("_submission__id")) or per_idx.get(r.get("_parent_index"))
                if p is not None:
                    p.setdefault(nama, []).append({k: v for k, v in r.items() if not k.startswith("_")})
        for s in subs:
            s["_id"] = int(s["_id"])
            hasil[s["_id"]] = s
    return list(hasil.values())


def muat(contoh=False):
    if contoh:
        return json.loads((RAW / "contoh_submissions.json").read_text("utf-8"))
    gabung = {}
    for s in baca_upload() + _arsip():  # API terakhir supaya menang atas ekspor manual
        gabung[str(s["_id"])] = s
    return list(gabung.values())
