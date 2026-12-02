"""Uji alur data: contoh -> ratakan -> publik, baca_upload dari xlsx, dan sinkron dengan requests yang di-mock."""
import json

import pandas as pd
import pytest
import requests

from ricd import clean, contoh, kobo
from ricd.config import KATA_KUNCI, KECAMATAN_KABUPATEN, PII
from ricd.form import baca_form, urutan

N = 120


@pytest.fixture(scope="module")
def form():
    return baca_form()


@pytest.fixture(scope="module")
def subs(form):
    return contoh.buat_contoh(form, n=N, seed=1)


@pytest.fixture(scope="module")
def tabel(subs, form):
    return clean.ratakan(subs, form)


@pytest.fixture
def raw(tmp_path, monkeypatch):
    """RAW sementara + kredensial Kobo palsu, supaya tes tidak menyentuh data/raw maupun .env."""
    for modul in (kobo, contoh):
        monkeypatch.setattr(modul, "RAW", tmp_path)
    monkeypatch.setattr(kobo, "KOBO_URL", "https://kobo.test")
    monkeypatch.setattr(kobo, "KOBO_TOKEN", "rahasia")
    monkeypatch.setattr(kobo, "KOBO_ASSET_UID", "aUID")
    return tmp_path


def test_contoh_berformat_kobo(subs, form):
    assert len(subs) == N and len({s["_id"] for s in subs}) == N
    assert contoh.buat_contoh(form, 5, 1) == subs[:5]  # seed sama, hasil sama
    assert contoh.buat_contoh(form, 5, 2) != subs[:5]
    assert any("grp_dampak/b_beli_air" in s for s in subs)
    assert all(s["grp_petugas/a_kecamatan"].strip().lower() in KECAMATAN_KABUPATEN for s in subs)
    baris = [(s, r) for s in subs for r in s.get("grp_migrasi/c_rep_pergi", [])]
    assert baris and all(len(s["grp_migrasi/c_rep_pergi"]) <= 3 and s["grp_migrasi/c_ada_pergi"] == "ya" for s, _ in baris)
    assert all("grp_migrasi/c_rep_pergi/c_jk" in r for _, r in baris)
    kata = {w for ws in KATA_KUNCI.values() for w in ws}
    teks = [s["grp_bantuan/b_keadilan_air"].lower() for s in subs if "grp_bantuan/b_keadilan_air" in s]
    assert teks and all(any(w in t for w in kata) for t in teks)
    assert all(isinstance(s["_geolocation"], list) for s in subs)
    assert all(s["_attachments"] for s in subs if s["grp_pengantar/q_bersedia"] == "ya")


def test_ratakan(tabel, subs, form):
    rt, pergi = tabel
    assert len(rt) == N
    assert len(pergi) == sum(len(s.get("grp_migrasi/c_rep_pergi", [])) for s in subs) > 0
    assert {"b_beli_air", "c_ada_pergi", "_id", "_submission_time"} <= set(rt.columns)
    assert "grp_dampak/b_beli_air" not in rt.columns and "c_rep_pergi" not in rt.columns
    assert set(rt.b_beli_air.dropna()) <= {"ya", "tidak"}
    assert pd.api.types.is_numeric_dtype(rt.d_usia) and rt.d_usia.dropna().between(18, 80).all()
    assert list(pergi.columns[:2]) == ["_id", "urutan"] and "c_jk" in pergi.columns
    assert set(pergi._id) <= set(rt._id) and pergi.urutan.min() == 1
    assert pd.api.types.is_numeric_dtype(pergi.c_usia_pergi)


def test_dummy_select_multiple(tabel, form):
    rt, _ = tabel
    multi = [q for q, i in form["tanya"].items() if i["tipe"] == "select_multiple"]
    assert len(multi) == 3
    for q in multi:
        for kode in urutan(form, q):
            d = rt[f"{q}__{kode}"]
            assert set(d.dropna()) <= {0.0, 1.0}
            assert d.notna().equals(rt[q].notna())  # NaN hanya bila pertanyaan tidak dijawab
            ada = rt[q].dropna().str.split().map(lambda daftar: kode in daftar)
            assert (d.dropna() == ada.astype(float)).all()
    assert rt["b_bantuan_diterima__truk_air"].sum() > 0


def test_track_dan_kabupaten(tabel):
    rt, _ = tabel
    assert rt.kabupaten.notna().all()
    assert set(rt.kabupaten) <= set(KECAMATAN_KABUPATEN.values())
    setuju = rt.q_bersedia == "ya"
    assert rt.loc[setuju, "track"].isin(["A", "B"]).all()
    assert (rt.loc[rt.q_grup_sampel.isin(["1", "2", "3"]), "track"] == "A").all()
    assert (rt.loc[rt.q_grup_sampel.isin(["4", "5"]), "track"] == "B").all()


def test_publik_membuang_pii(tabel):
    rt, pergi = tabel
    ada = set(PII) & set(rt.columns)
    assert {"a_nama_responden", "a_gps", "_geolocation", "_attachments"} <= ada  # bukan lulus karena kosong
    pub = clean.publik(rt)
    assert not set(PII) & set(pub.columns)
    assert not [c for c in pub.columns if c.startswith("_") and c not in ("_id", "_submission_time")]
    assert not [c for c in pub.columns if "/" in c]
    assert {"_id", "_submission_time", "kabupaten", "track", "b_bantuan_diterima__truk_air", "d_usia"} <= set(pub.columns)
    assert list(clean.publik(pergi).columns) == list(pergi.columns)


def test_ratakan_hanya_repeat_dari_form(form):
    s = {"_id": 7, "_submission_time": "2026-09-01T01:00:00", "grp_petugas/a_kecamatan": "Bontoa",
         "grp_identitas/q_grup_sampel": "4", "grp_dampak/b_biaya_air": "25000",
         "grp_migrasi/c_rep_pergi": [{"grp_migrasi/c_rep_pergi/c_jk": "perempuan", "grp_migrasi/c_rep_pergi/c_usia_pergi": "21"}],
         "_attachments": [{"filename": "a.jpg"}], "_geolocation": [-6.8, 107.6]}
    rt, pergi = clean.ratakan([s], form)
    assert len(rt) == 1 and len(pergi) == 1
    assert rt.loc[0, "kabupaten"] == "Kabupaten Maros" and rt.loc[0, "track"] == "B" and rt.loc[0, "b_biaya_air"] == 25000
    assert pergi.loc[0, ["_id", "urutan", "c_jk", "c_usia_pergi"]].tolist() == [7, 1, "perempuan", 21]
    rt0, pergi0 = clean.ratakan([], form)
    assert rt0.empty and pergi0.empty and "c_jk" in pergi0.columns


def test_baca_upload_xlsx(raw, form):
    up = raw / "upload"
    up.mkdir()
    with pd.ExcelWriter(up / "a.xlsx") as w:  # ekspor baru: repeat terhubung lewat _submission__id
        pd.DataFrame({"_id": [101, 102], "_index": [1, 2], "_submission_time": ["2026-09-01T01:00:00"] * 2,
                      "a_kecamatan": ["Tallo", "Bontoa"], "q_grup_sampel": [1, 4], "c_ada_pergi": ["ya", "tidak"],
                      "b_bantuan_diterima": ["truk_air pinjaman", None]}).to_excel(w, sheet_name="RICD", index=False)
        pd.DataFrame({"_index": [1, 2, 3], "_parent_table_name": ["RICD"] * 3, "_parent_index": [1, 1, 2],
                      "_submission__id": [101, 101, 102], "c_jk": ["laki_laki", "perempuan", "laki_laki"],
                      "c_usia_pergi": [30, 25, 40], "c_tujuan": ["kecamatan_lain", None, "luar_negeri"]}
                     ).to_excel(w, sheet_name="c_rep_pergi", index=False)
    with pd.ExcelWriter(up / "b.xlsx") as w:  # ekspor lama: hanya _parent_index
        pd.DataFrame({"_id": [103], "_index": [1], "_submission_time": ["2026-09-02T01:00:00"], "a_kecamatan": ["Kecamatan Tallo"],
                      "q_grup_sampel": [2], "c_ada_pergi": ["ya"]}).to_excel(w, sheet_name="RICD", index=False)
        pd.DataFrame({"_index": [1], "_parent_index": [1], "c_jk": ["perempuan"], "c_usia_pergi": [19]}
                     ).to_excel(w, sheet_name="c_rep_pergi", index=False)
    (up / "catatan.txt").write_text("bukan data")

    hasil = {s["_id"]: s for s in kobo.baca_upload()}
    assert set(hasil) == {101, 102, 103}
    assert hasil[101]["c_rep_pergi"] == [{"c_jk": "laki_laki", "c_usia_pergi": "30", "c_tujuan": "kecamatan_lain"},
                                         {"c_jk": "perempuan", "c_usia_pergi": "25"}]  # sel kosong dibuang
    assert hasil[102]["c_rep_pergi"][0]["c_tujuan"] == "luar_negeri"
    assert hasil[103]["c_rep_pergi"] == [{"c_jk": "perempuan", "c_usia_pergi": "19"}]
    assert "b_bantuan_diterima" not in hasil[102]

    assert [s["_id"] for s in kobo.muat()] == [101, 102, 103]
    rt, pergi = clean.ratakan(kobo.muat(), form)
    assert rt.set_index("_id").track.to_dict() == {101: "A", 102: "B", 103: "A"}
    assert rt.set_index("_id").kabupaten.to_dict() == {101: "Kota Makassar", 102: "Kabupaten Maros", 103: "Kota Makassar"}
    assert len(pergi) == 4 and pergi.c_usia_pergi.sum() == 114
    assert rt.set_index("_id").loc[101, "b_bantuan_diterima__pinjaman"] == 1


def test_baca_upload_kosong(raw):
    assert kobo.baca_upload() == [] and kobo.muat() == []


def test_baca_upload_tanpa_id(raw):
    (raw / "upload").mkdir()
    pd.DataFrame({"a_desa": ["x"]}).to_excel(raw / "upload" / "rusak.xlsx", index=False)
    with pytest.raises(ValueError, match="_id"):
        kobo.baca_upload()


def test_muat_contoh_dan_gabungan(raw, form):
    f = contoh.simpan_contoh(n=10, seed=3)
    assert f == raw / "contoh_submissions.json"
    assert kobo.muat(contoh=True) == json.loads(f.read_text("utf-8")) and len(kobo.muat(contoh=True)) == 10
    # id sama di arsip API dan upload: salinan API yang dipakai
    (raw / "upload").mkdir()
    pd.DataFrame({"_id": [1, 2], "d_usia": [11, 22]}).to_excel(raw / "upload" / "u.xlsx", index=False)
    (raw / "submissions.json").write_text(json.dumps([{"_id": 2, "d_usia": "99"}, {"_id": 3, "d_usia": "33"}]))
    assert {s["_id"]: s["d_usia"] for s in kobo.muat()} == {1: "11", 2: "99", 3: "33"}


class Balasan:
    def __init__(self, isi, status=200):
        self.isi, self.status = isi, status

    def json(self):
        return self.isi

    def raise_for_status(self):
        if self.status >= 400:
            raise requests.HTTPError(f"{self.status} Client Error")


@pytest.fixture
def panggilan(monkeypatch):
    """Ganti requests.get: antrean balasan, semua argumen panggilan dicatat."""
    antre, catatan = [], []

    def palsu(url, params=None, headers=None, timeout=None):
        catatan.append({"url": url, "params": params, "headers": headers, "timeout": timeout})
        return antre.pop(0)

    monkeypatch.setattr(kobo.requests, "get", palsu)
    return antre, catatan


def _sub(i, waktu):
    return {"_id": i, "_submission_time": waktu, "d_usia": str(i)}


def test_sinkron_paginasi_lalu_inkremental(raw, panggilan):
    antre, catatan = panggilan
    url = "https://kobo.test/api/v2/assets/aUID/data/"
    antre += [Balasan({"next": url + "?start=2", "results": [_sub(1, "2026-09-01T01:00:00"), _sub(2, "2026-09-01T02:00:00")]}),
              Balasan({"next": None, "results": [_sub(3, "2026-09-02T03:00:00")]})]
    assert kobo.sinkron() == {"lama": 0, "baru": 3, "total": 3}
    assert catatan[0]["url"] == url and catatan[0]["params"] == {"format": "json", "limit": 1000}
    assert catatan[1]["url"] == url + "?start=2" and catatan[1]["params"] is None
    assert all(c["headers"] == {"Authorization": "Token rahasia"} and c["timeout"] == 60 for c in catatan)
    assert [s["_id"] for s in json.loads((raw / "submissions.json").read_text("utf-8"))] == [1, 2, 3]
    assert not list(raw.glob("*.tmp"))

    catatan.clear()  # putaran kedua: hanya yang lebih baru dari 2026-09-02T03:00:00; id 3 muncul lagi (diedit)
    antre += [Balasan({"next": None, "results": [_sub(3, "2026-09-03T01:00:00"), _sub(4, "2026-09-03T02:00:00")]})]
    assert kobo.sinkron() == {"lama": 3, "baru": 1, "total": 4}
    assert json.loads(catatan[0]["params"]["query"]) == {"_submission_time": {"$gte": "2026-09-02T03:00:00"}}
    simpan = {s["_id"]: s for s in json.loads((raw / "submissions.json").read_text("utf-8"))}
    assert set(simpan) == {1, 2, 3, 4} and simpan[3]["_submission_time"] == "2026-09-03T01:00:00"
    assert {s["_id"] for s in kobo.muat()} == {1, 2, 3, 4}


@pytest.mark.parametrize("nama", ["KOBO_TOKEN", "KOBO_ASSET_UID"])
def test_sinkron_tanpa_kredensial(raw, panggilan, monkeypatch, nama):
    monkeypatch.setattr(kobo, nama, "")
    with pytest.raises(RuntimeError, match="KOBO_TOKEN dan KOBO_ASSET_UID"):
        kobo.sinkron()
    assert not panggilan[1] and not (raw / "submissions.json").exists()


def test_sinkron_gagal_tidak_merusak_arsip(raw, panggilan):
    (raw / "submissions.json").write_text(json.dumps([_sub(1, "2026-09-01T01:00:00")]))
    panggilan[0].append(Balasan({}, status=401))
    with pytest.raises(requests.HTTPError):
        kobo.sinkron()
    assert [s["_id"] for s in json.loads((raw / "submissions.json").read_text())] == [1]


def test_kabupaten_baku_dari_kecamatan_dan_desa():
    assert clean._kab_dari_kecamatan("Kecamatan Bontoa") == "Kabupaten Maros"
    assert clean._kab_dari_kecamatan("Makassar") is None
    assert clean._kab_dari_desa("Tupa Biring") == "Kabupaten Maros"
    assert clean._kab_dari_desa("Pannampu") == "Kota Makassar"
