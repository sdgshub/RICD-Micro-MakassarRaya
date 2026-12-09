"""Uji pemeriksaan mutu dan seleksi: tiap alasan keluar dan peringatan, kuota 400, kekurangan sel, laporan dua bahasa."""
from collections import Counter

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from ricd import clean, contoh, periksa
from ricd.config import KUOTA, WAJIB
from ricd.form import baca_form

DESA = list(pd.read_csv(KUOTA)["desa"])


@pytest.fixture(scope="module")
def form():
    return baca_form()


@pytest.fixture(scope="module")
def dasar(form):
    """Dua belas rumah tangga bersedia dan terdampak dari data contoh tanpa masalah: semuanya harus valid."""
    rt, pergi = clean.ratakan(contoh.buat_contoh(form, 80, seed=5, masalah=False), form)
    rt = rt[(rt["q_bersedia"] == "ya") & (rt["q_pernah_terdampak"] == "ya")].head(12).reset_index(drop=True)
    # kolom bulat jadi float supaya tes boleh mengisi NaN
    rt = rt.astype({c: float for c in rt.columns if c != "_id" and pd.api.types.is_integer_dtype(rt[c])})
    return rt, pergi[pergi["_id"].isin(rt["_id"])]


@pytest.fixture(scope="module")
def penuh(form):
    """Contoh n=440 lengkap dengan masalah sisipan: rt, cek, cek hasil seleksi, capaian."""
    rt, pergi = clean.ratakan(contoh.buat_contoh(form), form)
    cek = periksa.periksa(rt, pergi, form)
    akhir, cap = periksa.seleksi(cek)
    return rt, cek, akhir, cap


def _akhir(rt, i, menit):
    """Isian `end` yang `menit` setelah `start` baris i."""
    rt.loc[i, "end"] = (pd.Timestamp(rt.loc[i, "start"]) + pd.Timedelta(minutes=menit)).isoformat()


def isi(**kv):
    """Pengubah kasus: isi kolom-kolom baris 0."""
    def ubah(rt, pergi, form):
        for k, v in kv.items():
            rt.loc[0, k] = v
    return ubah


def _kosongkan_select(rt, pergi, form):
    rt.loc[0, [q for q, i in form["tanya"].items() if i["tipe"] == "select_one" and not i["repeat"] and q not in WAJIB]] = np.nan


def _dua_baris(**kv):
    """Baris 0 dan 1 diisi dua nilai per kolom."""
    def ubah(rt, pergi, form):
        for k, v in kv.items():
            rt.loc[[0, 1], k] = v
    return ubah


def _dup_uuid(rt, pergi, form):
    rt.loc[2, "_submission_time"], rt.loc[3, "_submission_time"] = "2026-11-25T01:00:00", "2026-11-25T02:00:00"
    rt.loc[3, "_uuid"] = rt.loc[2, "_uuid"]


def _dup_nama(rt, pergi, form):
    # baris 4 lebih awal tetapi kurang lengkap, baris 5 lebih lambat dan lengkap: yang lengkap dipertahankan
    for i, d in ((4, "Buloa"), (5, "kel buloa")):
        rt.loc[i, ["a_nama_responden", "a_desa", "d_usia"]] = ["Siti  Aminah", d, 40]
    rt.loc[4, ["b_adapt_a", "b_adapt_b", "b_adapt_c"]] = np.nan
    rt.loc[4, "_submission_time"], rt.loc[5, "_submission_time"] = "2026-11-25T01:00:00", "2026-11-25T02:00:00"


def _biaya(rt, pergi, form):
    rt["b_biaya_air"] = 50000.0
    rt.loc[0, "b_biaya_air"] = 5_000_000


# nama -> (kolom hasil, kode, ubah(rt, pergi, form), indeks baris yang harus kena)
KASUS = {
    "tidak_bersedia": ("alasan_keluar", "tidak_bersedia", isi(q_bersedia="tidak"), [0]),
    "uji_tanggal": ("alasan_keluar", "uji_coba", isi(_submission_time="2026-11-19T10:00:00"), [0]),
    "uji_nama": ("alasan_keluar", "uji_coba", isi(a_nama_responden="Responden Test1"), [0]),
    "uji_enumerator": ("alasan_keluar", "uji_coba", isi(a_enumerator="enumerator coba"), [0]),
    "duplikat_uuid": ("alasan_keluar", "duplikat", _dup_uuid, [3]),
    "duplikat_nama": ("alasan_keluar", "duplikat", _dup_nama, [4]),
    "di_luar_lokasi": ("alasan_keluar", "di_luar_lokasi", isi(a_desa="Salenrang"), [0]),
    "wajib_kosong": ("alasan_keluar", "wajib_kosong", isi(d_usia=np.nan), [0]),
    "kelengkapan_rendah": ("alasan_keluar", "kelengkapan_rendah", _kosongkan_select, [0]),
    "usia_tidak_valid": ("alasan_keluar", "usia_tidak_valid", _dua_baris(d_usia=[16, 101]), [0, 1]),
    "art_tidak_wajar": ("peringatan", "art_tidak_wajar", _dua_baris(d_jumlah_art=[0, 21]), [0, 1]),
    "bulan_lebih_12": ("peringatan", "bulan_lebih_12", isi(b_bulan_air_kurang=13), [0]),
    "biaya_air_ekstrem": ("peringatan", "biaya_air_ekstrem", _biaya, [0]),
    "track_tidak_konsisten": ("peringatan", "track_tidak_konsisten", isi(track="A", c_ada_pergi="tidak", c_pindah_6h="tidak"), [0]),
    "jumlah_pergi_beda": ("peringatan", "jumlah_pergi_beda", isi(c_ada_pergi="ya", c_jumlah_pergi=7), [0]),
    "durasi_panjang": ("peringatan", "durasi_panjang", lambda rt, p, f: _akhir(rt, 0, 181), [0]),
}


def test_dasar_bersih(dasar, form):
    rt, pergi = dasar
    cek = periksa.periksa(rt, pergi, form)
    assert len(cek) == len(rt) == 12
    assert (cek["alasan_keluar"] == "").all() and (cek["peringatan"] == "").all() and (cek["status"] == "valid").all()
    assert cek["kelengkapan"].between(0.8, 1).all() and cek["durasi_menit"].between(15, 60).all()
    assert cek["desa_baku"].isin(DESA).all()
    assert not {"a_nama_responden", "a_enumerator", "_uuid", "start", "end"} & set(cek.columns)


@pytest.mark.parametrize("nama", KASUS)
def test_setiap_kode_terdeteksi(nama, dasar, form):
    kolom, kode, ubah, kena = KASUS[nama]
    rt, pergi = dasar[0].copy(), dasar[1].copy()
    ubah(rt, pergi, form)
    cek = periksa.periksa(rt, pergi, form)
    ada = cek[kolom].str.split("; ").map(lambda d: kode in d)
    assert list(cek.index[ada]) == kena
    if kolom == "alasan_keluar":
        assert (cek.loc[kena, "status"] == "dikeluarkan").all()
        assert (cek.drop(index=kena)["status"] == "valid").all()
    else:  # peringatan tidak mengeluarkan
        assert (cek["status"] == "valid").all()


def test_jumlah_pergi_beda_memakai_baris_repeat(dasar, form):
    rt, pergi = dasar[0].copy(), dasar[1].copy()
    _id = rt.loc[0, "_id"]
    pergi = pd.concat([pergi[pergi["_id"] != _id], pergi.iloc[:0]])
    rt.loc[0, ["c_ada_pergi", "c_jumlah_pergi"]] = ["ya", 0]
    assert periksa.periksa(rt, pergi, form).loc[0, "peringatan"] == ""  # 0 anggota di daftar dan di isian: cocok
    rt.loc[0, "c_jumlah_pergi"] = 1
    assert periksa.periksa(rt, pergi, form).loc[0, "peringatan"] == "jumlah_pergi_beda"


def test_batas_nilai(dasar, form):
    rt, pergi = dasar[0].copy(), dasar[1].copy()
    rt.loc[:3, "d_usia"] = [18, 100, 17, 101]
    rt.loc[4, "d_jumlah_art"], rt.loc[5, "d_jumlah_art"] = 20, 1
    rt.loc[6, "b_bulan_air_kurang"] = 12
    _akhir(rt, 7, 10)
    _akhir(rt, 8, 180)
    cek = periksa.periksa(rt, pergi, form)
    assert cek["alasan_keluar"].tolist()[:4] == ["", "", "usia_tidak_valid", "usia_tidak_valid"]
    assert cek.loc[4:8, "peringatan"].eq("").all() and cek.loc[7, "alasan_keluar"] == ""  # tepat di batas: lolos


def test_beberapa_alasan_dan_penolak(dasar, form):
    rt, pergi = dasar[0].copy(), dasar[1].copy()
    rt.loc[0, "a_desa"] = "Andir"
    rt.loc[0, "d_usia"] = 12
    rt.loc[1, "q_bersedia"] = "tidak"
    rt.loc[1, "d_usia"] = np.nan  # penolak tidak ditanya usia: hanya tidak_bersedia
    cek = periksa.periksa(rt, pergi, form)
    assert cek.loc[0, "alasan_keluar"] == "di_luar_lokasi; usia_tidak_valid"
    assert cek.loc[1, "alasan_keluar"] == "tidak_bersedia"


def test_kolom_hilang_tidak_membuat_gagal(dasar, form):
    rt, pergi = dasar
    cek = periksa.periksa(rt.drop(columns=["_uuid", "start", "end", "a_enumerator"]), pergi.iloc[:0], form)
    assert cek["durasi_menit"].isna().all() and len(cek) == len(rt)
    assert periksa.periksa(rt.iloc[:0], pergi.iloc[:0], form).empty


@pytest.mark.parametrize("teks,hasil", [
    ("Kel. Kaluku Bodoa", "Kaluku Bodoa"), ("desa ampekale", "Ampekale"), ("TUPA  BIRING", "Tupabiring"), ("Tupa-Biring", "Tupabiring"),
    ("Ds.Pajukukang", "Pajukukang"), ("Pajukukan", "Pajukukang"), ("Kelurahan Pannampu", "Pannampu"),
    ("Desa Bonto Bahari", "Bonto Bahari"), ("Kaluku-Bodoa", "Kaluku Bodoa"), ("Tunimakaseang", "Tunikamaseang"),
    ("Salenrang", None), ("Berua", None), ("Minasa Upa", None), ("Limbo", "Lembo"), ("", None), ("Desa", None), (None, None), (np.nan, None)])
def test_baku_desa(teks, hasil):
    assert periksa.baku_desa(teks, DESA) == hasil


def test_kuota_largest_remainder(tmp_path):
    f = tmp_path / "k.csv"
    pd.DataFrame([{"kabupaten": "K", "kecamatan": "C", "desa": "X", "target": 10, "A_laki_laki": 5, "A_perempuan": 3,
                   "B_laki_laki": 1, "B_perempuan": 1}]).to_csv(f, index=False)
    k = periksa.kuota_sel(f, 6)  # 3.0, 1.8, 0.6, 0.6 -> 3, 2, 1, 0 (sisa terbesar, seri menurut urutan berkas)
    assert k["kuota_400"].tolist() == [3, 2, 1, 0] and k["kuota_420"].tolist() == [5, 3, 1, 1]
    real = periksa.kuota_sel()
    assert len(real) == 60 and real["kuota_420"].sum() == 420 and real["kuota_400"].sum() == 400
    assert (real["kuota_400"] - real["kuota_420"] * 400 / 420).abs().lt(1).all()  # tiap sel hanya dibulatkan


def test_contoh_kecil_tanpa_masalah(form):
    rt, pergi = clean.ratakan(contoh.buat_contoh(form, 120, seed=1), form)
    alasan = Counter(k for s in periksa.periksa(rt, pergi, form)["alasan_keluar"] for k in s.split("; ") if k)
    assert set(alasan) <= {"tidak_bersedia"}


def test_contoh_penuh_memuat_masalah_pasti(penuh):
    _, cek, _, _ = penuh
    assert len(cek) == 440 and cek["_id"].is_unique
    alasan = Counter(k for s in cek["alasan_keluar"] for k in s.split("; ") if k)
    assert alasan == {"tidak_bersedia": 13, "duplikat": 5, "di_luar_lokasi": 3, "usia_tidak_valid": 2, "uji_coba": 2}
    assert (cek["status"] == "dikeluarkan").sum() == 25 and (cek["peringatan"] == "").all()


def test_seleksi_tepat_400(penuh):
    _, _, akhir, cap = penuh
    assert akhir["status"].value_counts().to_dict() == {"final": 400, "cadangan": 15, "dikeluarkan": 25}
    assert (cap["final"] <= cap["kuota_400"]).all() and (cap["final"] == cap["kuota_400"]).all()
    assert cap["kuota_400"].sum() == 400 and cap["kuota_420"].sum() == 420 and cap["kurang"].sum() == 0
    assert list(cap.columns) == ["kabupaten", "kecamatan", "desa", "track", "jenis_kelamin", "kuota_420", "kuota_400",
                                 "masuk", "valid", "final", "kurang"]
    assert cap["valid"].sum() == 415 and cap["masuk"].sum() == 424  # 13 penolak tanpa sel dan 3 di luar lokasi tidak masuk sel
    per_sel = akhir[akhir["status"] == "final"].groupby(periksa.SEL).size()
    assert per_sel.max() <= cap["kuota_400"].max() and len(per_sel) == 60
    assert (akhir.loc[akhir["status"] == "cadangan", "alasan_status"] == "kuota desa penuh").all()
    dikeluarkan = akhir[akhir["status"] == "dikeluarkan"]
    assert (dikeluarkan["alasan_status"] == dikeluarkan["alasan_keluar"]).all()
    assert (akhir.loc[akhir["status"] == "final", "alasan_status"] == "").all()


def test_kelebihan_sel_mengisi_target_desa(penuh):
    _, cek, _, _ = penuh
    sel = cek[(cek["desa_baku"] == "Kaluku Bodoa") & (cek["track"] == "A") & (cek["jenis_kelamin"] == "laki_laki") & (cek["status"] == "valid")]
    assert len(sel) == 6  # kuota_420 sel Kaluku Bodoa A1
    c = cek.copy()
    c.loc[sel.index[2:], ["status", "alasan_keluar"]] = ["dikeluarkan", "duplikat"]  # sisa 2 valid
    akhir, cap = periksa.seleksi(c)
    baris = cap[(cap["desa"] == "Kaluku Bodoa") & (cap["track"] == "A") & (cap["jenis_kelamin"] == "laki_laki")].iloc[0]
    k = baris["kuota_400"]
    assert (baris["valid"], baris["final"], baris["kurang"]) == (2, 2, k - 2)
    desa = cap[cap["desa"] == "Kaluku Bodoa"]
    # desa itu tinggal 17 valid: semuanya final, kekurangan 4 ditutup cadangan desa lain sehingga total tetap 400
    assert desa["final"].sum() == desa["valid"].sum() == 17
    assert cap["final"].sum() == 400
    assert cap["final"].sum() == (akhir["status"] == "final").sum()


def test_seleksi_menambal_kekurangan_dari_desa_lain(tmp_path):
    f = tmp_path / "k.csv"
    pd.DataFrame([{"kabupaten": "K", "kecamatan": "C", "desa": d, "target": 2, "A_laki_laki": 2, "A_perempuan": 0,
                   "B_laki_laki": 0, "B_perempuan": 0} for d in "XY"]).to_csv(f, index=False)
    dasar = dict(kecamatan="C", track="A", jenis_kelamin="laki_laki", durasi_menit=30.0, alasan_keluar="", peringatan="",
                 kelengkapan=1.0, status="valid")
    # X hanya punya 1 valid (kurang 1); Y punya 3 valid: 2 masuk kuota, 1 cadangan
    cek = pd.DataFrame([{**dasar, "_id": i, "desa_baku": d, "_submission_time": pd.Timestamp("2026-10-01") + pd.Timedelta(days=i)}
                        for i, d in enumerate("XYYY", 1)])
    akhir, cap = periksa.seleksi(cek, f, 4)
    assert (akhir["status"] == "final").sum() == 4 and (akhir["status"] == "cadangan").sum() == 0
    assert cap.groupby("desa")["final"].sum().to_dict() == {"X": 1, "Y": 3}


def test_urutan_kualitas_seleksi(tmp_path):
    f = tmp_path / "k.csv"
    pd.DataFrame([{"kabupaten": "K", "kecamatan": "C", "desa": "X", "target": 1, "A_laki_laki": 1, "A_perempuan": 0,
                   "B_laki_laki": 0, "B_perempuan": 0}]).to_csv(f, index=False)
    sel = dict(desa_baku="X", kecamatan="C", track="A", jenis_kelamin="laki_laki", durasi_menit=30.0, alasan_keluar="")
    cek = pd.DataFrame([
        {**sel, "_id": 1, "_submission_time": pd.Timestamp("2026-10-02"), "kelengkapan": 1.0, "peringatan": "art_tidak_wajar", "status": "valid"},
        {**sel, "_id": 2, "_submission_time": pd.Timestamp("2026-10-02"), "kelengkapan": 0.9, "peringatan": "", "status": "valid"},
        {**sel, "_id": 3, "_submission_time": pd.Timestamp("2026-10-04"), "kelengkapan": 1.0, "peringatan": "", "status": "valid"},
        {**sel, "_id": 4, "_submission_time": pd.Timestamp("2026-10-03"), "kelengkapan": 1.0, "peringatan": "", "status": "valid"},
        {**sel, "_id": 5, "_submission_time": pd.Timestamp("2026-10-01"), "kelengkapan": 1.0, "peringatan": "", "status": "dikeluarkan",
         "alasan_keluar": "duplikat"},
        {**sel, "_id": 6, "_submission_time": pd.Timestamp("2026-10-01"), "kelengkapan": 1.0, "peringatan": "", "status": "valid",
         "track": "B"}])  # sel B laki-laki berkuota 0
    akhir, cap = periksa.seleksi(cek, f, 1)
    # tanpa peringatan, lengkap, paling awal (id 4) menang atas id 2 (kurang lengkap), id 3 (lebih lambat), id 1 (ada peringatan)
    assert akhir.set_index("_id")["status"].to_dict() == {1: "cadangan", 2: "cadangan", 3: "cadangan", 4: "final",
                                                           5: "dikeluarkan", 6: "cadangan"}
    assert cap["final"].tolist() == [1, 0, 0, 0] and cap["kurang"].sum() == 0 and cap["masuk"].tolist() == [5, 0, 1, 0]


@pytest.mark.parametrize("bahasa", ["id", "en"])
def test_laporan_mutu(bahasa, penuh, tmp_path):
    _, cek, akhir, cap = penuh
    pii = akhir.assign(a_nama_responden="Responden Rahasia", a_enumerator="Enumerator Rahasia", _uuid="uuid-rahasia")
    xlsx, png = periksa.laporan_mutu(pii, cap, bahasa, tmp_path / bahasa)
    assert xlsx == tmp_path / bahasa / "data_check.xlsx" and xlsx.exists()
    assert png == tmp_path / bahasa / "grafik" / "capaian_desa.png"
    with Image.open(png) as gambar:
        assert gambar.size[0] > 800 and gambar.size[1] > 800

    sheet = pd.read_excel(xlsx, sheet_name=None)
    nama = ["ringkasan", "per_responden", "capaian_kuota"] if bahasa == "id" else ["summary", "per_respondent", "quota_progress"]
    assert list(sheet) == nama
    ringkas, resp, kuota = sheet.values()
    angka = dict(zip(ringkas.iloc[:, 1], ringkas.iloc[:, 2]))
    kata = ("Duplikat", "Masuk", "Dikeluarkan", "Final", "Cadangan", "Kurang") if bahasa == "id" else \
        ("Duplicate", "Received", "Excluded", "Final", "Reserve", "Shortfall")
    assert [angka[k] for k in kata] == [5, 440, 25, 400, 15, 0]

    # sheet per responden: hanya _id, tanpa nama, enumerator, uuid
    assert len(resp) == 440 and resp.iloc[:, 0].is_unique
    teks = [str(x) for x in resp.to_numpy().ravel()]
    assert not any(k in t for t in teks for k in ("Rahasia", "uuid-rahasia"))
    assert not {"a_nama_responden", "a_enumerator", "_uuid"} & set(resp.columns)
    assert set(resp.columns) == set(periksa._t(k, bahasa) for k in ["_id", "_submission_time", "desa_baku", "kecamatan", "track",
                                                                  "jenis_kelamin", "kelengkapan", "durasi_menit", "alasan_keluar",
                                                                  "peringatan", "status", "alasan_status"])
    assert len(kuota) == 60 and kuota.iloc[:, -1].sum() == 0
    # bahasa lain tidak bocor: kode alasan mentah tidak muncul di sheet
    assert not any("tidak_bersedia" in t or "kuota desa penuh" in t for t in teks)


@pytest.mark.parametrize("bahasa", ["id", "en"])
def test_laporan_status(bahasa, penuh, form, tmp_path):
    rt, cek, _, _ = penuh
    pii = cek.assign(a_nama_responden="Responden Rahasia", _uuid="uuid-rahasia")
    sheet = pd.read_excel(periksa.laporan_status(pii, rt, form, bahasa, tmp_path), sheet_name=None)
    ringkas, desa, hari, tanya, resp = sheet.values()
    bersedia = int((~cek["alasan_keluar"].str.contains("tidak_bersedia")).sum())
    jumlah = periksa._t("jumlah", bahasa)
    assert len(resp) == bersedia == desa[jumlah].sum() == hari[jumlah].sum()  # tidak ada yang dikeluarkan
    assert list(desa.iloc[:len(DESA), 1]) == DESA  # semua desa kuota tampil, urut berkas
    assert len(tanya) == sum(not i["repeat"] for i in form["tanya"].values())
    assert tanya.iloc[:, 3].le(bersedia).all()
    teks = [str(x) for df in sheet.values() for x in df.to_numpy().ravel()]
    assert not any(k in t for t in teks for k in ("Rahasia", "uuid-rahasia"))


def test_tulis_progres(penuh, tmp_path):
    _, _, akhir, cap = penuh
    readme = tmp_path / "README.md"
    readme.write_text(f"# x\n## Fieldwork progress\n{periksa.PROGRES[0]}\nlama\n{periksa.PROGRES[1]}\n## Data\n",
                      encoding="utf-8")
    periksa.tulis_progres(akhir, cap, readme)
    pertama = readme.read_text(encoding="utf-8")
    assert "lama" not in pertama and pertama.startswith("# x") and pertama.endswith("## Data\n")
    assert all(f"| {d} |" in pertama for d in DESA)
    assert f"**{(akhir['status'] == 'final').sum()} / 400**" in pertama
    periksa.tulis_progres(akhir, cap, readme)
    assert readme.read_text(encoding="utf-8") == pertama  # bisa dijalankan berulang


def test_kelebihan_sel_benar_terpakai(penuh):
    _, cek, _, _ = penuh
    v = cek[cek["status"] == "valid"]
    desa = v["desa_baku"].value_counts()
    d = desa.index[0]  # desa dengan valid terbanyak punya kelebihan sel di fixture
    sel = v[v["desa_baku"] == d].groupby(periksa.SEL).size().idxmax()
    c = cek.copy()
    buang = v[(v[periksa.SEL] == pd.Series(sel, index=periksa.SEL)).all(axis=1)].index[:1]
    c.loc[buang, ["status", "alasan_keluar"]] = ["dikeluarkan", "duplikat"]
    akhir, cap = periksa.seleksi(c)
    g = cap[cap["desa"] == d]
    assert g["final"].sum() == min(g["kuota_400"].sum(), g["valid"].sum())
