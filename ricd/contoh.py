"""Data contoh berformat JSON Kobo (kunci berpath grup) untuk menguji pipeline. Acak dan bukan hasil survei."""
import copy
import json
import random
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone

import pandas as pd

from .config import KATA_KUNCI, KECAMATAN_KABUPATEN, KUOTA, RAW
from .form import baca_form
from .periksa import JK, kuota_sel

AWAL = datetime(2026, 11, 21, 8, 0)  # setelah TANGGAL_MULAI, kecuali submission uji coba yang disisipkan
# desa di luar lokasi kajian (kecamatan tetap dikenal KECAMATAN_KABUPATEN)
LUAR = [("Bontoa", "Salenrang"), ("Bontoa", "Minasa Upa"), ("Biringkanaya", "Berua")]
TEMPLAT = ["Kalau kemarau, {} dan {} jadi masalah utama di sini.",
           "Kami mengandalkan {}, tetapi {} sering tidak cukup.",
           "Sejak kemarau panjang, {} berkurang dan {} makin sulit.",
           "Menurut saya {} perlu dibenahi bersama {}."]
RENTANG = {"b_bulan_air_kurang": (1, 9), "b_biaya_air": (20000, 300000), "b_bulan_makanan_kurang": (0, 6),
           "b_panen_gagal": (0, 4), "c_usia_pergi": (15, 55), "d_usia": (18, 80), "d_jumlah_art": (1, 9),
           "d_lama_tinggal": (1, 60)}
# jawaban yang dipaksa menurut grup sampel supaya konsisten dengan desain survei
PAKSA = {"1": {"c_pindah_6h": "ya"}, "2": {"c_ada_pergi": "ya"}, "3": {"c_ada_pergi": "ya"},
         "4": {"c_pindah_6h": "tidak", "c_ingin_pindah": "ya"}, "5": {"c_pindah_6h": "tidak", "c_ingin_pindah": "tidak"}}


def _ya(q, *v):
    return lambda a: a.get(q) in v


def _ada(q, k):
    return lambda a: k in a.get(q, "").split()


_setuju = _ya("q_bersedia", "ya")
_kena = lambda a: _setuju(a) and a.get("q_pernah_terdampak") == "ya"  # noqa: E731
# syarat tampil, disederhanakan dari kolom relevant form; kunci = pertanyaan atau grup
SYARAT = {
    **dict.fromkeys(["grp_identitas", "grp_sejarah", "grp_migrasi", "grp_profil", "grp_penutup", "grp_foto"], _setuju),
    **dict.fromkeys(["grp_dampak", "grp_adaptasi", "grp_bantuan"], _kena),
    **dict.fromkeys(["a_tahun_terparah", "a_lama_kekeringan", "a_jumlah_musim_masalah", "a_bandingkan_10_tahun",
                     "a_lokasi_saat_kekeringan"], _ya("q_pernah_terdampak", "ya")),
    "grp_pindah": lambda a: _setuju(a) and (a.get("q_grup_sampel") in ("1", "2", "3") or a.get("c_pindah_6h") == "ya"),
    "grp_bertahan": lambda a: _setuju(a) and a.get("q_grup_sampel") in ("4", "5") and a.get("c_pindah_6h") != "ya",
    "a_hubungan_krt": _ya("q_status_rt", "anggota"),
    "b_sumber_air_baru": _ya("b_ganti_sumber_air", "ya"), "b_biaya_air": _ya("b_beli_air", "ya"),
    "b_ternak_porsi": _ya("b_ternak_hilang", "ya"), "b_bantuan_diterima_lain": _ada("b_bantuan_diterima", "lainnya"),
    "b_bantuan_dari": lambda a: not _ada("b_bantuan_diterima", "tidak_ada")(a),
    "b_bantuan_waktu": lambda a: not _ada("b_bantuan_diterima", "tidak_ada")(a),
    "b_bantuan_cukup": lambda a: not _ada("b_bantuan_diterima", "tidak_ada")(a),
    "b_bantuan_dari_lain": _ada("b_bantuan_dari", "lainnya"),
    "c_jumlah_pergi": _ya("c_ada_pergi", "ya"), "c_tujuan_luar_negeri": _ya("c_tujuan", "luar_negeri"),
    "c_guna": _ya("c_kirim", "rutin", "kadang"), "c_guna_lainnya": _ya("c_guna", "lainnya"),
    "c_halangan": _ya("c_ingin_pindah", "ya"), "c_halangan_lainnya": _ada("c_halangan", "lainnya"),
    "c_alasan_bertahan": _ya("c_ingin_pindah", "tidak"),
}


def _waktu(r):
    return (AWAL + timedelta(minutes=r.randrange(14 * 24 * 60))).isoformat(timespec="seconds") + "+07:00"


def _ejaan(b, rp):
    """Variasi tulisan nama desa seperti isian enumerator: awalan wilayah, huruf besar kecil, kadang salah ketik."""
    d = b["desa"]
    if len(d.replace(" ", "")) >= 8 and rp.random() < 0.05:
        k = rp.randrange(2, len(d) - 1)
        d = d[:k] + d[k + 1:]
    awalan = ["Kel. ", "Kelurahan ", ""] if b["kabupaten"] == "Kota Makassar" else ["Desa ", "Ds. ", ""]
    return rp.choice([str, str.lower, str.upper])(rp.choice(awalan) + d)


# jawaban yang tidak bisa diambil acak dari daftar pilihan; fungsi(r, nomor, jawaban_sejauh_ini)
# q_bersedia, a_kecamatan, a_desa, q_grup_sampel, d_jenis_kelamin datang dari rencana sel kuota (lihat _rencana)
TETAP = {
    "q_pernah_terdampak": lambda r, i, a: "ya" if r.random() < 0.9 else "tidak",
    "a_kabupaten": lambda r, i, a: r.choice([str.title, str.lower, str.upper])(KECAMATAN_KABUPATEN[a["a_kecamatan"].lower()]),
    "a_enumerator": lambda r, i, a: r.choice(["Enumerator A", "Enumerator B", "Enumerator C"]),
    "a_coenumerator": lambda r, i, a: r.choice(["Enumerator D", "Enumerator E"]),
    "a_nama_responden": lambda r, i, a: f"Responden {i}",
    "a_hubungan_krt": lambda r, i, a: r.choice(["istri", "suami", "anak", "menantu"]),
    "a_tahun_terparah": lambda r, i, a: str(r.randint(2016, 2025)),
    "a_lama_kekeringan": lambda r, i, a: f"{r.randint(2, 8)} bulan",
    "a_jumlah_musim_masalah": lambda r, i, a: f"{r.randint(1, 6)} kali",
    "b_waktu_ambil_air": lambda r, i, a: f"{r.choice([10, 20, 30, 60])} menit",
    "c_ada_pergi": lambda r, i, a: "ya" if r.random() < 0.4 else "tidak",
}


def _nilai(q, info, form, r, i, a):
    if q in TETAP:
        return TETAP[q](r, i, a)
    jenis = info["tipe"]
    kode = list(form["pilihan"].get(info["daftar"], {}))
    if jenis == "select_one":
        return r.choice(kode)
    if jenis == "select_multiple":
        v = r.sample(kode, r.randint(1, 3))
        return " ".join(["tidak_ada"] if "tidak_ada" in v else v)
    if jenis == "integer":
        return str(r.randint(*RENTANG.get(q, (0, 10))))
    if jenis == "geopoint":  # lat lon altitude akurasi
        return f"{-6.9 + r.uniform(-0.1, 0.1):.6f} {107.6 + r.uniform(-0.1, 0.1):.6f} 0 {r.randint(3, 20)}"
    if jenis == "image":
        return f"foto_{i}_{q}.jpg"
    if jenis == "datetime":
        return _waktu(r)
    return r.choice(TEMPLAT).format(*(r.choice(w) for w in r.sample(list(KATA_KUNCI.values()), 2)))


def _jawab(qs, form, r, i, a, g):
    """Isi a (dict nama -> jawaban) dengan urutan form; pertanyaan yang syaratnya tidak terpenuhi dilewati. g = jawaban paksa."""
    for q, info in qs:
        if SYARAT.get(info["grup"], lambda a: True)(a) and SYARAT.get(q, lambda a: True)(a):
            a[q] = g.get(q) or PAKSA.get(a.get("q_grup_sampel"), {}).get(q) or _nilai(q, info, form, r, i, a)


def _satu(form, r, i, c):
    hh = [(q, x) for q, x in form["tanya"].items() if not x["repeat"]]
    rep = [(q, x) for q, x in form["tanya"].items() if x["repeat"]]
    n = r.randint(0, 3)
    a = {}
    _jawab(hh, form, r, i, a, c["ganti"])
    baris = []
    for _ in range(n if a.get("c_ada_pergi") == "ya" else 0):
        b = dict(a)  # syarat grup merujuk jawaban rumah tangga
        _jawab(rep, form, r, i, b, {})
        baris.append({f"{x['grup']}/{x['repeat']}/{q}": b[q] for q, x in rep if q in b})
    if "c_jumlah_pergi" in a:
        a["c_jumlah_pergi"] = str(n)
    u = str(uuid.UUID(int=r.getrandbits(128), version=4))
    t = datetime.fromisoformat(a["a_waktu"])
    kirim = t.astimezone(timezone.utc) + timedelta(minutes=r.randint(30, 300))
    rec = {"_id": i, "_uuid": u, "meta/instanceID": f"uuid:{u}", "formhub/uuid": "0" * 32, "start": a["a_waktu"],
           "end": (t + timedelta(minutes=c.get("menit") or r.randint(15, 60))).isoformat(), "deviceid": f"collect:{i:016d}",
           "_submission_time": kirim.replace(tzinfo=None).isoformat(timespec="seconds"), "_submitted_by": "akun_contoh",
           "__version__": "v4", "_status": "submitted_via_web", "_tags": [], "_notes": [], "_validation_status": {}}
    rec |= {f"{x['grup']}/{q}": a[q] for q, x in hh if q in a}
    if baris:
        rec[f"{rep[0][1]['grup']}/{rep[0][1]['repeat']}"] = baris
    rec["_attachments"] = [{"filename": a[q], "mimetype": "image/jpeg"} for q, x in hh if x["tipe"] == "image" and q in a]
    lat, lon = a["a_gps"].split()[:2]
    rec["_geolocation"] = [float(lat), float(lon)]
    return rec


def _rencana(n, seed, masalah):
    """Satu entri per submission: sel kuota, jawaban paksa (ganti) dan jenis masalah.

    Sel mengikuti target: 420 slot (tiap sel sebanyak kuotanya) diacak lalu dipakai berurutan, jadi n=440 melebihi
    target 20 slot. Entri ke-i tidak bergantung pada n.
    """
    rp = random.Random(f"rencana-{seed}")
    slot = [(b, t, j) for b in pd.read_csv(KUOTA).to_dict("records") for t in "AB" for j in JK for _ in range(b[f"{t}_{j}"])]
    rp.shuffle(slot)
    rc = []
    for i in range(n):
        b, t, j = slot[i % len(slot)]
        bobot = ("123", [10, 12, 13]) if t == "A" else ("45", [25, 40])
        rc.append({"sel": (b["desa"], t, j), "masalah": None, "ganti": {
            "a_kecamatan": rp.choice([str.title, str.lower, str.upper])(b["kecamatan"]), "a_desa": _ejaan(b, rp),
            "q_grup_sampel": rp.choices(*bobot)[0], "d_jenis_kelamin": j,
            "q_bersedia": "tidak" if rp.random() < 0.03 else "ya"}})
    if n >= len(slot) if masalah is None else masalah:
        _sisip(rc, seed)
    return rc


def _sisip(rc, seed):
    """Sisipkan masalah yang harus ditolak pemeriksaan. Hanya di sel yang masih punya sisa di atas kuota final 400,
    supaya seleksi tetap bisa penuh 400 dan tes bisa menuntut angka pasti."""
    rq = random.Random(f"masalah-{seed}")
    n = len(rc)
    kuota = kuota_sel().set_index(["desa", "track", "jenis_kelamin"])["kuota_400"].to_dict()
    sisa = {s: v - kuota.get(s, 0) for s, v in Counter(c["sel"] for c in rc).items()}
    for c in rc:
        c["ganti"]["q_bersedia"] = "ya"  # penolak acak diganti jumlah pasti
    jenis = (["tidak_bersedia"] * round(0.03 * n) + ["dup"] * 5 + ["luar"] * 3 + ["usia"] * 2 + ["uji"] * 2)
    luar, usia = iter(LUAR), iter(["15", "120"])
    uji = iter([{"a_waktu": "2026-09-20T09:00:00+07:00"}, {"a_nama_responden": "Responden Test"}])
    for i in rq.sample(range(20, n), n - 20):  # 20 pertama jadi sumber duplikat
        if not jenis:
            break
        c = rc[i]
        if sisa[c["sel"]] < 1:
            continue
        sisa[c["sel"]] -= 1
        c["masalah"] = m = jenis.pop()
        if m == "tidak_bersedia":
            c["ganti"]["q_bersedia"] = "tidak"
        elif m == "luar":
            c["ganti"]["a_kecamatan"], c["ganti"]["a_desa"] = next(luar)
        elif m == "usia":
            c["ganti"]["d_usia"] = next(usia)
        elif m == "uji":
            c["ganti"].update(next(uji))
    asli = [i for i, c in enumerate(rc) if not c["masalah"]]
    for i, c in enumerate(rc):
        if c["masalah"] == "dup":
            c |= {"sumber": rq.choice([j for j in asli if j < i]), "tunda": rq.randint(5, 600), "uuid_sama": rq.random() < 0.4,
                  "uuid": str(uuid.UUID(int=rq.getrandbits(128), version=4))}


def _salin(s, i, c):
    """Kirim ulang submission s: _id baru, waktu kirim lebih lambat, _uuid sama atau baru."""
    d = copy.deepcopy(s)
    d["_id"] = i
    d["_submission_time"] = (datetime.fromisoformat(s["_submission_time"]) + timedelta(minutes=c["tunda"])).isoformat(timespec="seconds")
    if not c["uuid_sama"]:
        d["_uuid"], d["meta/instanceID"] = c["uuid"], f"uuid:{c['uuid']}"
    return d


def buat_contoh(form, n=440, seed=1, masalah=None):
    """Submission palsu bersel kuota. masalah=None: sisipkan kasus yang harus ditolak hanya bila n mencapai target (420)."""
    r = random.Random(seed)
    rc = _rencana(n, seed, masalah)
    subs = [_satu(form, r, i, c) for i, c in enumerate(rc, 1)]
    for i, c in enumerate(rc):
        if c["masalah"] == "dup":
            subs[i] = _salin(subs[c["sumber"]], i + 1, c)
    return subs


def simpan_contoh(n=440, seed=1):
    RAW.mkdir(parents=True, exist_ok=True)
    f = RAW / "contoh_submissions.json"
    f.write_text(json.dumps(buat_contoh(baca_form(), n, seed), ensure_ascii=False, indent=1), encoding="utf-8")
    return f
