# RICD Micro-Level Drought Analysis: Makassar Raya pipeline

Household survey pipeline for Makassar Raya, copied from `../ricd-micro-pipeline` (Bandung Raya) and adapted to the Makassar design (Sampling Makassar 420 HH, v7): 420 households in 15 villages and wards, 400 kept for analysis.

| Site | Villages / wards | Households |
|---|---|---:|
| Bontoa, Kabupaten Maros | Ampekale, Pajukukang, Tunikamaseang, Tupabiring, Bonto Bahari (40 each) | 200 |
| Biringkanaya, Kota Makassar | Bulurokeng, Katimbang, Paccerakkang, Untia, Bakung (23 each) | 115 |
| Tallo, Kota Makassar | Kaluku Bodoa, Buloa, Pannampu, Tallo, Lembo (21 each) | 105 |

## What differs from the Bandung pipeline

- The Kobo form and asset are the same as Bandung (`KOBO_ASSET_UID` in `.env`). `run.py fetch` downloads every submission of that asset, then processing keeps only submissions from `TANGGAL_MULAI` (20 Nov 2026) onward, so Bandung data never enters this pipeline.
- `form/kuota_sampel.csv`: village x track x gender cells from the v7 Sampling Makassar 420 HH design (60 cells, track and gender balanced at 105 each). If the design changes, replace this file; everything else reads from it.
- `ricd/config.py`: sub-district to regency map (Bontoa, Biringkanaya, Tallo), spelling aliases for village names seen in the field (`ALIAS_DESA`), `LOKASI_SESI` empty until Makassar KII/FGD are coded into `data/kualitatif/`.
- `ricd/uji_data.py`: populations for margin of error (BPS 2025). Each site stays under 10%: Bontoa 33,163, Biringkanaya 217,814 and Tallo 148,078 people. Villages carry population weights (`lokasi`, `bobot`), so the combined margin at 420 is 6.27% (design effect 1.65).
- The v7 scenario puts 200 households in Bontoa (5 x 40). The 400 kept for analysis are chosen per cell by largest remainder (Bontoa 180, Biringkanaya 115, Tallo 105). If a village falls short, `periksa.seleksi` tops up to 400 with the best reserves from other villages.
- Lembo is a sample ward; Berua, Pattalasang, Salenrang and Minasa Upa are outside the study and flagged `di_luar_lokasi`.
- Titles, regency order and English region names for Maros and Makassar.
- `data/terjemahan/` and `data/sejarah/` are copied from Bandung as starting dictionaries; new phrases and answers are added with the same commands as in the Bandung README.

## Run

Separate from the Bandung pipeline: own folder, own virtual environment (`.venv`), own repository. Set up once:

```bash
cd ricd-micro-pipeline-makassar
uv venv .venv --python 3.14 && uv pip install --python .venv/bin/python -r requirements.txt
```

```bash
.venv/bin/python run.py fetch
.venv/bin/python run.py status
.venv/bin/python run.py analisis
```

`status` during fieldwork writes `output/status/` and refreshes the progress table below; `analisis` after fieldwork runs checks, selects 400 and writes `output/id`, `output/en`, the notebooks and this README's progress table. The Indonesian and English outputs are built in parallel, one process per language.

## Update and push

Repository: https://github.com/sdgshub/RICD-Micro-MakassarRaya. `update.sh` fetches new Kobo submissions, processes them (fieldwork status and the progress table below), commits with the date only (for example `Update 2 Dec 2026`), and pushes. Each step shows a spinner and elapsed time, then OK or GAGAL with the last log lines (full log in `logs/update.log`):

```bash
cd "ricd-micro-pipeline-makassar" && ./update.sh
```

```
[1/4] Tarik data Kobo OK (6s)
[2/4] Olah data (status) OK (55s)
[3/4] Commit OK (1s)
[4/4] Push ke GitHub OK (2s)
Selesai: Update 2 Dec 2026 sudah di GitHub.
```

After fieldwork, run `./update.sh analisis` to run checks, select 400 and write the full outputs. `.env`, raw submissions, `data/processed/`, `logs/` and `.venv/` are never committed (`.gitignore`).

## Fieldwork progress

<!-- progres:mulai -->

As of **6 December 2026** (latest submission), **409** household surveys have been received; **356 of 400** village target places are filled (89.0%) and 395 respondents are final (39 of them from villages above target, topping up the total); 14 excluded. This section is rewritten by `run.py status` and `run.py analisis`.

| Sub-district | Village / Ward | Target (420) | Received | Final / quota (400) | Status |
|---|---|:---:|:---:|:---:|---|
| **Bontoa** (Kabupaten Maros) | Ampekale | 40 | 43 | 43 / 36 | **Completed** |
|  | Pajukukang | 40 | 42 | 42 / 36 | **Completed** |
|  | Tunikamaseang | 40 | 55 | 54 / 36 | **Completed** |
|  | Tupabiring | 40 | 42 | 39 / 36 | **Completed** |
|  | Bonto Bahari | 40 | 42 | 41 / 36 | **Completed** |
| **Biringkanaya** (Kota Makassar) | Bulurokeng | 23 | 21 | 20 / 23 | **In progress** (3 remaining; under cell quota: Track A male, Track B male) |
|  | Katimbang | 23 | 23 | 23 / 23 | **Completed** |
|  | Paccerakkang | 23 | 21 | 21 / 23 | **In progress** (2 remaining; under cell quota: Track A female, Track B female) |
|  | Untia | 23 | 17 | 17 / 23 | **In progress** (6 remaining; under cell quota: Track A male, Track A female, Track B male) |
|  | Bakung | 23 | 18 | 18 / 23 | **In progress** (5 remaining; under cell quota: Track A male, Track A female) |
| **Tallo** (Kota Makassar) | Kaluku Bodoa | 21 | 13 | 11 / 21 | **In progress** (10 remaining; under cell quota: Track A male, Track A female, Track B male, Track B female) |
|  | Buloa | 21 | 17 | 16 / 21 | **In progress** (5 remaining; under cell quota: Track A male, Track A female) |
|  | Pannampu | 21 | 17 | 16 / 21 | **In progress** (5 remaining; under cell quota: Track A male, Track A female, Track B male, Track B female) |
|  | Tallo | 21 | 18 | 18 / 21 | **In progress** (3 remaining; under cell quota: Track A male, Track A female) |
|  | Lembo | 21 | 16 | 16 / 21 | **In progress** (5 remaining; under cell quota: Track A male, Track A female, Track B male) |
| **Total** | **15 villages** | **420** | **409** | **395 / 400** | **89.0% of target** |

<!-- progres:selesai -->
