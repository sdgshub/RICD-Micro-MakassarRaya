# RICD Micro-Level Drought Analysis: Makassar Raya pipeline

Household survey pipeline for Makassar Raya, copied from `../ricd-micro-pipeline` (Bandung Raya) and adapted to the Makassar design (Sampling Design v5, 30 Nov 2026): 420 households in 9 villages and wards, 400 kept for analysis.

| Site | Villages / wards | Households |
|---|---|---:|
| Bontoa, Kabupaten Maros | Ampekale, Pajukukang, Tunikamaseang, Tupabiring, Bonto Bahari (27 each) | 135 |
| Tallo, Kota Makassar | Kaluku Bodoa 114, Buloa 57, Pannampu 57, Tallo 57 | 285 |

## What differs from the Bandung pipeline

- The Kobo form and asset are the same as Bandung (`KOBO_ASSET_UID` in `.env`). `run.py fetch` downloads every submission of that asset, then processing keeps only submissions from `TANGGAL_MULAI` (20 Nov 2026) onward, so Bandung data never enters this pipeline.
- `form/kuota_sampel.csv`: village x track x gender cells copied from sheet 4 of the v5 Sampling Design workbook. If the design changes, replace this file; everything else reads from it.
- `ricd/config.py`: sub-district to regency map (Bontoa, Tallo), spelling aliases for village names seen in the field (`ALIAS_DESA`), `LOKASI_SESI` empty until Makassar KII/FGD are coded into `data/kualitatif/`.
- `ricd/uji_data.py`: populations for margin of error (Sampling Design Makassar v5, BPS 2025).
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

As of **1 December 2026** (latest submission), **225** household surveys have been received and **135 of 400** final respondents are filled (33.8%); 7 excluded. This section is rewritten by `run.py status` and `run.py analisis`.

| Sub-district | Village / Ward | Target (420) | Received | Final / quota (400) | Status |
|---|---|:---:|:---:|:---:|---|
| **Bontoa** (Kabupaten Maros) | Ampekale | 27 | 43 | 27 / 27 | **Completed** |
|  | Pajukukang | 27 | 42 | 27 / 27 | **Completed** |
|  | Tunikamaseang | 27 | 54 | 27 / 27 | **Completed** |
|  | Tupabiring | 27 | 42 | 27 / 27 | **Completed** |
|  | Bonto Bahari | 27 | 42 | 27 / 27 | **Completed** |
| **Tallo** (Kota Makassar) | Kaluku Bodoa | 114 | 0 | 0 / 106 | Pending |
|  | Buloa | 57 | 0 | 0 / 53 | Pending |
|  | Pannampu | 57 | 0 | 0 / 53 | Pending |
|  | Tallo | 57 | 0 | 0 / 53 | Pending |
| **Total** | **9 villages** | **420** | **225** | **135 / 400** | **33.8%** |

<!-- progres:selesai -->
