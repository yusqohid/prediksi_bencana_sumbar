# Permodelan prediktif bencana hidrometeorologi — Sumatera Barat 2021–2025

Curah hujan, suhu, dan kelembapan harian 19 kabupaten/kota dipakai untuk memprediksi
peluang kejadian banjir/longsor pada hari yang sama (nowcasting), lalu dipakai
memprakirakan 7 hari ke depan dari Open-Meteo Forecast API.

## Cara pakai

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/pip install --no-deps xgboost==3.4.1   # hindari wheel NCCL 206 MB
.venv/bin/pip install --no-deps -e .             # paket `bencana` dari src/
.venv/bin/pytest                                 # 24 passed
.venv/bin/python -m bencana.cli panel
.venv/bin/python -m bencana.cli evaluasi
.venv/bin/python -m bencana.cli forecast         # butuh internet
.venv/bin/python scripts/build_notebook.py
```

Atau sekaligus: `./scripts/run_all.sh`.

## Struktur

- `src/bencana/panel.py` — baca 3 sumber, normalisasi wilayah, panel harian 34.694 baris
- `src/bencana/features.py` — lag/rolling hujan, tren kelembapan, musiman, riwayat wilayah (tanpa leakage)
- `src/bencana/evaluate.py` — rolling-origin per tahun, metrik (PR-AUC, recall, FAR, Brier), kalibrasi isotonic, pemilihan model
- `src/bencana/forecast.py` — prakiraan 7 hari; gagal jaringan = error, bukan fallback
- `scripts/build_notebook.py` — notebook laporan dibangkitkan, tanpa angka hardcoded

## Keputusan metodologis

1. Ambang klasifikasi dipilih di tahun validasi agar false-alert rate ≤ 10%, baru diterapkan ke tahun uji.
2. Model dipilih oleh kode berdasarkan rata-rata PR-AUC; baseline Logistic Regression boleh menang.
3. Probabilitas dikalibrasi (isotonic) sebelum disebut persen. Karena prevalensi arsip hanya ≈0,8%,
   ambang tetap 30%/60% **tidak pernah tercapai**; ambang Waspada/Siaga karena itu dihitung di tahun
   validasi pada false-alert rate 10% dan 3%, lalu ditulis ke `data/hasil/ambang_operasional.json`.
   Laporan mencantumkan angka ambang yang benar-benar dipakai.
4. Riwayat bencana wilayah hanya memakai hari sebelum tanggal baris (`shift(1).expanding().mean()`).
5. Tiga varian fitur dievaluasi serentak: `A_inti` (4 fitur), `B_lengkap` (11 fitur), `C_lengkap_riwayat` (12 fitur).

## Batasan

Lihat `data/mentah/README.md`. Ringkasnya: arsip bencana kemungkinan sudah tersaring
(≈3 kejadian/tahun/wilayah), sebaran 2025 bolong di 5 bulan, sehingga probabilitas model
adalah skor risiko relatif — bukan risiko absolut.

Catatan teknis:

- Rolling-origin hanya menghasilkan **3 fold** (uji 2023, 2024, 2025). Fold 2022 dilewati
  karena skema latih/validasi menuntut tahun sebelum 2022, sedangkan data mulai 2021;
  pelewatan itu eksplisit di `evaluate.jalankan_evaluasi`, bukan kegagalan senyap.
- `data/hasil/korelasi_pemicu.csv` berisi 136 kejadian (hari-wilayah unik dengan hujan ≥ 20 mm).
  Artefak lama `week15/data/hasil/korelasi.csv` berisi 143 baris karena menghitung **catatan**
  mentah, bukan hari-wilayah unik; angka 143 tidak dipakai lagi di proyek ini.
