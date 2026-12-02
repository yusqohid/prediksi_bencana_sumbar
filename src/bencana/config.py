"""Konstanta dan path proyek. Satu-satunya tempat angka konfigurasi."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_MENTAH = ROOT / "data" / "mentah"
DATA_HASIL = ROOT / "data" / "hasil"
NOTEBOOK_DIR = ROOT / "notebooks"

F_BENCANA = DATA_MENTAH / "histori_bencana_sumbar.xlsx"
F_HUJAN = DATA_MENTAH / "curah_hujan_harian_sumbar_2021_2025.csv"
F_IKLIM = DATA_MENTAH / "suhu_kelembapan_sumbar_2021_2025.xlsx"

PERIODE = ("2021-01-01", "2025-12-31")

# Evaluasi
TAHUN_UJI = (2022, 2023, 2024, 2025)
SEEDS = (0, 42, 123, 2024, 7)
FAR_MAKS = 0.10          # false-alert rate maksimum saat memilih ambang di data validasi
FAR_KETAT = 0.03         # ambang "Siaga" dipilih pada FAR yang lebih ketat
AMBANG_WASPADA = 0.30    # nilai cadangan; ambang operasional sesungguhnya dihitung di data validasi
AMBANG_SIAGA = 0.60

# Fitur
KATEGORIKAL = ["kabupaten_kota"]
FITUR_INTI = ["curah_hujan_mm", "rain_3d", "rain_7d", "kelembapan_udara"]
FITUR_LENGKAP = FITUR_INTI + [
    "rain_lag1", "rain_lag2", "suhu",
    "humidity_trend_3d", "suhu_anomali_7d", "sin_bulan", "cos_bulan",
]
FITUR_RIWAYAT = ["riwayat_bencana_wilayah"]

VARIAN_FITUR = {
    "A_inti": FITUR_INTI,
    "B_lengkap": FITUR_LENGKAP,
    "C_lengkap_riwayat": FITUR_LENGKAP + FITUR_RIWAYAT,
}

# Prakiraan
KOORDINAT = {
    "Agam": (-0.2500, 100.1667),
    "Dharmasraya": (-1.0500, 101.5500),
    "Kepulauan Mentawai": (-2.0833, 99.6500),
    "Lima Puluh Kota": (-0.0167, 100.5833),
    "Padang Pariaman": (-0.6000, 100.2833),
    "Pasaman": (0.4167, 100.0000),
    "Pasaman Barat": (0.2833, 99.5167),
    "Pesisir Selatan": (-1.5833, 100.8500),
    "Sijunjung": (-0.6833, 100.9500),
    "Solok": (-0.9667, 100.8167),
    "Solok Selatan": (-1.4500, 101.2500),
    "Tanah Datar": (-0.4500, 100.5833),
    "Bukittinggi": (-0.3056, 100.3692),
    "Padang": (-0.9471, 100.4172),
    "Padang Panjang": (-0.4667, 100.4000),
    "Pariaman": (-0.6167, 100.1167),
    "Payakumbuh": (-0.2333, 100.6333),
    "Sawahlunto": (-0.6833, 100.7833),
    "Kota Solok": (-0.7900, 100.6600),
}
URL_PRAKIRAAN = "https://api.open-meteo.com/v1/forecast"
