"""Prakiraan 7 hari dari Open-Meteo. Gagal = error, tanpa fallback senyap."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import requests

from . import config
from .features import fitur_rolling

PERCOBAAN = 3
JEDA = 1.5


def ambil_prakiraan(koordinat: dict | None = None, hari_lalu: int = 6,
                    hari_depan: int = 7, timeout: int = 20) -> pd.DataFrame:
    koordinat = config.KOORDINAT if koordinat is None else koordinat
    potongan = []
    for wilayah, (lat, lon) in koordinat.items():
        try:
            for percobaan in range(1, PERCOBAAN + 1):
                try:
                    resp = requests.get(config.URL_PRAKIRAAN, params={
                        "latitude": lat, "longitude": lon,
                        "daily": ["precipitation_sum", "temperature_2m_mean", "relative_humidity_2m_mean"],
                        "timezone": "Asia/Jakarta",
                        "past_days": hari_lalu, "forecast_days": hari_depan,
                    }, timeout=timeout)
                    resp.raise_for_status()
                    break
                except requests.RequestException:
                    if percobaan == PERCOBAAN:
                        raise
                    time.sleep(JEDA * percobaan)
            harian = resp.json()["daily"]
        except Exception as exc:  # noqa: BLE001 - dibungkus jadi satu pesan jelas
            raise RuntimeError(f"gagal mengambil prakiraan untuk {wilayah}: {exc}") from exc
        potongan.append(pd.DataFrame({
            "tanggal": pd.to_datetime(harian["time"]),
            "kabupaten_kota": wilayah,
            "curah_hujan_mm": pd.Series(harian["precipitation_sum"], dtype="float64").fillna(0.0),
            "suhu": pd.Series(harian["temperature_2m_mean"], dtype="float64").ffill().bfill(),
            "kelembapan_udara": pd.Series(harian["relative_humidity_2m_mean"], dtype="float64").ffill().bfill(),
        }))
    return pd.concat(potongan, ignore_index=True)


def siapkan_fitur(prakiraan: pd.DataFrame, riwayat: dict, hari_depan: int = 7) -> pd.DataFrame:
    d = prakiraan.sort_values(["kabupaten_kota", "tanggal"]).copy()
    d = fitur_rolling(d)
    d["riwayat_bencana_wilayah"] = d["kabupaten_kota"].map(riwayat)
    d = d.dropna(subset=["rain_7d", "suhu_anomali_7d", "riwayat_bencana_wilayah"])
    batas = d["tanggal"].max() - pd.Timedelta(days=hari_depan - 1)
    return d[d["tanggal"] >= batas].reset_index(drop=True)


def status(probabilitas: float, ambang_waspada: float | None = None,
           ambang_siaga: float | None = None) -> str:
    ambang_siaga = config.AMBANG_SIAGA if ambang_siaga is None else ambang_siaga
    ambang_waspada = config.AMBANG_WASPADA if ambang_waspada is None else ambang_waspada
    if probabilitas > ambang_siaga:
        return "Siaga"
    if probabilitas >= ambang_waspada:
        return "Waspada"
    return "Rendah"


def prediksi(model, fitur: list[str], prakiraan: pd.DataFrame, riwayat: dict,
             ambang: dict | None = None) -> pd.DataFrame:
    d = siapkan_fitur(prakiraan, riwayat)
    kolom = list(fitur) + config.KATEGORIKAL
    d["probabilitas"] = model.predict_proba(d[kolom])[:, 1]
    ambang = ambang or {}
    d["status"] = d["probabilitas"].map(
        lambda p: status(p, ambang.get("waspada"), ambang.get("siaga")))
    return d[["tanggal", "kabupaten_kota", "curah_hujan_mm", "rain_3d", "rain_7d",
              "kelembapan_udara", "probabilitas", "status"]]
