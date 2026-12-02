"""Rekayasa fitur yang dipakai bersama oleh panel latih dan jalur prakiraan."""
from __future__ import annotations

import numpy as np
import pandas as pd


def fitur_rolling(d: pd.DataFrame) -> pd.DataFrame:
    """Fitur lag/rolling/musiman. Input harus terurut (kabupaten_kota, tanggal)."""
    g = d.groupby("kabupaten_kota", sort=False)
    d["rain_lag1"] = g["curah_hujan_mm"].shift(1)
    d["rain_lag2"] = g["curah_hujan_mm"].shift(2)
    d["rain_3d"] = g["curah_hujan_mm"].transform(lambda s: s.rolling(3, min_periods=3).sum())
    d["rain_7d"] = g["curah_hujan_mm"].transform(lambda s: s.rolling(7, min_periods=7).sum())
    d["humidity_trend_3d"] = d["kelembapan_udara"] - g["kelembapan_udara"].transform(
        lambda s: s.rolling(3, min_periods=3).mean())
    d["suhu_anomali_7d"] = d["suhu"] - g["suhu"].transform(
        lambda s: s.rolling(7, min_periods=7).mean())
    bulan = d["tanggal"].dt.month
    d["sin_bulan"] = np.sin(2 * np.pi * bulan / 12.0)
    d["cos_bulan"] = np.cos(2 * np.pi * bulan / 12.0)
    return d


def tambah_fitur(panel: pd.DataFrame) -> pd.DataFrame:
    d = panel.sort_values(["kabupaten_kota", "tanggal"]).copy()
    d = fitur_rolling(d)
    # rata-rata hari-hari SEBELUM tanggal ini (tidak termasuk hari ini) -> tanpa leakage
    d["riwayat_bencana_wilayah"] = d.groupby("kabupaten_kota")["is_bencana"].transform(
        lambda s: s.shift(1).expanding().mean())
    return d.dropna(subset=["rain_7d", "suhu_anomali_7d",
                            "riwayat_bencana_wilayah"]).reset_index(drop=True)
