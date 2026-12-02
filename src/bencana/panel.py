"""Pemuatan sumber data dan pembentukan panel harian 19 wilayah x 1826 hari."""
from __future__ import annotations

import pandas as pd

from . import config
from .wilayah import normalisasi

KOLOM_PANEL = [
    "tanggal", "kabupaten_kota", "curah_hujan_mm", "kategori_hujan",
    "suhu", "kelembapan_udara", "is_bencana", "jumlah_kejadian",
]


def muat_hujan(path=None) -> pd.DataFrame:
    df = pd.read_csv(path or config.F_HUJAN)
    df["tanggal"] = pd.to_datetime(df["tanggal"])
    df["kabupaten_kota"] = df["kabupaten_kota"].map(normalisasi)
    df = df[["tanggal", "kabupaten_kota", "curah_hujan_mm", "kategori_hujan"]]
    return (df.drop_duplicates(["tanggal", "kabupaten_kota"])
              .sort_values(["tanggal", "kabupaten_kota"])
              .reset_index(drop=True))


def muat_iklim(path=None) -> pd.DataFrame:
    df = pd.read_excel(path or config.F_IKLIM,
                       usecols=["tanggal", "kab atau kota", "suhu", "kelembapan udara"])
    df = df.rename(columns={"kab atau kota": "kabupaten_kota", "kelembapan udara": "kelembapan_udara"})
    df["tanggal"] = pd.to_datetime(df["tanggal"])
    df["kabupaten_kota"] = df["kabupaten_kota"].map(normalisasi)
    return (df.drop_duplicates(["tanggal", "kabupaten_kota"])
              .sort_values(["tanggal", "kabupaten_kota"])
              .reset_index(drop=True))


def muat_bencana(path=None) -> pd.DataFrame:
    df = pd.read_excel(path or config.F_BENCANA,
                       usecols=["Tanggal / Waktu Kejadian", "Kabupaten", "Jenis Bencana"])
    df = df.rename(columns={"Tanggal / Waktu Kejadian": "tanggal", "Kabupaten": "kabupaten_kota",
                            "Jenis Bencana": "jenis_bencana"})
    df["tanggal"] = pd.to_datetime(df["tanggal"]).dt.normalize()
    df["kabupaten_kota"] = df["kabupaten_kota"].map(normalisasi)
    df["jenis_bencana"] = df["jenis_bencana"].astype(str).str.strip()
    df = df[df["jenis_bencana"].str.contains("banjir|longsor", case=False, na=False)]
    awal, akhir = pd.Timestamp(config.PERIODE[0]), pd.Timestamp(config.PERIODE[1])
    return df[(df["tanggal"] >= awal) & (df["tanggal"] <= akhir)].reset_index(drop=True)


def bangun_panel(hujan=None, iklim=None, bencana=None):
    """-> (panel, korelasi, cakupan)."""
    hujan = muat_hujan() if hujan is None else hujan
    iklim = muat_iklim() if iklim is None else iklim
    bencana = muat_bencana() if bencana is None else bencana

    cuaca = (hujan.merge(iklim, on=["tanggal", "kabupaten_kota"], how="inner")
                  .sort_values(["tanggal", "kabupaten_kota"]).reset_index(drop=True))

    harian = (bencana.groupby(["tanggal", "kabupaten_kota"], as_index=False)
                     .agg(jumlah_kejadian=("jenis_bencana", "size")))
    harian["is_bencana"] = 1

    panel = cuaca.merge(harian, on=["tanggal", "kabupaten_kota"], how="left")
    panel["jumlah_kejadian"] = panel["jumlah_kejadian"].fillna(0).astype(int)
    panel["is_bencana"] = panel["is_bencana"].fillna(0).astype(int)
    panel = panel[KOLOM_PANEL].sort_values(["kabupaten_kota", "tanggal"]).reset_index(drop=True)

    return panel, bangun_korelasi(panel), ringkasan_cakupan(panel)


def bangun_korelasi(panel):
    raise NotImplementedError


def ringkasan_cakupan(panel):
    raise NotImplementedError
