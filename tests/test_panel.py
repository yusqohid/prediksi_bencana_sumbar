import pandas as pd
import pytest

from bencana import panel
from bencana.wilayah import KANONIK


@pytest.fixture(scope="module")
def hasil():
    return panel.bangun_panel()


def test_panel_grid_lengkap(hasil):
    p = hasil[0]
    assert len(p) == 34694
    assert set(p["kabupaten_kota"]) == set(KANONIK)
    assert p.groupby("kabupaten_kota").size().eq(1826).all()
    assert p["tanggal"].min() == pd.Timestamp("2021-01-01")
    assert p["tanggal"].max() == pd.Timestamp("2025-12-31")


def test_tidak_ada_duplikat_kunci(hasil):
    p = hasil[0]
    assert not p.duplicated(subset=["tanggal", "kabupaten_kota"]).any()


def test_label_biner_dan_jumlah_kejadian(hasil):
    p = hasil[0]
    assert set(p["is_bencana"].unique()) <= {0, 1}
    assert int(p["is_bencana"].sum()) == 289        # hari-wilayah unik
    assert int(p["jumlah_kejadian"].sum()) == 302   # catatan mentah
    assert (p.loc[p["is_bencana"] == 0, "jumlah_kejadian"] == 0).all()


def test_tanpa_nilai_hilang(hasil):
    p = hasil[0]
    assert not p[["curah_hujan_mm", "suhu", "kelembapan_udara"]].isna().any().any()


def test_korelasi_hanya_hujan_ge_20mm(hasil):
    korelasi = hasil[1]
    assert (korelasi["curah_hujan_mm"] >= 20.0).all()
    assert len(korelasi) == int((hasil[0]["is_bencana"].eq(1) & hasil[0]["curah_hujan_mm"].ge(20)).sum())


def test_ringkasan_cakupan_per_tahun(hasil):
    cakupan = hasil[2]
    assert list(cakupan["tahun"]) == [2021, 2022, 2023, 2024, 2025]
    assert cakupan.loc[cakupan["tahun"] == 2025, "hari_wilayah_bencana"].item() == 32
    # 2021: 76 catatan mentah, tetapi 4 di antaranya berbagi tanggal+wilayah -> 72 hari-wilayah unik
    assert cakupan.loc[cakupan["tahun"] == 2021, "hari_wilayah_bencana"].item() == 72
    assert cakupan.loc[cakupan["tahun"] == 2021, "catatan_kejadian"].item() == 76
    # 2025 wajib tercatat bolong di April, Mei, Juli, Agustus, Oktober
    assert cakupan.loc[cakupan["tahun"] == 2025, "bulan_tanpa_kejadian"].item() == "4,5,7,8,10"
