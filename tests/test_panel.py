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
