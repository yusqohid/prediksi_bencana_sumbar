import numpy as np
import pandas as pd
import pytest

from bencana import forecast


def prakiraan_palsu(hari=13):
    tanggal = pd.date_range("2026-12-01", periods=hari, freq="D")
    baris = []
    for wilayah in ("Agam", "Padang"):
        for i, t in enumerate(tanggal):
            baris.append({"tanggal": t, "kabupaten_kota": wilayah, "curah_hujan_mm": 5.0 + i,
                          "suhu": 27.0, "kelembapan_udara": 88.0})
    return pd.DataFrame(baris)


def test_window_menghasilkan_7_hari_per_wilayah():
    d = forecast.siapkan_fitur(prakiraan_palsu(), riwayat={"Agam": 0.02, "Padang": 0.01})
    assert len(d) == 14
    assert d.groupby("kabupaten_kota").size().eq(7).all()
    assert d["rain_7d"].notna().all()
    assert d["riwayat_bencana_wilayah"].notna().all()


def test_api_gagal_melempar_error(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("jaringan mati")
    monkeypatch.setattr(forecast.requests, "get", boom)
    with pytest.raises(RuntimeError, match="prakiraan"):
        forecast.ambil_prakiraan(koordinat={"Agam": (-0.25, 100.17)})


def test_status_ambang():
    assert forecast.status(0.61) == "Siaga"
    assert forecast.status(0.45) == "Waspada"
    assert forecast.status(0.29) == "Rendah"


def test_status_memakai_ambang_hasil_validasi():
    # ambang operasional nyata jauh di bawah 0,3/0,6 karena prevalensinya kecil
    assert forecast.status(0.05, ambang_waspada=0.02, ambang_siaga=0.06) == "Waspada"
    assert forecast.status(0.07, ambang_waspada=0.02, ambang_siaga=0.06) == "Siaga"
    assert forecast.status(0.01, ambang_waspada=0.02, ambang_siaga=0.06) == "Rendah"
