import numpy as np
import pandas as pd

from bencana import features


def panel_kecil():
    tanggal = pd.date_range("2021-12-20", periods=12, freq="D")
    baris = []
    for wilayah, hujan in {"Agam": list(range(1, 13)), "Padang": [2.0] * 12}.items():
        for t, h in zip(tanggal, hujan):
            baris.append({
                "tanggal": t, "kabupaten_kota": wilayah, "curah_hujan_mm": float(h),
                "kategori_hujan": "x", "suhu": 27.0, "kelembapan_udara": 85.0,
                "is_bencana": 1 if (wilayah == "Agam" and t.day == 28) else 0,
                "jumlah_kejadian": 0,
            })
    return pd.DataFrame(baris)


def test_rain_7d_benar():
    hasil = features.tambah_fitur(panel_kecil())
    agam = hasil[hasil["kabupaten_kota"] == "Agam"].sort_values("tanggal").reset_index(drop=True)
    # jendela 7 hari pertama yang utuh adalah baris ke-7 (2021-12-26): 1+2+...+7 = 28
    assert agam.loc[0, "tanggal"] == pd.Timestamp("2021-12-26")
    assert agam.loc[0, "rain_7d"] == 28.0
    assert agam.loc[0, "rain_3d"] == 18.0
    assert agam.loc[0, "rain_lag1"] == 6.0


def test_tidak_ada_kebocoran_masa_depan():
    dasar = features.tambah_fitur(panel_kecil())
    diubah = panel_kecil()
    diubah.loc[diubah["tanggal"] >= "2021-12-28", "curah_hujan_mm"] = 999.0
    ubah = features.tambah_fitur(diubah)
    kunci = ["kabupaten_kota", "tanggal"]
    a = dasar.set_index(kunci)["rain_7d"]
    b = ubah.set_index(kunci)["rain_7d"]
    assert a.loc[a.index.get_level_values("tanggal") < "2021-12-28"].equals(
        b.loc[b.index.get_level_values("tanggal") < "2021-12-28"])


def test_riwayat_tanpa_hari_ini():
    hasil = features.tambah_fitur(panel_kecil())
    agam = hasil[hasil["kabupaten_kota"] == "Agam"].sort_values("tanggal").reset_index(drop=True)
    baris_bencana = agam.index[agam["is_bencana"] == 1][0]
    sebelum = agam.iloc[:baris_bencana]["is_bencana"].mean()
    assert np.isclose(agam.loc[baris_bencana, "riwayat_bencana_wilayah"], sebelum)
    assert agam.loc[baris_bencana, "riwayat_bencana_wilayah"] < 1.0


def test_baris_awal_per_wilayah_dibuang():
    asli = panel_kecil()
    hasil = features.tambah_fitur(asli)
    # 6 baris pertama per wilayah dibuang: rain_7d butuh 7 hari, dan baris ke-7 jendelanya sudah utuh
    assert len(hasil) == len(asli) - 6 * asli["kabupaten_kota"].nunique()
    assert len(hasil) > 0
    assert hasil["rain_7d"].notna().all()
