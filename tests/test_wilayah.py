import pandas as pd
import pytest

from bencana import config
from bencana.wilayah import KANONIK, normalisasi


def test_semua_variasi_nama_terpetakan():
    contoh = {
        "Kab. Agam": "Agam",
        "Kabupaten Lima Puluh Kota": "Lima Puluh Kota",
        "Kota Padang": "Padang",
        "Kota Bukittinggi": "Bukittinggi",
        "Kota Solok": "Kota Solok",
        "Solok": "Solok",
        "  kab. solok  ": "Solok",
        "Kepulauan Mentawai": "Kepulauan Mentawai",
    }
    assert {k: normalisasi(k) for k in contoh} == contoh


def test_nama_tidak_dikenal_error():
    with pytest.raises(ValueError, match="tidak dikenal"):
        normalisasi("Kab. Atlantis")


def test_tiga_sumber_menghasilkan_19_wilayah_yang_sama():
    hujan = pd.read_csv(config.F_HUJAN, usecols=["kabupaten_kota"])["kabupaten_kota"].map(normalisasi)
    iklim = pd.read_excel(config.F_IKLIM, usecols=["kab atau kota"])["kab atau kota"].map(normalisasi)
    bencana = pd.read_excel(config.F_BENCANA, usecols=["Kabupaten"])["Kabupaten"].map(normalisasi)
    for seri in (hujan, iklim, bencana):
        assert set(seri) == set(KANONIK)
        assert len(set(seri)) == 19
