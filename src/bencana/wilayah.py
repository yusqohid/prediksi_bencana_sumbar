"""Normalisasi nama 19 kabupaten/kota Sumatera Barat."""
from __future__ import annotations

KANONIK = (
    "Agam", "Dharmasraya", "Kepulauan Mentawai", "Lima Puluh Kota",
    "Padang Pariaman", "Pasaman", "Pasaman Barat", "Pesisir Selatan",
    "Sijunjung", "Solok", "Solok Selatan", "Tanah Datar",
    "Bukittinggi", "Padang", "Padang Panjang", "Pariaman", "Payakumbuh",
    "Sawahlunto", "Kota Solok",
)

_PREFIKS_KAB = ("kabupaten ", "kab. ", "kab ")


def normalisasi(nama: str) -> str:
    if not isinstance(nama, str) or not nama.strip():
        raise ValueError(f"nama wilayah kosong/tidak valid: {nama!r}")
    teks = " ".join(nama.split())
    rendah = teks.lower()

    for prefiks in _PREFIKS_KAB:
        if rendah.startswith(prefiks):
            teks = teks[len(prefiks):].strip()
            break

    if teks.lower().startswith("kota "):
        sisa = teks[5:].strip()
        teks = "Kota Solok" if sisa.lower() == "solok" else sisa

    for kanonik in KANONIK:
        if kanonik.lower() == teks.lower():
            return kanonik

    raise ValueError(f"wilayah tidak dikenal: {nama!r}")
