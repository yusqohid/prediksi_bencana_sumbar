# Sumber data

| File | Asal | Status |
|---|---|---|
| `histori_bencana_sumbar.xlsx` | Arsip kejadian bencana Sumbar (DIBI), diekspor 2026-08-31 | mentah, tidak diubah |
| `suhu_kelembapan_sumbar_2021_2025.xlsx` | Open-Meteo archive, 19 titik kab/kota, 2021-01-01…2025-12-31 | mentah, tidak diubah |
| `curah_hujan_harian_sumbar_2021_2025.csv` | **Turunan**: hasil filter `tanggal >= 2021-01-01` dari ekstrak Open-Meteo 2015–2025 (`curah_hujan_harian_sumbar_2015_2025_revisi.csv`) | file mentah 2015–2025 tidak lagi tersedia; angka 2015–2020 tidak bisa direproduksi |

## Keterbatasan yang harus dikutip di laporan

- 302 catatan bencana untuk 19 wilayah × 5 tahun ≈ 3 kejadian/tahun/wilayah — jauh di bawah volume DIBI mentah, jadi arsip ini kemungkinan sudah tersaring. Prevalensi harian (≈0,83%) adalah sifat arsip, bukan risiko sesungguhnya; probabilitas model **tidak boleh** dikutip sebagai risiko absolut populasi.
- Sebaran 2025 tidak merata: April, Mei, Juli, Agustus, Oktober nol kejadian; November 15 dari 32. Recall tahun 2025 sangat dipengaruhi klaster November.
- 13 pasangan (tanggal, wilayah) punya lebih dari satu catatan (302 catatan → 289 hari-wilayah unik); label dibuat biner + kolom `jumlah_kejadian`.
- Kolom `Jenis Bencana` hanya berisi `Banjir` (251) dan `Longsor` (51). Catatan yang lebih rinci ada di `Nama Kejadian`, yang memuat 39 baris "Banjir dan Tanah Longsor", 15 "Banjir Bandang", dan 2 "Gerakan Tanah" — semuanya dipetakan ke salah satu dari dua kelas oleh `Jenis Bencana`.
- `Jumlah Kejadian` di sumber berisi 0,5 pada 6 baris (bukan bilangan bulat). Kolom turunan `jumlah_kejadian` di panel menghitung **banyaknya catatan**, bukan menjumlahkan kolom ini, supaya tetap bilangan bulat.
