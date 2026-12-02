"""Bangkitkan notebooks/01_laporan_permodelan.ipynb dari template kode (nbformat)."""
from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
TUJUAN = ROOT / "notebooks" / "01_laporan_permodelan.ipynb"

JUDUL = ("Permodelan prediktif bencana hidrometeorologi berdasarkan curah hujan, suhu, "
         "dan kelembapan dalam kurun interval 5 tahun terakhir 2021-2025")

SEL = [
    ("markdown", f"# {JUDUL}\n\nNotebook ini **dibangkitkan** oleh `scripts/build_notebook.py` "
                 "dan hanya membaca artefak di `data/hasil/`. Tidak ada angka yang ditulis tangan: "
                 "setiap nilai di bawah dihitung oleh `src/bencana/`."),
    ("markdown", "## 1. Cakupan data\n\nTabel ini menunjukkan tahun yang datanya bolong; "
                 "angka risiko tahun-tahun tersebut harus dibaca dengan hati-hati."),
    ("code", "import json\nimport pandas as pd\nfrom IPython.display import Markdown, display\n"
             "pd.set_option('display.width', 160)\n"
             "cakupan = pd.read_csv('../data/hasil/cakupan_data.csv')\n"
             "display(cakupan)\n"
             "panel = pd.read_csv('../data/hasil/panel_harian.csv', parse_dates=['tanggal'])\n"
             "prevalensi = panel['is_bencana'].mean()\n"
             "display(Markdown(f'Prevalensi hari-wilayah berlabel bencana: **{prevalensi:.4%}** '\n"
             "                 f'({int(panel[\"is_bencana\"].sum())} dari {len(panel)} baris). '\n"
             "                 'Karena arsipnya kemungkinan tersaring, angka ini adalah sifat arsip, '\n"
             "                 'bukan risiko absolut populasi.'))"),
    ("markdown", "## 2. Sebaran kejadian menurut ambang hujan\n\n"
                 "Tabel di bawah hanya memuat kejadian yang bertepatan dengan hujan pemicu "
                 "(>= 20 mm/hari). Kejadian di bawah ambang itu dihitung terpisah sebagai pembanding."),
    ("code", "korelasi = pd.read_csv('../data/hasil/korelasi_pemicu.csv')\n"
             "tabel = (korelasi['kategori_pemicu'].value_counts()\n"
             "         .rename_axis('kategori').reset_index(name='jumlah'))\n"
             "tabel['porsi_%'] = (tabel['jumlah'] / len(korelasi) * 100).round(2)\n"
             "display(tabel)\n"
             "total_kejadian = int(panel['is_bencana'].sum())\n"
             "tanpa_pemicu = total_kejadian - len(korelasi)\n"
             "display(Markdown(f'Kejadian bertepatan hujan >= 20 mm: **{len(korelasi)}** dari '\n"
             "                 f'**{total_kejadian}** hari-wilayah berlabel bencana. '\n"
             "                 f'Sisanya **{tanpa_pemicu}** kejadian terjadi pada hari dengan hujan '\n"
             "                 f'di bawah ambang pemicu.'))"),
    ("markdown", "## 3. Evaluasi rolling-origin\n\nKriteria pemilihan sudah ditetapkan sebelum lihat hasil: "
                 "rata-rata PR-AUC tertinggi lintas tahun uji dan seed; tie-break recall. "
                 "Ambang dipilih di tahun validasi dengan batas false-alert rate 10%."),
    ("code", "peringkat = pd.read_csv('../data/hasil/peringkat_model.csv')\n"
             "display(peringkat.style.format({'pr_auc': '{:.4f}', 'pr_auc_sd': '{:.4f}', "
             "'roc_auc': '{:.4f}', 'recall': '{:.3f}', 'far': '{:.3f}', 'brier': '{:.4f}', "
             "'ambang': '{:.3f}'}))\n"
             "terpilih = json.load(open('../data/hasil/model_terpilih.json'))\n"
             "display(Markdown(f\"Model terpilih: **{terpilih['varian']} / {terpilih['model']}** \"\n"
             "                 f\"(PR-AUC {terpilih['pr_auc']:.4f}, recall {terpilih['recall']:.3f}, \"\n"
             "                 f\"false-alert rate {terpilih['far']:.3f}). \"\n"
             "                 f\"Baseline acak pada prevalensi ini hanya memberi PR-AUC sekitar \"\n"
             "                 f\"{prevalensi:.4f}, jadi selisih terhadap angka itu adalah nilai tambah model.\"))"),
    ("markdown", "## 4. Kinerja per tahun uji\n\nVariasi antar tahun adalah bagian dari hasil, "
                 "bukan gangguan: 2025 hanya punya sebagian bulan yang berisi kejadian."),
    ("code", "per_fold = pd.read_csv('../data/hasil/evaluasi_per_fold.csv')\n"
             "ringkas = (per_fold.groupby(['varian', 'model', 'tahun_uji'])\n"
             "           .agg(pr_auc=('pr_auc', 'mean'), recall=('recall', 'mean'),\n"
             "                far=('far', 'mean'), tp=('tp', 'sum'), fn=('fn', 'sum'))\n"
             "           .reset_index())\n"
             "display(ringkas.style.format({'pr_auc': '{:.4f}', 'recall': '{:.3f}', 'far': '{:.3f}'}))\n"
             "juara = ringkas[(ringkas['varian'] == terpilih['varian']) & (ringkas['model'] == terpilih['model'])]\n"
             "display(juara.style.format({'pr_auc': '{:.4f}', 'recall': '{:.3f}', 'far': '{:.3f}'}))"),
    ("markdown", "## 5. Prakiraan 7 hari\n\nBila tabel di bawah kosong, jalankan "
                 "`python -m bencana.cli forecast` lebih dulu (butuh internet)."),
    ("code", "from pathlib import Path\n"
             "p = Path('../data/hasil/prakiraan_7hari.csv')\n"
             "a = Path('../data/hasil/ambang_operasional.json')\n"
             "if a.exists():\n"
             "    ambang = json.load(open(a))\n"
             "    display(Markdown(f\"Ambang status dihitung di data validasi {ambang['tahun_validasi']}: \"\n"
             "                     f\"Waspada >= {ambang['waspada']:.4f} (false-alert <= {ambang['far_waspada']:.0%}), \"\n"
             "                     f\"Siaga > {ambang['siaga']:.4f} (false-alert <= {ambang['far_siaga']:.0%}). \"\n"
             "                     'Ambang 30% dan 60% tidak dipakai karena probabilitas terkalibrasi '\n"
             "                     'pada prevalensi arsip tidak pernah mencapai nilai itu.'))\n"
             "if p.exists():\n"
             "    praki = pd.read_csv(p)\n"
             "    display(praki.sort_values('probabilitas', ascending=False).head(10).style.format("
             "{'probabilitas': '{:.4f}', 'rain_7d': '{:.1f}'}))\n"
             "    display(praki['status'].value_counts().rename_axis('status').reset_index(name='jumlah'))\n"
             "else:\n"
             "    print('prakiraan_7hari.csv belum ada')"),
    ("markdown", "## 6. Kesimpulan\n\nKesimpulan ditulis setelah angka di atas keluar: sebutkan "
                 "model pemenang apa adanya, sebutkan bahwa arsip bencana kemungkinan tersaring "
                 "sehingga probabilitas bukan risiko absolut, dan sebutkan bulan-bulan 2025 yang kosong."),
]


def main():
    nb = nbf.v4.new_notebook()
    nb["cells"] = [
        nbf.v4.new_markdown_cell(s) if jenis == "markdown" else nbf.v4.new_code_cell(s)
        for jenis, s in SEL
    ]
    TUJUAN.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(TUJUAN))
    print(f"ditulis: {TUJUAN} ({len(nb['cells'])} sel)")


if __name__ == "__main__":
    main()
