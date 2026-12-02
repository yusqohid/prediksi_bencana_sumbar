"""Entry point: python -m bencana.cli {panel,evaluasi,forecast,semua}."""
from __future__ import annotations

import argparse
import json

import pandas as pd

from . import config, evaluate, features, forecast, panel


def tulis_panel():
    p, korelasi, cakupan = panel.bangun_panel()
    config.DATA_HASIL.mkdir(parents=True, exist_ok=True)
    p.to_csv(config.DATA_HASIL / "panel_harian.csv", index=False)
    korelasi.to_csv(config.DATA_HASIL / "korelasi_pemicu.csv", index=False)
    cakupan.to_csv(config.DATA_HASIL / "cakupan_data.csv", index=False)
    print(f"panel={len(p)} baris | korelasi={len(korelasi)} baris | cakupan={len(cakupan)} tahun")
    return p


def jalankan_evaluasi(panel_df=None):
    p = tulis_panel() if panel_df is None else panel_df
    fitur_panel = features.tambah_fitur(p)
    fitur_panel.to_csv(config.DATA_HASIL / "panel_fitur.csv", index=False)
    tabel = evaluate.jalankan_evaluasi(fitur_panel)
    tabel.to_csv(config.DATA_HASIL / "evaluasi_per_fold.csv", index=False)
    terpilih, peringkat = evaluate.pilih_model(tabel)
    peringkat.to_csv(config.DATA_HASIL / "peringkat_model.csv", index=False)
    (config.DATA_HASIL / "model_terpilih.json").write_text(
        json.dumps({k: (float(v) if isinstance(v, (int, float)) else v) for k, v in terpilih.items()},
                   indent=2, ensure_ascii=False), encoding="utf-8")
    print(peringkat.head(6).to_string(index=False))
    print(f"terpilih: varian={terpilih['varian']} model={terpilih['model']} pr_auc={terpilih['pr_auc']:.4f}")
    return terpilih, tabel


def jalankan_forecast():
    fitur_panel = pd.read_csv(config.DATA_HASIL / "panel_fitur.csv", parse_dates=["tanggal"])
    terpilih = json.loads((config.DATA_HASIL / "model_terpilih.json").read_text(encoding="utf-8"))
    fitur = config.VARIAN_FITUR[terpilih["varian"]]
    kolom = list(fitur) + config.KATEGORIKAL

    panel_df = pd.read_csv(config.DATA_HASIL / "panel_harian.csv", parse_dates=["tanggal"])
    rasio = (panel_df["is_bencana"] == 0).sum() / max(int(panel_df["is_bencana"].sum()), 1)
    model = evaluate.buat_pipeline(terpilih["model"], list(fitur), seed=config.SEEDS[0], rasio=rasio)
    model.fit(fitur_panel[kolom], fitur_panel["is_bencana"])

    ambang = evaluate.ambang_operasional(fitur_panel, fitur, jenis=terpilih["model"])
    (config.DATA_HASIL / "ambang_operasional.json").write_text(
        json.dumps(ambang, indent=2, ensure_ascii=False), encoding="utf-8")

    riwayat = panel_df.groupby("kabupaten_kota")["is_bencana"].mean().to_dict()
    prakiraan = forecast.ambil_prakiraan()
    hasil = forecast.prediksi(model, list(fitur), prakiraan, riwayat, ambang)
    hasil.to_csv(config.DATA_HASIL / "prakiraan_7hari.csv", index=False)
    print(f"ambang: Waspada={ambang['waspada']:.4f} Siaga={ambang['siaga']:.4f} "
          f"(dipilih di {ambang['tahun_validasi']}, FAR {ambang['far_waspada']:.0%}/{ambang['far_siaga']:.0%})")
    print(hasil["status"].value_counts().to_string())
    print(f"total prediksi: {len(hasil)} baris ({hasil['kabupaten_kota'].nunique()} wilayah x 7 hari)")
    return hasil


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("perintah", choices=["panel", "evaluasi", "forecast", "semua"])
    args = parser.parse_args(argv)

    if args.perintah == "panel":
        tulis_panel()
    elif args.perintah == "evaluasi":
        jalankan_evaluasi()
    elif args.perintah == "forecast":
        jalankan_forecast()
    elif args.perintah == "semua":
        terpilih, _ = jalankan_evaluasi()
        print(f"lanjut forecast dengan model {terpilih['model']} — jalankan `forecast` setelah model final ditulis")
    else:
        raise SystemExit("perintah `forecast` diisi pada T11")


if __name__ == "__main__":
    main()
