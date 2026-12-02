"""Pemisahan kronologis, metrik, kalibrasi, dan pemilihan model."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from . import config


def bagi_fold(df: pd.DataFrame, tahun_uji: int):
    tahun = df["tanggal"].dt.year
    return df[tahun < tahun_uji].copy(), df[tahun == tahun_uji].copy()


def metrik(y, p, ambang: float) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    pred = (p >= ambang).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    return {
        "ambang": round(float(ambang), 4),
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "recall": tp / (tp + fn) if (tp + fn) else np.nan,
        "precision": tp / (tp + fp) if (tp + fp) else np.nan,
        "far": fp / (fp + tn) if (fp + tn) else np.nan,
        "brier": float(brier_score_loss(y, p)),
        "tp": tp, "fn": fn, "fp": fp,
    }


def ambang_dari_far(y_val, p_val, far_maks: float = config.FAR_MAKS) -> float:
    """Ambang terendah yang masih menahan false-alert rate <= far_maks."""
    y_val = np.asarray(y_val).astype(int)
    p_val = np.asarray(p_val, dtype=float)
    negatif = y_val == 0
    if negatif.sum() == 0:
        return 0.5
    ambang = float(np.nextafter(p_val.max(), np.inf))
    for kandidat in np.unique(np.round(p_val, 4))[::-1]:
        if (p_val[negatif] >= kandidat).sum() / negatif.sum() <= far_maks:
            ambang = float(kandidat)
    return ambang


def buat_pipeline(jenis: str, config_fitur: list[str], seed: int, rasio: float):
    """Pipeline + kalibrasi isotonic (3-fold) supaya output boleh dibaca sebagai probabilitas."""
    penskala = StandardScaler() if jenis == "lr" else "passthrough"
    prep = ColumnTransformer([
        ("num", penskala, config_fitur),
        ("cat", OneHotEncoder(handle_unknown="ignore"), config.KATEGORIKAL),
    ])
    if jenis == "lr":
        clf = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed)
    elif jenis == "rf":
        clf = RandomForestClassifier(n_estimators=400, max_depth=8, min_samples_leaf=10,
                                     class_weight="balanced_subsample", random_state=seed, n_jobs=-1)
    elif jenis == "xgb":
        clf = XGBClassifier(n_estimators=300, learning_rate=0.04, max_depth=4,
                            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=rasio,
                            eval_metric="aucpr", random_state=seed, n_jobs=-1)
    else:
        raise ValueError(f"jenis model tidak dikenal: {jenis}")
    dasar = Pipeline([("prep", prep), ("clf", clf)])
    return CalibratedClassifierCV(estimator=dasar, method="isotonic", cv=3)


def jalankan_evaluasi(panel: pd.DataFrame, varian: dict | None = None,
                      tahun_uji=config.TAHUN_UJI, seeds=config.SEEDS,
                      model=("lr", "rf", "xgb")) -> pd.DataFrame:
    """Rolling-origin: latih < tahun_validasi, validasi = tahun_uji-1, uji = tahun_uji."""
    varian = config.VARIAN_FITUR if varian is None else varian
    baris = []
    for nama_varian, fitur in varian.items():
        kolom = list(fitur) + config.KATEGORIKAL
        for tahun in tahun_uji:
            train, test = bagi_fold(panel, tahun)
            latih = train[train["tanggal"].dt.year < tahun - 1]
            valid = train[train["tanggal"].dt.year == tahun - 1]
            if latih["is_bencana"].sum() < 10 or valid["is_bencana"].sum() < 5:
                continue
            rasio = (latih["is_bencana"] == 0).sum() / max(int(latih["is_bencana"].sum()), 1)
            for jenis in model:
                for seed in seeds:
                    pipe = buat_pipeline(jenis, list(fitur), seed, rasio)
                    pipe.fit(latih[kolom], latih["is_bencana"])
                    p_valid = pipe.predict_proba(valid[kolom])[:, 1]
                    ambang = ambang_dari_far(valid["is_bencana"], p_valid)
                    p_test = pipe.predict_proba(test[kolom])[:, 1]
                    baris.append({"varian": nama_varian, "model": jenis, "tahun_uji": tahun,
                                  "seed": seed, **metrik(test["is_bencana"], p_test, ambang)})
    return pd.DataFrame(baris)


def ringkaskan(tabel: pd.DataFrame) -> pd.DataFrame:
    """Rata-rata per (varian, model). Kolom metrik yang tidak ada dilewati."""
    metrik_tersedia = [c for c in ("pr_auc", "roc_auc", "recall", "far", "brier", "ambang")
                       if c in tabel.columns]
    agregasi = {c: (c, "mean") for c in metrik_tersedia}
    if "pr_auc" in agregasi:
        agregasi["pr_auc_sd"] = ("pr_auc", "std")
    agg = tabel.groupby(["varian", "model"], as_index=False).agg(**agregasi)
    urut = [c for c in ("pr_auc", "recall") if c in agg.columns]
    return agg.sort_values(urut, ascending=False).reset_index(drop=True)


def pilih_model(tabel: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Kriteria: rata-rata PR-AUC tertinggi; tie-break recall tertinggi."""
    peringkat = ringkaskan(tabel)
    terpilih = peringkat.iloc[0].to_dict()
    return terpilih, peringkat


def bootstrap_ci(y, p, fungsi, n: int = 1000, alpha: float = 0.05, seed: int = 0):
    """CI stratifikasi: resample kasus positif dan negatif terpisah."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    idx_pos = np.flatnonzero(y == 1)
    idx_neg = np.flatnonzero(y == 0)
    nilai = []
    for _ in range(n):
        ambil = np.concatenate([rng.choice(idx_pos, idx_pos.size, replace=True),
                                rng.choice(idx_neg, idx_neg.size, replace=True)])
        nilai.append(float(fungsi(y[ambil], p[ambil])))
    lo, hi = np.nanpercentile(nilai, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def ambang_operasional(panel: pd.DataFrame, fitur, jenis: str = "lr",
                       tahun_validasi: int = 2024, seeds=config.SEEDS) -> dict:
    """Ambang Waspada/Siaga dipilih di tahun validasi, bukan ditulis tangan.

    Probabilitas model ini terkalibrasi pada prevalensi arsip (≈0,8%), sehingga nilai
    0,30/0,60 hampir tidak pernah tercapai. Ambang di sini adalah titik operasi pada
    false-alert rate 10% (Waspada) dan 3% (Siaga), diambil sebagai median lintas seed.
    """
    latih = panel[panel["tanggal"].dt.year < tahun_validasi]
    valid = panel[panel["tanggal"].dt.year == tahun_validasi]
    kolom = list(fitur) + config.KATEGORIKAL
    rasio = (latih["is_bencana"] == 0).sum() / max(int(latih["is_bencana"].sum()), 1)
    nilai = {"waspada": [], "siaga": []}
    for seed in seeds:
        pipe = buat_pipeline(jenis, list(fitur), seed, rasio)
        pipe.fit(latih[kolom], latih["is_bencana"])
        p = pipe.predict_proba(valid[kolom])[:, 1]
        nilai["waspada"].append(ambang_dari_far(valid["is_bencana"], p, config.FAR_MAKS))
        nilai["siaga"].append(ambang_dari_far(valid["is_bencana"], p, config.FAR_KETAT))
    return {
        "waspada": float(np.median(nilai["waspada"])),
        "siaga": float(np.median(nilai["siaga"])),
        "tahun_validasi": int(tahun_validasi),
        "far_waspada": config.FAR_MAKS,
        "far_siaga": config.FAR_KETAT,
        "seeds": list(seeds),
    }
