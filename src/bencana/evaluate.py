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
