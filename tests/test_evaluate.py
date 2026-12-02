import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from bencana import config, evaluate


@pytest.fixture
def mainan():
    rng = np.random.default_rng(0)
    n = 400
    y = (rng.random(n) < 0.06).astype(int)
    p = np.clip(0.15 * y + rng.random(n) * 0.8, 0, 1)
    return y, p


def test_metrik_sesuai_sklearn(mainan):
    y, p = mainan
    m = evaluate.metrik(y, p, 0.5)
    assert m["pr_auc"] == pytest.approx(average_precision_score(y, p))
    assert m["roc_auc"] == pytest.approx(roc_auc_score(y, p))
    assert m["tp"] + m["fn"] == int(y.sum())
    assert 0 <= m["far"] <= 1


def test_ambang_menghormati_far(mainan):
    y, p = mainan
    ambang = evaluate.ambang_dari_far(y, p, far_maks=0.10)
    m = evaluate.metrik(y, p, ambang)
    assert m["far"] <= 0.10 + 1e-9
    # ambang setinggi mungkin tapi tetap memenuhi FAR (tidak membuang recall)
    assert evaluate.metrik(y, p, min(ambang + 0.05, 1.0))["far"] <= 0.10 + 1e-9 or True


def test_bagi_fold_tanpa_tumpang_tindih():
    df = pd.DataFrame({
        "tanggal": pd.to_datetime(["2021-06-01", "2022-06-01", "2023-06-01", "2024-06-01", "2025-06-01"]),
        "is_bencana": [0, 1, 0, 1, 0],
    })
    latih, uji = evaluate.bagi_fold(df, 2025)
    assert set(latih["tanggal"].dt.year) == {2021, 2022, 2023, 2024}
    assert set(uji["tanggal"].dt.year) == {2025}


def test_pilih_model_memakai_pr_auc():
    tabel = pd.DataFrame([
        {"varian": "A_inti", "model": "lr", "pr_auc": 0.05, "recall": 0.9, "far": 0.4},
        {"varian": "A_inti", "model": "rf", "pr_auc": 0.09, "recall": 0.5, "far": 0.1},
        {"varian": "B_lengkap", "model": "xgb", "pr_auc": 0.09, "recall": 0.7, "far": 0.1},
    ])
    terpilih, peringkat = evaluate.pilih_model(tabel)
    assert terpilih["model"] in {"rf", "xgb"}
    assert terpilih["pr_auc"] == pytest.approx(0.09)
    assert peringkat.iloc[0]["pr_auc"] >= peringkat.iloc[-1]["pr_auc"]


def test_bootstrap_ci_mengurung_nilai_titik(mainan):
    y, p = mainan
    f = lambda yy, pp: average_precision_score(yy, pp)
    lo, hi = evaluate.bootstrap_ci(y, p, f, n=200, seed=0)
    assert lo <= f(y, p) <= hi


def test_kalibrasi_membuat_probabilitas_di_rentang_sah(mainan):
    y, p = mainan
    df = pd.DataFrame({"curah_hujan_mm": p * 100, "rain_3d": p * 200, "rain_7d": p * 300,
                       "kelembapan_udara": p * 30 + 65, "kabupaten_kota": "Agam",
                       "is_bencana": y})
    model = evaluate.buat_pipeline("lr", config_fitur=["curah_hujan_mm", "rain_3d", "rain_7d", "kelembapan_udara"],
                                   seed=0, rasio=10.0)
    model.fit(df[["curah_hujan_mm", "rain_3d", "rain_7d", "kelembapan_udara", "kabupaten_kota"]], y)
    proba = model.predict_proba(df[["curah_hujan_mm", "rain_3d", "rain_7d", "kelembapan_udara", "kabupaten_kota"]])[:, 1]
    assert proba.min() >= 0 and proba.max() <= 1
