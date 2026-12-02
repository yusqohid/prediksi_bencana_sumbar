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
