"""Model behavior tests untuk memverifikasi output, probabilitas, dan metrik model."""

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.features.preprocess import TARGET, buat_preprocessor, siapkan_fitur
from src.models.train import buat_model, hitung_metrik


def buat_data_model(n: int = 120, seed: int = 42) -> pd.DataFrame:
    """Membuat data uji kecil yang deterministik untuk menguji perilaku model."""
    rng = np.random.default_rng(seed)
    half = n // 2
    y = np.array([0] * half + [1] * half)
    lead_time = np.concatenate([
        rng.integers(0, 30, size=half),
        rng.integers(90, 240, size=half),
    ])
    adr = np.concatenate([
        rng.uniform(70.0, 120.0, size=half),
        rng.uniform(130.0, 220.0, size=half),
    ])
    df = pd.DataFrame({
        "hotel": (["City Hotel", "Resort Hotel"] * half)[:n],
        "lead_time": lead_time,
        "adr": adr,
        "deposit_type": ["No Deposit"] * half + ["Non Refund"] * half,
        "total_of_special_requests": [2] * half + [0] * half,
        "adults": [2] * n,
        "children": [0.0] * n,
        "babies": [0] * n,
        TARGET: y,
    })
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def latih_pipeline(
    nama: str = "logreg",
    params: dict | None = None,
    n_train: int = 120,
    seed: int = 42,
) -> Pipeline:
    """Melatih pipeline preprocessing dan model pada data sintetis kecil."""
    df_train = buat_data_model(n=n_train, seed=seed)
    x_train = siapkan_fitur(df_train)
    y_train = df_train[TARGET]
    model = Pipeline([
        ("prep", buat_preprocessor(x_train)),
        ("model", buat_model(nama, params or {})),
    ])
    model.fit(x_train, y_train)
    return model


def test_model_output_shape_dan_probabilitas():
    model = latih_pipeline("logreg", n_train=120, seed=42)
    df_test = buat_data_model(n=60, seed=99)
    x_test = siapkan_fitur(df_test)

    pred = model.predict(x_test)
    proba = model.predict_proba(x_test)

    assert pred.shape == (len(x_test),)
    assert set(np.unique(pred)).issubset({0, 1})
    assert proba.shape == (len(x_test), 2)
    assert np.all((proba >= 0.0) & (proba <= 1.0))
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_model_metrik_di_atas_ambang_minimum():
    model = latih_pipeline("logreg", n_train=120, seed=42)
    df_test = buat_data_model(n=60, seed=99)
    x_test = siapkan_fitur(df_test)
    y_test = df_test[TARGET]

    metrik = hitung_metrik(model, x_test, y_test, "test")

    assert set(metrik) == {
        "test_f1",
        "test_roc_auc",
        "test_precision",
        "test_recall",
    }
    assert metrik["test_f1"] >= 0.75
    assert metrik["test_roc_auc"] >= 0.85


@pytest.mark.parametrize(
    ("nama", "params"),
    [
        ("logreg", {}),
        ("random_forest", {"n_estimators": 10, "max_depth": 5}),
        ("xgboost", {"n_estimators": 10, "max_depth": 3}),
    ],
)
def test_model_algoritma_didukung(nama, params):
    model = latih_pipeline(nama, params=params, n_train=100, seed=7)
    df_test = buat_data_model(n=40, seed=13)
    x_test = siapkan_fitur(df_test)

    proba = model.predict_proba(x_test)

    assert proba.shape == (len(x_test), 2)
    assert np.all((proba >= 0.0) & (proba <= 1.0))
