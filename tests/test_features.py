import pandas as pd

from src.features.preprocess import (
    KOLOM_BOCOR,
    TARGET,
    buat_preprocessor,
    siapkan_fitur,
)


def contoh_data():
    return pd.DataFrame({
        "hotel": ["City Hotel", "Resort Hotel"], "lead_time": [10, 200],
        "agent": [9.0, None], "children": [0.0, None], "adr": [80.0, 120.0],
        "arrival_date_year": [2015, 2016], "reservation_status": ["Check-Out", "Canceled"],
        "country": ["PRT", None], TARGET: [0, 1],
    })


def test_kolom_bocor_dan_target_dibuang():
    x = siapkan_fitur(contoh_data())
    assert not set(x.columns) & {*KOLOM_BOCOR, TARGET, "arrival_date_year"}


def test_preprocessor_tanpa_nilai_hilang():
    x = siapkan_fitur(contoh_data())
    hasil = buat_preprocessor(x).fit_transform(x)
    assert hasil.shape[0] == 2
    assert not pd.isna(pd.DataFrame(hasil)).any().any()
