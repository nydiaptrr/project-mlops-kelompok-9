import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from src.data.split import LEAKAGE_COLUMNS, split_data
from src.data.validate import clean, validate


def make_data(n=200):
    # data tiruan, karena data asli tidak ada di GitHub Actions
    return pd.DataFrame(
        {
            "hotel": ["City Hotel"] * n,
            "is_canceled": [0, 1] * (n // 2),
            "lead_time": [10] * n,
            "arrival_date_year": [2015, 2016, 2017, 2017] * (n // 4),
            "arrival_date_month": ["July", "July", "July", "August"] * (n // 4),
            "adults": [2] * n,
            "children": [0.0] * n,
            "babies": [0] * n,
            "adr": [100.0] * n,
            "reservation_status": ["Check-Out"] * n,
        }
    )


def test_clean_removes_bad_rows():
    df = make_data()
    df.loc[0, "adr"] = -6.38
    df.loc[1, "adults"] = 0
    df.loc[2, "children"] = None
    result = clean(df)
    assert len(result) == len(df) - 2
    assert result["children"].isna().sum() == 0


def test_validate_rejects_wrong_target():
    df = clean(make_data())
    df.loc[0, "is_canceled"] = 5
    with pytest.raises(SchemaErrors):
        validate(df)


def test_split_has_no_leakage_or_overlap():
    parts = split_data(validate(clean(make_data())))
    for part in parts.values():
        assert not set(LEAKAGE_COLUMNS) & set(part.columns)
    index = [i for part in parts.values() for i in part.index]
    assert len(index) == len(set(index))
    assert set(parts["holdout"]["arrival_date_month"]) == {"August"}