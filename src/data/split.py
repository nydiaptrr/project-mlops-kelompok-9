"""Pembagian data tetap: referensi 2015-2016, batch baru, dan holdout."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.validate import RAW_PATH, clean, validate

LEAKAGE_COLUMNS = [
    "reservation_status",
    "reservation_status_date",
    "assigned_room_type",
    "booking_changes",
    "country",
    "days_in_waiting_list",
    "required_car_parking_spaces",
]
OUTPUT_DIR = Path("data/processed")
SEED = 42


def split_data(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Kembalikan train, val, test, new_batch, dan holdout."""
    df = df.drop(columns=LEAKAGE_COLUMNS, errors="ignore")
    year = df["arrival_date_year"]
    august = df["arrival_date_month"] == "August"

    reference = df[year.isin([2015, 2016])]
    train, rest = train_test_split(
        reference,
        test_size=0.30,
        stratify=reference["is_canceled"],
        random_state=SEED,
    )
    val, test = train_test_split(
        rest, test_size=0.50, stratify=rest["is_canceled"], random_state=SEED
    )
    return {
        "train": train,
        "val": val,
        "test": test,
        "new_batch": df[(year == 2017) & ~august],
        "holdout": df[(year == 2017) & august],
    }


if __name__ == "__main__":
    data = validate(clean(pd.read_csv(RAW_PATH)))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in split_data(data).items():
        part.to_csv(OUTPUT_DIR / f"{name}.csv", index=False)
        print(f"{name}: {len(part)} baris, batal {part['is_canceled'].mean():.2%}")