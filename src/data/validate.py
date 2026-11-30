"""Pembersihan dan validasi data reservasi hotel."""
import pandas as pd
import pandera.pandas as pa

RAW_PATH = "data/hotel_bookings.csv"

SCHEMA = pa.DataFrameSchema(
    {
        "hotel": pa.Column(str, pa.Check.isin(["City Hotel", "Resort Hotel"])),
        "is_canceled": pa.Column(int, pa.Check.isin([0, 1])),
        "lead_time": pa.Column(int, pa.Check.ge(0)),
        "arrival_date_year": pa.Column(int, pa.Check.isin([2015, 2016, 2017])),
        "adults": pa.Column(int, pa.Check.ge(0)),
        "children": pa.Column(int, pa.Check.ge(0)),
        "babies": pa.Column(int, pa.Check.ge(0)),
        "adr": pa.Column(float, pa.Check.in_range(0, 5000)),
    }
)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Isi nilai hilang dan buang baris yang tidak wajar."""
    df = df.copy()
    df["children"] = df["children"].fillna(0).astype(int)
    guests = df["adults"] + df["children"] + df["babies"]
    keep = (guests > 0) & df["adr"].between(0, 5000)
    return df[keep].reset_index(drop=True)


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Gagal dengan error jika data tidak sesuai skema."""
    return SCHEMA.validate(df, lazy=True)


if __name__ == "__main__":
    raw = pd.read_csv(RAW_PATH)
    data = validate(clean(raw))
    print(f"Valid: {len(data)} baris (dibuang {len(raw) - len(data)})")