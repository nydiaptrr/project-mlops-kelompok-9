"""Pemilihan fitur dan preprocessing data reservasi hotel."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "is_canceled"

# Dibuang sesuai proposal (kebocoran data)
KOLOM_BOCOR = [
    "reservation_status", "reservation_status_date", "assigned_room_type",
    "booking_changes", "country", "days_in_waiting_list",
    "required_car_parking_spaces",
]
# Hanya dipakai untuk membagi data, bukan fitur
KOLOM_PEMBAGI = ["arrival_date_year"]
KOLOM_KATEGORI = [
    "hotel", "arrival_date_month", "meal", "market_segment",
    "distribution_channel", "reserved_room_type", "deposit_type",
    "agent", "company", "customer_type",
]


def siapkan_fitur(df: pd.DataFrame, buang_tambahan=()) -> pd.DataFrame:
    """Membuang kolom target/bocor dan merapikan tipe data."""
    buang = [TARGET, *KOLOM_BOCOR, *KOLOM_PEMBAGI, *buang_tambahan]
    x = df.drop(columns=[c for c in buang if c in df.columns])
    for kolom in x.columns:
        if kolom in KOLOM_KATEGORI:
            # agent/company berupa ID, jadi diperlakukan sebagai kategori
            if kolom in ("agent", "company"):
                x[kolom] = x[kolom].fillna(0).astype(int).astype(str)
            else:
                x[kolom] = x[kolom].fillna("Unknown").astype(str)
        else:
            x[kolom] = x[kolom].astype(float)
    return x


def buat_preprocessor(x: pd.DataFrame) -> ColumnTransformer:
    kategori = [c for c in x.columns if c in KOLOM_KATEGORI]
    numerik = [c for c in x.columns if c not in kategori]
    pipa_numerik = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    return ColumnTransformer([
        ("num", pipa_numerik, numerik),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), kategori),
    ])
