
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI

from api.schemas import PredictionInput

# Konfigurasi MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")

MODEL_NAME = "hotel-cancellation"
MODEL_ALIAS = "champion"
MODEL_VERSION = "1"

# Lokasi model relatif terhadap folder utama project
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "mlruns"
    / "1"
    / "models"
    / "m-de3290376faa4cbbbe997dc8f323f1d6"
    / "artifacts"
)


def load_model():
    """Memuat model asli dari MLflow."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan di: {MODEL_PATH}"
        )

    return mlflow.sklearn.load_model(str(MODEL_PATH))


# Saat CI, model tiruan dipasang oleh tests/test_api.py.
# Saat aplikasi normal, model asli wajib tersedia.
model = None

if os.getenv("CI") != "true":
    model = load_model()


# Logging prediksi
LOG_PATH = BASE_DIR / "api" / "prediction.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    filename=str(LOG_PATH),
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)

# FastAPI
app = FastAPI(
    title="Hotel Booking Cancellation Prediction API",
    description="API untuk prediksi pembatalan reservasi hotel",
    version="1.0.0",
)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
    }


@app.post("/predict")
def predict(data: PredictionInput):
    if model is None:
        raise RuntimeError("Model belum berhasil dimuat.")

    input_data = data.model_dump()

    features = pd.DataFrame([input_data])

    # Samakan tipe data dengan preprocessing saat training
    features["agent"] = (
        features["agent"].fillna(0).astype(int).astype(str)
    )
    features["company"] = (
        features["company"].fillna(0).astype(int).astype(str)
    )

    prediction = int(model.predict(features)[0])

    result = {
        "prediction": prediction,
        "prediction_label": (
            "Canceled" if prediction == 1 else "Not Canceled"
        ),
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
    }

    # Catat input, output, timestamp, dan versi model
    logger.info(
        json.dumps(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),  # noqa: UP017
                "input": input_data,
                "output": result,
                "model_version": MODEL_VERSION,
            }
        )
    )

    return result
