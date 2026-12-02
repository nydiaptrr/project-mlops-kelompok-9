import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow.tracking import MlflowClient

from api.schemas import PredictionInput

BASE_DIR = Path(__file__).resolve().parent.parent


LOG_PATH = BASE_DIR / "api" / "prediction.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    filename=str(LOG_PATH),
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "sqlite:///mlflow.db",
)
MLRUNS_DIR = Path(os.getenv("MLRUNS_DIR", str(BASE_DIR / "mlruns")))

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

MODEL_NAME = "hotel-cancellation"
MODEL_ALIAS = "champion"
MODEL_VERSION = "unknown"



def cari_model_lokal(source: str):

    model_id = source.rstrip("/").split("/")[-1]
    for folder in MLRUNS_DIR.glob(f"*/models/{model_id}/artifacts"):
        if (folder / "MLmodel").exists():
            return folder
    return None


def load_model():
    """Memuat model champion dari MLflow Registry lewat alias."""
    global MODEL_VERSION

    try:
        info = MlflowClient().get_model_version_by_alias(
            MODEL_NAME, MODEL_ALIAS
        )
        lokal = cari_model_lokal(info.source)
        model_uri = (
            str(lokal) if lokal else f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
        )
        loaded_model = mlflow.pyfunc.load_model(model_uri)
        MODEL_VERSION = str(info.version)

        logger.info(
            "Model dimuat: %s, alias=%s, version=%s, sumber=%s",
            MODEL_NAME,
            MODEL_ALIAS,
            MODEL_VERSION,
            model_uri,
        )
        return loaded_model

    except Exception as exc:
        raise RuntimeError(
            f"Gagal memuat model {MODEL_NAME}@{MODEL_ALIAS}: {exc}"
        ) from exc


model = None

if os.getenv("CI") != "true":
    model = load_model()


app = FastAPI(
    title="Hotel Booking Cancellation Prediction API",
    description="API untuk prediksi pembatalan reservasi hotel",
    version="1.0.0",
)


@app.get("/health")
def health_check():
    return {
        "status": "healthy" if model is not None else "unavailable",
        "model_name": MODEL_NAME,
        "model_alias": MODEL_ALIAS,
        "model_version": MODEL_VERSION,
    }


@app.post("/predict")
def predict(data: PredictionInput):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model belum berhasil dimuat.",
        )

    input_data = data.model_dump()
    features = pd.DataFrame([input_data])


    for kolom in ("agent", "company"):
        features[kolom] = features[kolom].fillna(0).astype(int).astype(str)

    try:
        prediction = int(model.predict(features)[0])
    except Exception as exc:
        logger.exception("Gagal melakukan prediksi")
        raise HTTPException(
            status_code=500,
            detail=f"Prediksi gagal: {exc}",
        ) from exc

    result = {
        "prediction": prediction,
        "prediction_label": "Canceled" if prediction == 1 else "Not Canceled",
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
    }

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