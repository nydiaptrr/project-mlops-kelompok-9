
from fastapi import FastAPI
from api.schemas import PredictionInput
from datetime import datetime
import json
import logging

logging.basicConfig(
    filename="api/prediction.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Hotel Booking Cancellation Prediction API",
    description="API untuk prediksi pembatalan reservasi hotel",
    version="1.0.0"
)

MODEL_VERSION = "not_loaded"


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_version": MODEL_VERSION
    }


@app.post("/predict")
def predict(data: PredictionInput):
    input_data = data.model_dump()

    # Placeholder sampai model MLflow tersedia
    result = {
        "message": "Input berhasil diterima dan divalidasi",
        "model_version": MODEL_VERSION,
        "input_data": input_data
    }

    logger.info(json.dumps({
        "timestamp": datetime.now().isoformat(),
        "input": input_data,
        "output": result,
        "model_version": MODEL_VERSION
    }))

    return result
