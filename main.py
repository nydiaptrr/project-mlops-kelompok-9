from fastapi import FastAPI

app = FastAPI(
    title="Hotel Booking Cancellation Prediction API",
    description="API untuk prediksi pembatalan reservasi hotel",
    version="1.0.0"
)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_version": "not_loaded"
    }


@app.post("/predict")
def predict():
    return {
        "message": "Endpoint prediksi sudah disiapkan. Model akan diintegrasikan setelah proses training."
    }
