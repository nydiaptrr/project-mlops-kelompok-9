
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

# Model tiruan agar pengujian tidak membutuhkan file model MLflow.
mock_model = MagicMock()
mock_model.predict.return_value = [0]

# Patch loader sebelum api.main diimpor.
with patch(
    "mlflow.sklearn.load_model",
    return_value=mock_model,
):
    from api.main import app

# Pasang model tiruan secara langsung.
# Ini diperlukan karena GitHub Actions menggunakan CI=true,
# sehingga api.main tidak memuat model asli.
import api.main as api_main

api_main.model = mock_model

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_name"] == "hotel-cancellation"
    assert response.json()["model_version"] == "1"


def test_predict_endpoint():
    payload = {
        "hotel": "Resort Hotel",
        "lead_time": 100,
        "arrival_date_month": "July",
        "arrival_date_week_number": 27,
        "arrival_date_day_of_month": 10,
        "stays_in_weekend_nights": 1,
        "stays_in_week_nights": 2,
        "adults": 2,
        "children": 0,
        "babies": 0,
        "meal": "BB",
        "market_segment": "Online TA",
        "distribution_channel": "TA/TO",
        "is_repeated_guest": 0,
        "previous_cancellations": 0,
        "previous_bookings_not_canceled": 1,
        "reserved_room_type": "A",
        "deposit_type": "No Deposit",
        "agent": 0,
        "company": 0,
        "customer_type": "Transient",
        "adr": 100.0,
        "total_of_special_requests": 1,
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] == 0
    assert result["prediction_label"] == "Not Canceled"
    assert result["model_name"] == "hotel-cancellation"
    assert result["model_version"] == "1"


def test_predict_invalid_input():
    response = client.post("/predict", json={})

    assert response.status_code == 422
