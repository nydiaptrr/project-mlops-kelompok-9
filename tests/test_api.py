from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

mock_model = MagicMock()
mock_model.predict.return_value = [0]

with patch(
    "mlflow.sklearn.load_model",
    return_value=mock_model,
):
    from api.main import app

import api.main as api_main

api_main.model = mock_model
api_main.MODEL_VERSION = "1"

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


def _payload_valid():
    return {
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


def test_predict_menolak_kategori_tidak_dikenal():
    payload = _payload_valid()
    payload["hotel"] = "Hotel Bintang Tujuh"

    assert client.post("/predict", json=payload).status_code == 422


def test_predict_menolak_nilai_negatif():
    payload = _payload_valid()
    payload["lead_time"] = -5

    assert client.post("/predict", json=payload).status_code == 422


def test_predict_menolak_reservasi_tanpa_tamu():
    payload = _payload_valid()
    payload["adults"] = 0

    assert client.post("/predict", json=payload).status_code == 422


def test_predict_menolak_bulan_tidak_valid():
    payload = _payload_valid()
    payload["arrival_date_month"] = "Juli"

    assert client.post("/predict", json=payload).status_code == 422