
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_predict_endpoint():
    payload = {
        "lead_time": 100,
        "adults": 2,
        "children": 0,
        "babies": 0,
        "stays_in_weekend_nights": 1,
        "stays_in_week_nights": 2,
        "previous_cancellations": 0,
        "previous_bookings_not_canceled": 1,
        "adr": 100.0,
        "total_of_special_requests": 1
    }

    response = client.post("/predict", json=payload)
    assert response.status_code == 200


def test_predict_invalid_input():
    response = client.post("/predict", json={})
    assert response.status_code == 422
