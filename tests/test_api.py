from api.main import app
from fastapi.testclient import TestClient


client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_predict_endpoint():
    response = client.post("/predict")

    assert response.status_code == 200
