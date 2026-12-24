from fastapi.testclient import TestClient

from src.predict import app

VALID_HOUSE_PAYLOAD = {
    "MedInc": 8.3252,
    "HouseAge": 41.0,
    "AveRooms": 6.9841,
    "AveBedrms": 1.0238,
    "Population": 322.0,
    "AveOccup": 2.5556,
    "Latitude": 37.88,
    "Longitude": -122.23,
}


def test_health_endpoint_ready():
    """Verifies startup lifespan loads model.pkl and /health returns 200 OK."""
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "healthy"
        assert body["model_loaded"] is True


def test_predict_endpoint_valid_payload():
    """Verifies /predict serves a realistic California house price from raw features."""
    with TestClient(app) as client:
        response = client.post("/predict", json=VALID_HOUSE_PAYLOAD)
        assert response.status_code == 200
        body = response.json()
        assert "predicted_house_value" in body
        assert 0.1 < body["predicted_house_value"] < 10.0


def test_predict_endpoint_rejects_garbage_with_422():
    """Verifies Pydantic border guard blocks invalid data cleanly with HTTP 422."""
    bad_payload = dict(VALID_HOUSE_PAYLOAD, MedInc="banana")
    with TestClient(app) as client:
        response = client.post("/predict", json=bad_payload)
        assert response.status_code == 422
