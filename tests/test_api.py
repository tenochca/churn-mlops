from fastapi.testclient import TestClient
from churn_mlops.api import app

VALID = {
      "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
      "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
      "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
      "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
      "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
      "PaymentMethod": "Electronic check", "MonthlyCharges": 70.35, "TotalCharges": 151.65
}

def test_client_health(client):
    assert client.get("/health").json() == {"status" : "ok"}


def test_predict_valid(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["churn_probability"] <= 1
    assert isinstance(body["churn"], bool)

def test_predict_missing_total_charges(client):
    r = client.post("/predict", json={**VALID, "tenure": 0, "TotalCharges": None})
    assert r.status_code == 200


def test_predict_rejects_bad_contract(client):
    r = client.post("/predict", json={**VALID, "Contract": "Three year"})
    assert r.status_code == 422


def test_predict_rejects_negative_tenure(client):
    r = client.post("/predict", json={**VALID, "tenure": -1})
    assert r.status_code == 422


def test_threshold_changes_decision(client):
    low = client.post("/predict?threshold=0.0", json=VALID).json()
    high = client.post("/predict?threshold=1.0", json=VALID).json()
    assert low["churn"] is True
    assert high["churn"] is False
