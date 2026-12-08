"""End-to-end HTTP test script for the Customer Churn Prediction FastAPI service."""

from __future__ import annotations

import requests

BASE_URL = "http://127.0.0.1:8000"


def test_predict_endpoint() -> None:
    """Send a sample customer payload to /predict and validate the response."""
    session = requests.Session()
    session.trust_env = False

    health_response = session.get(f"{BASE_URL}/health", timeout=5)
    assert health_response.status_code == 200, (
        f"Expected status 200 from /health, got {health_response.status_code}"
    )
    health_data = health_response.json()
    assert health_data == {"status": "healthy", "model_loaded": True}, (
        f"Unexpected health response: {health_data}"
    )

    sample_payload = {
        "tenure": 6,
        "MonthlyCharges": 89.50,
        "TotalCharges": 537.00,
        "Contract": "Month-to-month",
        "PaymentMethod": "Electronic check",
        "InternetService": "Fiber optic",
        "TechSupport": "No",
    }

    response = session.post(f"{BASE_URL}/predict", json=sample_payload, timeout=5)
    assert response.status_code == 200, (
        f"Expected status 200 from /predict, got {response.status_code}: {response.text}"
    )

    result = response.json()
    assert result["churn_prediction"] in (0, 1), f"Invalid churn_prediction: {result}"
    assert 0.0 <= result["churn_probability"] <= 1.0, f"Invalid churn_probability: {result}"
    assert result["risk_segment"] in ("High Risk", "Medium Risk", "Low Risk"), (
        f"Invalid risk_segment: {result}"
    )

    print("Health check response:", health_data)
    print("Prediction response:", result)
    print("API test passed successfully!")


if __name__ == "__main__":
    test_predict_endpoint()
