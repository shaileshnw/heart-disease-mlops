import pytest
from fastapi.testclient import TestClient
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '../api'))

from app import app

client = TestClient(app)

def test_health_endpoint():
    """Test health check endpoint"""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_predict_endpoint():
    """Test prediction endpoint"""
    # Valid input data
    test_data = {
        "age": 52,
        "sex": 1,
        "cp": 0,
        "trestbps": 125,
        "chol": 212,
        "fbs": 0,
        "restecg": 1,
        "thalach": 168,
        "exang": 0,
        "oldpeak": 1.0,
        "slope": 2,
        "ca": 2,
        "thal": 3
    }
    
    response = client.post("/predict", json=test_data)
    assert response.status_code == 200
    
    result = response.json()
    assert "prediction" in result
    assert "probability" in result
    assert 0 <= result["probability"] <= 1
    assert result["prediction"] in [0, 1]

def test_invalid_input():
    """Test with invalid input"""
    invalid_data = {
        "age": 52,
        "sex": 1
        # Missing other features
    }
    
    response = client.post("/predict", json=invalid_data)
    assert response.status_code == 400