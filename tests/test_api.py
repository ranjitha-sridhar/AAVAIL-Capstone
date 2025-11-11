import pytest
from src.api import app

def test_api_prediction():
    client = app.test_client()
    response = client.post('/predict', json={'features': [{'feature1':1,'feature2':3}]})
    assert response.status_code == 200
    assert 'predictions' in response.get_json()
