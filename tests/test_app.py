import base64
from unittest.mock import patch

import pytest

# Patch PredictionPipeline before importing app so no model file is needed.
with patch("cnnClassifier.pipeline.predict.PredictionPipeline"):
    from app import app

@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client

def test_predict_no_image(client):
    response = client.post('/predict', json={})
    assert response.status_code == 400
    assert response.get_json() == {"error": "Request body must contain 'image' field"}

def test_predict_invalid_base64_returns_400(client):
    response = client.post('/predict', json={'image': 'not-valid-base64!!'})
    assert response.status_code == 400
    assert response.get_json() == {"error": "Invalid base64 image"}

def test_predict_valid_base64_is_not_rejected(client):
    # Make the mocked pipeline return a JSON-serializable result.
    import app as app_module
    app_module.clApp.classifier.predict.return_value = {"class": "fake"}
    payload = base64.b64encode(b'fake-image-bytes').decode('ascii')
    response = client.post('/predict', json={'image': payload})
    # A valid image must not be rejected with 400.
    assert response.status_code != 400
