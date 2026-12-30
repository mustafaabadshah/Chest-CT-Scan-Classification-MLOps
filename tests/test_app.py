import sys
import types

import pytest


def _install_pipeline_stub():
    """Replace cnnClassifier.pipeline.predict.PredictionPipeline with a stub.

    The Flask app builds a PredictionPipeline at import time, so the stub is
    installed before importing app to avoid needing a model file.
    """
    stub_module = types.ModuleType("cnnClassifier.pipeline.predict")

    class PredictionPipelineStub:
        result = {"class": "lung_opacity", "scores": [0.9]}

        def __init__(self, filename):
            self.filename = filename

        def predict(self):
            return self.result

    stub_module.PredictionPipeline = PredictionPipelineStub
    sys.modules["cnnClassifier.pipeline.predict"] = stub_module
    return PredictionPipelineStub


_PredictionPipelineStub = _install_pipeline_stub()

from app import app  # noqa: E402  (import after stub install)

@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client

def test_predict_no_image(client):
    response = client.post('/predict', json={})
    assert response.status_code == 400
    assert response.get_json() == {"error": "Request body must contain 'image' field"}

def test_predict_non_json_body(client):
    response = client.post(
        '/predict',
        data='this is not json',
        content_type='text/plain',
    )
    assert response.status_code == 400
    assert response.get_json() == {"error": "Request body must be valid JSON"}

def test_predict_json_array_body(client):
    response = client.post(
        '/predict',
        data='[1, 2, 3]',
        content_type='application/json',
    )
    assert response.status_code == 400
    assert response.get_json() == {"error": "Request body must be valid JSON"}

def test_predict_valid_json_returns_result(client):
    response = client.post('/predict', json={'image': 'aGVsbG8='})
    assert response.status_code == 200
    assert response.get_json() == _PredictionPipelineStub.result
