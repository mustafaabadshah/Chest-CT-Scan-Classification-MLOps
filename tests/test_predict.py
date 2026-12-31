"""Tests for the /predict endpoint's request validation."""
from unittest import mock

import pytest

# app.py instantiates ClientApp (and therefore PredictionPipeline) at import
# time, so patch the pipeline before importing the app module.
with mock.patch("cnnClassifier.pipeline.predict.PredictionPipeline"):
    import app as flask_app


@pytest.fixture()
def client():
    flask_app.app.config["TESTING"] = True
    with flask_app.app.test_client() as test_client:
        yield test_client


def test_predict_rejects_non_json_body(client):
    response = client.post(
        "/predict",
        data="this is not json",
        content_type="text/plain",
    )
    assert response.status_code == 400
    assert response.get_json() == {"error": "Request body must be valid JSON"}


def test_predict_requires_image_field(client):
    response = client.post("/predict", json={"not_image": "abc"})
    assert response.status_code == 400
    assert "image" in response.get_json()["error"]
