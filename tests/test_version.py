import os

import pytest


@pytest.fixture(scope="module")
def client():
    # Importing app constructs ClientApp() at module load, which builds a
    # PredictionPipeline. If the model artifact is unavailable this import may
    # fail; see the open question in the plan.
    from app import app

    app.config.update(TESTING=True)
    with app.test_client() as test_client:
        yield test_client


def test_version_returns_app_version(client, monkeypatch):
    monkeypatch.setenv("APP_VERSION", "9.9.9-test")
    response = client.get("/version")
    assert response.status_code == 200
    assert response.get_data(as_text=True) == "9.9.9-test"


def test_version_defaults_when_app_version_unset(client, monkeypatch):
    monkeypatch.delenv("APP_VERSION", raising=False)
    response = client.get("/version")
    assert response.status_code == 200
    assert response.get_data(as_text=True) == "1.0"
