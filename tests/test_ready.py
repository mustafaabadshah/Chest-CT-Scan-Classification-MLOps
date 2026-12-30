import os
from unittest.mock import patch

import pytest

from app import app


@pytest.fixture
def client():
    app.testing = True
    return app.test_client()


def test_ready_when_model_exists(client):
    with patch("app.os.path.exists", return_value=True):
        response = client.get("/ready")
    assert response.status_code == 200
    assert response.get_data(as_text=True) == "ready"


def test_ready_when_model_missing(client):
    with patch("app.os.path.exists", return_value=False):
        response = client.get("/ready")
    assert response.status_code == 503
