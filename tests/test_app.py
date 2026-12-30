import pytest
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
