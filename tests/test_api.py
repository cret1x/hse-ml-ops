import pytest
from fastapi.testclient import TestClient

from api import app
from train import save_pipeline


def test_predict_loads_pipeline_and_returns_price(
    fitted_pipeline, prediction_features, tmp_path, monkeypatch
):
    save_pipeline(fitted_pipeline, tmp_path / "model.pkl")
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    payload = prediction_features.iloc[0].dropna().to_dict()
    expected_price = fitted_pipeline.predict(prediction_features.iloc[[0]])[0]

    with TestClient(app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert response.json() == {"prediction": pytest.approx(expected_price)}
