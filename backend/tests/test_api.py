"""
End-to-end tests for the Flask API.

These exercise the real app (including loading the shipped ensemble model, if
present). Model-dependent assertions are skipped gracefully when the serialized
model artifacts are not available, so the suite still runs in a bare checkout.
"""

import os

import numpy as np
import pytest

import app as flask_app
from config.settings import SIGNAL_LENGTH


MODEL_AVAILABLE = os.path.exists(flask_app.ENSEMBLE_PATH) and os.path.exists(
    flask_app.SCALER_PATH
)


@pytest.fixture
def client():
    flask_app.app.config["TESTING"] = True
    with flask_app.app.test_client() as c:
        yield c


def test_health_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["status"] == "ok"
    assert "model_ready" in body


def test_demo_returns_signal(client):
    resp = client.get("/demo?seizure=true&seed=42")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["requested"] == "seizure"
    assert len(body["eeg_values"]) > 0


def test_metrics_endpoint(client):
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert resp.get_json() is not None


def test_predict_rejects_missing_key(client):
    resp = client.post("/predict", json={"not_eeg": [1, 2, 3]})
    assert resp.status_code == 400


def test_predict_rejects_non_json(client):
    resp = client.post("/predict", data="raw text", content_type="text/plain")
    assert resp.status_code == 400


@pytest.mark.skipif(not MODEL_AVAILABLE, reason="serialized model not present")
def test_predict_returns_valid_prediction(client):
    rng = np.random.RandomState(3)
    eeg = (rng.randn(SIGNAL_LENGTH) * 2.0).tolist()
    resp = client.post("/predict", json={"eeg": eeg})
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["prediction"] in ("Seizure", "Normal")
    assert 0.0 <= body["probability"] <= 1.0
    assert 0.0 <= body["confidence"] <= 100.0


@pytest.mark.skipif(not MODEL_AVAILABLE, reason="serialized model not present")
def test_sample_buttons_give_the_right_answer(client):
    for seizure, expected in (("true", "Seizure"), ("false", "Normal")):
        for seed in range(5):
            sample = client.get(f"/demo?seizure={seizure}&seed={seed}").get_json()
            resp = client.post("/predict", json={"eeg": sample["eeg_values"]})
            assert resp.get_json()["prediction"] == expected
