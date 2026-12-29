"""
The web page runs the model in JavaScript (frontend/js). These tests run that code with
Node and check that it gives the same answers as Python.

If one fails after training, run "python export_model.py" to update frontend/model.bin.
"""

import json
import os
import shutil
import subprocess

import numpy as np
import pytest

import app as flask_app
from config.settings import SIGNAL_LENGTH

NODE = shutil.which("node")
RUNNER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_page_model.mjs")

pytestmark = pytest.mark.skipif(NODE is None, reason="Node isn't installed")


def ask_page(signals):
    done = subprocess.run(
        [NODE, RUNNER], input=json.dumps(signals), capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def ask_python(signals):
    client = flask_app.app.test_client()
    return [client.post("/predict", json={"eeg": s}).get_json() for s in signals]


def check_same(signals):
    for page, python in zip(ask_page(signals), ask_python(signals), strict=True):
        assert page["prediction"] == python["prediction"]
        assert page["confidence"] == pytest.approx(python["confidence"], abs=0.11)
        assert page["probability"] == pytest.approx(python["probability"], abs=6e-5)
        assert [r["feature"] for r in page["reasons"]] == [r["feature"] for r in python["reasons"]]
        assert [r["effect"] for r in page["reasons"]] == pytest.approx(
            [r["effect"] for r in python["reasons"]], abs=6e-5
        )


def test_page_matches_python_on_the_samples():
    signals = []
    for kind in ("seizure", "normal"):
        folder = os.path.join(flask_app.SAMPLES_DIR, kind)
        for name in sorted(os.listdir(folder)):
            signals.append(np.loadtxt(os.path.join(folder, name))[:SIGNAL_LENGTH].tolist())
    assert len(signals) == 10
    check_same(signals)


def test_page_matches_python_on_made_up_signals():
    rng = np.random.RandomState(5)
    seconds = np.arange(SIGNAL_LENGTH) / 173.61
    check_same([
        rng.randn(SIGNAL_LENGTH).tolist(),                                             # noise
        rng.randn(SIGNAL_LENGTH).cumsum().tolist(),                                    # slow drift
        (100 * np.sin(2 * np.pi * 3 * seconds) + 5 * rng.randn(SIGNAL_LENGTH)).tolist(),  # 3 Hz wave
        np.clip(300 * rng.randn(SIGNAL_LENGTH), -200, 200).tolist(),                   # clipped
    ])


def test_page_lists_the_samples_that_exist():
    with open(os.path.join(flask_app.frontend_dir, "js", "app.js"), encoding="utf-8") as f:
        script = f.read()
    for kind in ("seizure", "normal"):
        names = sorted(n.removesuffix(".txt") for n in os.listdir(os.path.join(flask_app.SAMPLES_DIR, kind)))
        assert f"{kind}: {json.dumps(names)}," in script
