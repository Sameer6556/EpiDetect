"""
Flask REST API for EpiDetect seizure detection.
This handles the backend routes for predictions, metrics, and XAI plots.
"""

import os
import json
import threading
import numpy as np
import joblib

from flask import Flask, request, jsonify, send_file, make_response
from flask_cors import CORS

from config.settings import RESULTS_DIR, MODEL_DIR, SAMPLING_RATE, SIGNAL_LENGTH, THRESHOLD
from preprocessing.preprocess import preprocess_signals
from features.extract import extract_features_single, get_feature_names

import logging
log = logging.getLogger('werkzeug')
log.setLevel(logging.ERROR)

frontend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))
app = Flask(__name__, static_folder=frontend_dir, static_url_path="")
CORS(app, resources={r"/*": {"origins": "*"}})
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024  # 2 MB, a recording is about 20 KB

SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
ENSEMBLE_PATH = os.path.join(MODEL_DIR, "ensemble.pkl")
SELECTED_FEATURES_PATH = os.path.join(MODEL_DIR, "selected_features.npy")
SAMPLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "samples")

_models = None      # list of ensembles (multi-seed) or single ensemble
_scaler = None
_selected_features = None
_explainer = None
_loading = threading.Lock()


def _load_model():
    """Load the saved ensembles, the scaler and the list of chosen features, once."""
    global _models, _scaler, _selected_features

    with _loading:  # so two first visitors don't both load it
        if _models is not None:
            return True
        if not all(os.path.exists(p) for p in (ENSEMBLE_PATH, SCALER_PATH, SELECTED_FEATURES_PATH)):
            return False

        import sys
        try:
            import sklearn._loss.loss as _loss
            sys.modules['_loss'] = _loss
        except ImportError:
            pass

        _scaler = joblib.load(SCALER_PATH)
        _selected_features = np.load(SELECTED_FEATURES_PATH)
        loaded = joblib.load(ENSEMBLE_PATH)

        # Could be a list of ensembles (multi-seed) or a single ensemble
        _models = loaded if isinstance(loaded, list) else [loaded]

        # Starting threads takes longer than the work itself for one signal
        for ensemble in _models:
            ensemble.n_jobs = 1
            for model in ensemble.estimators_:
                if hasattr(model, "n_jobs"):
                    model.n_jobs = 1
        print("Model loaded.")
        return True


def _answer(raw):
    """Check the signal, then ask the model. Returns the reply and its status code."""
    raw = np.asarray(raw, dtype=np.float32).flatten()[:SIGNAL_LENGTH]
    if len(raw) < SIGNAL_LENGTH - 1 or not np.all(np.isfinite(raw)):
        return {"error": f"Send {SIGNAL_LENGTH} numbers from one EEG channel at {SAMPLING_RATE} Hz."}, 400
    if not _load_model():
        return {"error": "The model isn't available right now."}, 503
    return _predict_signal(raw), 200


def _predict_signal(raw_signal):
    """Takes a raw EEG signal, cleans it up, extracts features, and gets a prediction from the model."""
    signal_2d = raw_signal.reshape(1, -1)
    clean = preprocess_signals(signal_2d)[0]

    features = extract_features_single(clean)

    features = _scaler.transform(features.reshape(1, -1)).flatten()
    features = features[_selected_features]

    # Multi-seed averaging
    prob = float(np.mean([ens.predict_proba(features.reshape(1, -1))[0, 1] for ens in _models]))

    label = "Seizure" if prob >= THRESHOLD else "Normal"
    confidence = prob if prob >= THRESHOLD else 1.0 - prob

    result = {
        "prediction": label,
        "probability": round(prob, 4),
        "confidence": round(confidence * 100, 1),
    }

    # Why: the features that mattered most for this signal
    result["reasons"] = _explain(features)

    return result


def _explain(features_1d, top=8):
    """The features that moved the random forest's score the most, using SHAP.

    SHAP needs one tree model, so this covers the forest and not the whole vote.
    """
    global _explainer
    import shap
    if _explainer is None:
        _explainer = shap.TreeExplainer(_models[0].named_estimators_["rf"])

    effects = _explainer(features_1d.reshape(1, -1)).values[0]
    if effects.ndim == 2:
        effects = effects[:, 1]  # the seizure class

    names = get_feature_names()
    names = [names[i] for i in _selected_features]

    biggest = np.argsort(-np.abs(effects))[:top]
    return [{"feature": names[i], "effect": round(float(effects[i]), 4)} for i in biggest]


# ── Main API Routes ──────────────────────────────────────

@app.route("/")
def index():
    """Serve the frontend dashboard."""
    return app.send_static_file("index.html")


@app.errorhandler(404)
def not_found(_):
    return app.send_static_file("404.html"), 404


@app.route("/health", methods=["GET"])
def health():
    loaded = _load_model()
    return jsonify({"status": "ok", "model_ready": loaded})


@app.route("/demo", methods=["GET"])
def demo():
    """Return one of the real Bonn recordings in data/samples."""
    is_seizure = request.args.get("seizure", "true").lower() == "true"
    seed = request.args.get("seed", 42, type=int)

    folder = os.path.join(SAMPLES_DIR, "seizure" if is_seizure else "normal")
    files = sorted(os.listdir(folder))
    name = files[seed % len(files)]
    raw = np.loadtxt(os.path.join(folder, name))[:SIGNAL_LENGTH]

    # The page asks for a sample first, so get the model ready while the visitor looks at it
    threading.Thread(target=_load_model, daemon=True).start()

    return jsonify({
        "demo_mode": True,
        "requested": "seizure" if is_seizure else "normal",
        "recording": name.replace(".txt", ""),
        "eeg_values": raw.tolist(),
    })


@app.route("/metrics", methods=["GET"])
def metrics():
    """Return saved evaluation metrics."""
    results_path = os.path.join(RESULTS_DIR, "results.json")
    if os.path.exists(results_path):
        with open(results_path) as f:
            return jsonify(json.load(f))
    return jsonify({"note": "No results found. Run main.py first."})


@app.route("/predict", methods=["POST"])
def predict():
    """Predict from JSON body: { "eeg": [v0, v1, ..., v4096] }"""
    if not request.is_json:
        return jsonify({"error": "Send JSON with Content-Type: application/json"}), 400

    data = request.get_json(silent=True)
    if not isinstance(data, dict) or "eeg" not in data:
        return jsonify({"error": "Provide an 'eeg' key with the signal array"}), 400

    try:
        reply, status = _answer(data["eeg"])
    except (TypeError, ValueError):
        reply, status = {"error": "The signal has to be a list of numbers."}, 400
    return jsonify(reply), status


@app.route("/upload", methods=["POST"])
def upload():
    """Upload a .csv/.txt EEG file and get a prediction."""
    if "file" not in request.files:
        return jsonify({"error": "No file in request"}), 400

    file = request.files["file"]
    fname = file.filename or ""

    if not (fname.endswith(".csv") or fname.endswith(".txt")):
        return jsonify({"error": "Only .csv and .txt files are supported"}), 400

    try:
        import pandas as pd
        if fname.endswith(".csv"):
            df = pd.read_csv(file)
            num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if "label" in num_cols:
                num_cols.remove("label")
            raw = df[num_cols].values.flatten().astype(np.float32)
        else:
            df = pd.read_csv(file, header=None, sep=r'\s+')
            raw = df.values.flatten().astype(np.float32)
    except Exception:
        return jsonify({"error": "That file couldn't be read as numbers."}), 400

    reply, status = _answer(raw)
    if status == 200:
        reply["filename"] = fname
    return jsonify(reply), status


# ── XAI Endpoints ────────────────────────────────────────

@app.route("/xai/importance", methods=["GET"])
def xai_importance():
    """Feature importance bar chart (PNG)."""
    path = os.path.join(RESULTS_DIR, "feature_importance.png")
    if not os.path.exists(path):
        return jsonify({"error": "Run main.py first to generate plots."}), 404
    resp = make_response(send_file(path, mimetype="image/png"))
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp


@app.route("/xai/permutation", methods=["GET"])
def xai_permutation():
    """Permutation importance chart (PNG)."""
    path = os.path.join(RESULTS_DIR, "permutation_importance.png")
    if not os.path.exists(path):
        return jsonify({"error": "Run main.py first to generate plots."}), 404
    resp = make_response(send_file(path, mimetype="image/png"))
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp


@app.route("/xai/shap", methods=["GET"])
def xai_shap():
    """SHAP beeswarm summary plot (PNG)."""
    path = os.path.join(RESULTS_DIR, "shap_summary.png")
    if not os.path.exists(path):
        return jsonify({"error": "Run main.py first (requires: pip install shap)."}), 404
    resp = make_response(send_file(path, mimetype="image/png"))
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp


@app.route("/xai/shap-bar", methods=["GET"])
def xai_shap_bar():
    """SHAP mean absolute impact bar chart (PNG)."""
    path = os.path.join(RESULTS_DIR, "shap_bar.png")
    if not os.path.exists(path):
        return jsonify({"error": "Run main.py first."}), 404
    resp = make_response(send_file(path, mimetype="image/png"))
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp


if __name__ == "__main__":
    _load_model()
    port = int(os.environ.get("PORT", 5000))
    print(f"Starting server on port {port}...")
    app.run(host="0.0.0.0", port=port, debug=False)
