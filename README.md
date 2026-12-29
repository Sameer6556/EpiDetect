# EpiDetect: Explainable Epileptic Seizure Detection

[![CI](https://github.com/Sameer6556/EpiDetect/actions/workflows/ci.yml/badge.svg)](https://github.com/Sameer6556/EpiDetect/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![Code style: vanilla JS](https://img.shields.io/badge/frontend-vanilla%20JS-f7df1e.svg)](frontend/)

An end-to-end machine learning system that detects epileptic seizures from raw EEG
signals — and, unlike a black box, **explains every decision**. It combines a
soft-voting ensemble of 8 classifiers with an Explainable AI (XAI) dashboard that
uses SHAP to show *which* parts of the brain wave drove each prediction.

> Started as a third-year project. The paper from it was accepted at IEEE SILCON 2026. Achieves **99.40% accuracy** and **99.92% ROC-AUC** on the
> Bonn University EEG dataset under 10-fold cross-validation.

---

## Live Demo

**→ [sameer6556.github.io/EpiDetect](https://sameer6556.github.io/EpiDetect/)**

The model runs in your browser. It downloads once, 3.6 MB, and a recording you open
never leaves your device. [`model.js`](frontend/js/model.js) does what scikit-learn and SHAP do
in Python, and the tests check that both give the same answers.

There is also a Flask REST API with the same model, for using it from other programs. It
deploys in one click from the included [`render.yaml`](render.yaml) blueprint:

[![Deploy to Render](https://img.shields.io/badge/Deploy%20to-Render-46E3B7?logo=render&logoColor=white)](https://render.com/deploy?repo=https://github.com/Sameer6556/EpiDetect)

_(Or run it locally in ~2 minutes — see [How to Run](#-how-to-run).)_

---

## Highlights

- **8-classifier soft-voting ensemble** — Random Forest, Extra Trees, Gradient
  Boosting, Hist Gradient Boosting, SVM (RBF), MLP neural net, AdaBoost, and KNN —
  averaged across **5 random seeds** for stability.
- **Multi-domain signal processing** — extracts **720 features** per signal spanning
  wavelet (DWT), time-domain, frequency-band, and non-linear/entropy domains, then
  selects the **276 most informative** via a union of Mutual Information and ANOVA
  F-test rankings.
- **Reasons for each answer.** SHAP shows which features moved the random forest's score
  for that recording. Plots for the whole dataset are in [`backend/results`](backend/results).
- **A website that needs no server.** Pick a sample or open a file, and see the trace,
  the answer and the features that mattered most. HTML, CSS and JavaScript, no framework.
- **Tested & CI-backed** — a `pytest` suite covers preprocessing, feature extraction, the API
  and the browser version of the model, and runs on every push via GitHub Actions.

---

## Results

Evaluated with **10-fold stratified cross-validation** on the Bonn dataset
(500 signals, 100 per class). Only **3 of 500 signals** were misclassified.

| Metric              | Score (%)        |
| ------------------- | ---------------- |
| Accuracy            | **99.40** ± 0.92 |
| Precision           | 99.09 ± 2.73     |
| Recall (Sensitivity)| 98.00 ± 4.00     |
| Specificity         | 99.75 ± 0.75     |
| F1-Score            | 98.47 ± 2.34     |
| ROC-AUC             | **99.92** ± 0.23 |
| Cohen's Kappa       | 98.10 ± 2.91     |

<table>
  <tr>
    <td width="50%"><img src="backend/results/roc_pr_curves.png" alt="ROC and Precision-Recall curves" /></td>
    <td width="50%"><img src="backend/results/confusion_matrix.png" alt="Confusion matrix" /></td>
  </tr>
  <tr>
    <td align="center"><em>ROC & Precision–Recall curves</em></td>
    <td align="center"><em>Confusion matrix (3 errors / 500)</em></td>
  </tr>
</table>

### What the model relies on

<table>
  <tr>
    <td width="50%"><img src="backend/results/shap_summary.png" alt="SHAP beeswarm summary" /></td>
    <td width="50%"><img src="backend/results/feature_importance.png" alt="Feature importance" /></td>
  </tr>
  <tr>
    <td align="center"><em>SHAP beeswarm — global feature impact</em></td>
    <td align="center"><em>Top feature contributors</em></td>
  </tr>
</table>

---

## How It Works

```
Raw EEG (4097 samples, 173.61 Hz)
        │
        ▼
 Preprocessing        Butterworth 0.5–85 Hz bandpass (zero-phase) + z-score
        │
        ▼
 Feature Extraction   16 segments × 120 features → 6 aggregations = 720 features
        │             (DWT · time-domain · frequency bands · non-linear entropy)
        ▼
 Feature Selection    Mutual Information ∪ ANOVA F-test  →  276 features
        │
        ▼
 Ensemble (×5 seeds)  RF · ExtraTrees · GB · HistGB · SVM · MLP · AdaBoost · KNN
        │             soft-voting, multi-seed probability averaging
        ▼
 Prediction + SHAP    Seizure / Normal + confidence + the features that mattered most
```

---

## Project Layout

```text
EpiDetect/
├── backend/                  # Python / Flask backend
│   ├── config/               # Hyperparameters and paths
│   ├── data/                 # Data loading (Bonn dataset lives here, git-ignored)
│   ├── features/             # Feature extraction (wavelets, entropy, etc.)
│   ├── models/               # The 8-classifier ensemble logic
│   ├── preprocessing/        # Bandpass filter & z-score scaling
│   ├── training/             # Cross-validation & evaluation pipeline
│   ├── xai/                  # SHAP explanation generators
│   ├── results/              # Saved metrics, plots, and the trained model
│   ├── tests/                # pytest suite (preprocessing, features, API, browser model, pages)
│   ├── app.py                # Flask API server
│   ├── export_model.py       # Saves the trained model for the web page
│   └── main.py               # Train the model from scratch
│
├── frontend/                 # The website, in plain HTML/CSS/JS
│   ├── index.html            # The page: pick a recording and see the answer
│   ├── model.bin             # The trained model, 3.6 MB
│   ├── samples/              # Ten recordings from the dataset
│   └── js/
│       ├── app.js            # Loads and draws a recording, shows the answer
│       ├── features.js       # Cleans a recording and works out the 720 features
│       ├── model.js          # The eight model types, the vote and the SHAP values
│       └── words.js          # Plain words for the features
│
├── render.yaml · Procfile    # One-click deployment configs for the API
└── .github/workflows/        # Tests, and publishing the website
```

---

## How to Run

Requires **Python 3.11**.

### 1. Install dependencies

```bash
cd backend
pip install -r requirements.txt
```

### 2. Start the app

The single command below launches **both** the API server and the dashboard:

```bash
python app.py
```

Then open **http://localhost:5000** in your browser. The trained model ships with the
repo, so it works out of the box — no training required.

### 3. (Optional) Retrain from scratch

Place the Bonn dataset under `backend/data/bonn/` and run:

```bash
python main.py           # ~10-15 min on CPU (ensemble + 10-fold CV)
python export_model.py   # then update the model the web page uses
```

---

## Testing

```bash
cd backend
pip install -r requirements-dev.txt
pytest
```

The suite verifies signal preprocessing (shape, normalization, edge cases), feature
extraction (720-feature contract, determinism, degenerate inputs), the API
endpoints (health, demo, metrics, prediction), and that the page's JavaScript gives the
same answers as Python (this part needs Node 22 or newer). CI runs it on every push.

---

## Built With

- **Machine Learning**: `scikit-learn`, `numpy`, `scipy`
- **Explainability**: `shap`
- **Backend**: `Flask`, `Flask-CORS`, `gunicorn`
- **Frontend**: `HTML5`, `CSS3`, `JavaScript`

## Dataset

Trained on the **Bonn University EEG Dataset** — 500 single-channel EEG segments
(100 each in classes Z, O, N, F, S) sampled at 173.61 Hz. Sets Z/O/N/F are treated as
non-seizure and S as seizure, giving a binary detection task.

The sample buttons in the app use ten of these recordings, kept in
[`frontend/samples`](frontend/samples) with credit to the authors. The shipped model
wasn't trained on them.

## License

Released under the [MIT License](LICENSE). Built for academic purposes — feel free to
explore, learn from, and build on it.
