"""
Saves the trained model for the web page, which runs it in the visitor's browser.

Run it again after training:  python export_model.py
It reads results/saved_model and writes ../frontend/model.bin for js/model.js to open.
"""

import gzip
import json
import os

import numpy as np
from scipy import signal as sig

import app
from features.extract import get_feature_names
from preprocessing.preprocess import bandpass

OUT = os.path.join(app.frontend_dir, "model.bin")
LEAF = 65535  # marks a node with no split


def _smallest(numbers):
    """Store whole numbers in as few bytes as they fit in."""
    return numbers.astype(np.min_scalar_type(int(numbers.max())))


def _round_down(limits):
    """The biggest single precision number that isn't above each limit.

    These trees compare single precision values, so this never changes a decision.
    """
    small = limits.astype(np.float32)
    return np.where(small > limits, np.nextafter(small, np.float32(-np.inf)), small)


def _trees(trees):
    """Put many trees in one list of nodes.

    Each tree is (feature, limit, left, right, leaf value). The left child is always the
    next node, so only the jump to the right child is kept.
    """
    feature, value, jump, roots, size = [], [], [], [], 0
    for split_on, limit, left, right, leaf in trees:
        inner = left > 0
        here = np.arange(len(left))
        assert np.array_equal(left[inner], here[inner] + 1)
        feature.append(np.where(inner, split_on, LEAF))
        value.append(np.where(inner, limit, leaf))
        jump.append(np.where(inner, right - here, 0))
        roots.append(size)
        size += len(left)
    return {
        "feature": np.concatenate(feature).astype(np.uint16),
        "value": np.concatenate(value),
        "jump": _smallest(np.concatenate(jump)),
        "roots": np.array(roots, dtype=np.uint32),
    }


def _sklearn_trees(models, leaf_value):
    return _trees([
        (t.feature, _round_down(t.threshold), t.children_left, t.children_right, leaf_value(i, t).astype(np.float32))
        for i, t in enumerate(m.tree_ for m in models)
    ])


def _seizure_share(_, tree):
    counts = tree.value[:, 0]
    return counts[:, 1] / counts.sum(axis=1)


def _ensemble(ensemble):
    """The numbers behind one voting ensemble."""
    m = ensemble.named_estimators_

    hist = _trees([
        (n["feature_idx"], n["num_threshold"], n["left"].astype(int), n["right"].astype(int), n["value"])
        for n in (p[0].nodes for p in m["hgb"]._predictors)
    ])
    boost = _sklearn_trees(m["gb"].estimators_.ravel(), lambda _, t: m["gb"].learning_rate * t.value[:, 0, 0])
    share = 2 * m["ada"].estimator_weights_ / m["ada"].estimator_weights_.sum()
    ada = _sklearn_trees(m["ada"].estimators_, lambda i, t: np.where(t.value[:, 0].argmax(axis=1) == 1, share[i], -share[i]))

    svm, net = m["svm"], m["mlp"]
    return {
        "hgb": {**hist, "start": float(m["hgb"]._baseline_prediction.item())},
        "rf": _sklearn_trees(m["rf"].estimators_, _seizure_share),
        "et": _sklearn_trees(m["et"].estimators_, _seizure_share),
        "svm": {
            "rows": svm.support_.astype(np.uint16),
            "weights": svm._dual_coef_.ravel(),
            "start": float(svm._intercept_[0]),
            "gamma": float(svm._gamma),
            "a": float(svm.probA_[0]),
            "b": float(svm.probB_[0]),
        },
        "mlp": [
            {"weights": w.astype(np.float32).ravel(), "bias": b.astype(np.float32)}
            for w, b in zip(net.coefs_, net.intercepts_)
        ],
        "gb": {**boost, "start": float(m["gb"]._raw_predict_init(np.zeros((1, net.n_features_in_)))[0, 0])},
        "ada": {**ada, "start": 0.0},
    }


def build():
    """Everything the page needs, as nested dicts of numpy arrays and plain numbers."""
    assert app._load_model(), "Train the model first: python main.py"
    chosen = app._selected_features
    names = get_feature_names()
    b, a = bandpass()

    model = {
        "filter": {"b": b, "a": a, "start": sig.lfilter_zi(b, a)},
        "chosen": chosen.astype(np.uint16),
        "names": [names[i] for i in chosen],
        "mean": app._scaler.mean_[chosen],
        "scale": app._scaler.scale_[chosen],
        "threshold": app.THRESHOLD,
        "seeds": [_ensemble(e) for e in app._models],
    }

    # Every ensemble keeps the same training rows for its nearest neighbours, and the SVMs point into them
    first = app._models[0].named_estimators_["knn"]
    for e in app._models:
        knn, svm = e.named_estimators_["knn"], e.named_estimators_["svm"]
        assert np.array_equal(knn._fit_X, first._fit_X)
        assert np.array_equal(svm.support_vectors_, first._fit_X[svm.support_])
    model["knn"] = {
        "rows": first._fit_X.astype(np.float32).ravel(),
        "seizure": first._y.astype(np.uint8),
        "neighbours": first.n_neighbors,
    }

    # SHAP explains the first forest, and needs to know how much training data reached each node
    forest = app._models[0].named_estimators_["rf"]
    model["seeds"][0]["rf"]["reached"] = np.concatenate(
        [t.tree_.weighted_n_node_samples for t in forest.estimators_]
    ).astype(np.float32)
    return model


def pack(model):
    """One file: the length of the description, the description as JSON, then the arrays."""
    data = bytearray()

    def place(value):
        if isinstance(value, dict):
            return {k: place(v) for k, v in value.items()}
        if isinstance(value, list):
            return [place(v) for v in value]
        if isinstance(value, np.ndarray):
            data.extend(b"\0" * (-len(data) % 8))
            spot = {"type": value.dtype.str[1:], "at": len(data), "length": value.size}
            data.extend(value.tobytes())
            return spot
        return value

    about = json.dumps(place(model), separators=(",", ":")).encode()
    about += b" " * (-(len(about) + 4) % 8)
    return len(about).to_bytes(4, "little") + about + bytes(data)


if __name__ == "__main__":
    packed = gzip.compress(pack(build()), 9, mtime=0)
    with open(OUT, "wb") as f:
        f.write(packed)
    print(f"Wrote {OUT}, {len(packed) / 1e6:.1f} MB")
