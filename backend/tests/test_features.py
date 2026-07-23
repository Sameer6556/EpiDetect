"""Tests for the feature extraction module."""

import numpy as np
import pytest

from config.settings import SIGNAL_LENGTH
from features.extract import (
    extract_features_single,
    extract_features_batch,
    get_feature_names,
    N_FEATURES,
)


@pytest.fixture
def signal():
    rng = np.random.RandomState(1)
    return rng.randn(SIGNAL_LENGTH)


def test_single_returns_expected_feature_count(signal):
    feats = extract_features_single(signal)
    assert feats.shape == (N_FEATURES,)
    assert N_FEATURES == 720


def test_feature_names_match_feature_count():
    names = get_feature_names()
    assert len(names) == N_FEATURES
    assert len(set(names)) == N_FEATURES  # names are unique


def test_features_are_finite(signal):
    feats = extract_features_single(signal)
    assert np.isfinite(feats).all()


def test_extraction_is_deterministic(signal):
    a = extract_features_single(signal)
    b = extract_features_single(signal)
    np.testing.assert_array_equal(a, b)


def test_batch_extraction_shape():
    rng = np.random.RandomState(2)
    batch = rng.randn(3, SIGNAL_LENGTH)
    X = extract_features_batch(batch)
    assert X.shape == (3, N_FEATURES)
    assert np.isfinite(X).all()


def test_flat_signal_is_handled():
    """Constant input must not raise or produce non-finite features."""
    flat = np.zeros(SIGNAL_LENGTH)
    feats = extract_features_single(flat)
    assert feats.shape == (N_FEATURES,)
    assert np.isfinite(feats).all()
