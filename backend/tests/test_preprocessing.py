"""Tests for the signal preprocessing pipeline."""

import numpy as np
import pytest

from config.settings import SIGNAL_LENGTH
from preprocessing.preprocess import preprocess_signals


@pytest.fixture
def raw_batch():
    """A small batch of synthetic EEG-like signals."""
    rng = np.random.RandomState(0)
    return rng.randn(4, SIGNAL_LENGTH) * 3.0 + 10.0


def test_output_shape_is_preserved(raw_batch):
    out = preprocess_signals(raw_batch)
    assert out.shape == raw_batch.shape


def test_zscore_normalization(raw_batch):
    """After z-scoring, each signal should be roughly zero-mean, unit-std."""
    out = preprocess_signals(raw_batch)
    for row in out:
        assert abs(np.mean(row)) < 1e-6
        assert np.std(row) == pytest.approx(1.0, abs=1e-3)


def test_no_nans_introduced(raw_batch):
    out = preprocess_signals(raw_batch)
    assert np.isfinite(out).all()


def test_flat_signal_does_not_divide_by_zero():
    """A constant signal has zero std; preprocessing must not produce NaNs."""
    flat = np.ones((1, SIGNAL_LENGTH)) * 5.0
    out = preprocess_signals(flat)
    assert np.isfinite(out).all()


def test_input_is_not_mutated(raw_batch):
    before = raw_batch.copy()
    preprocess_signals(raw_batch)
    np.testing.assert_array_equal(raw_batch, before)
