"""
Script to load the Bonn EEG dataset from text files.
It reads all the folders (Z, O, N, F, S) and puts everything into numpy arrays.
"""

import os
import numpy as np

from config.settings import BINARY_LABELS, SIGNAL_LENGTH, DATA_DIR


def load_bonn_dataset(data_dir=DATA_DIR):
    """
    Load all EEG signals and labels from the Bonn dataset.

    Parameters
    ----------
    data_dir : str
        Path to the root folder containing sub-folders Z/, O/, N/, F/, S/
        (or flat .txt files with the appropriate prefixes).

    Returns
    -------
    X : np.ndarray, shape (n_signals, SIGNAL_LENGTH)
        Raw EEG signals.
    y : np.ndarray, shape (n_signals,)
        Binary labels (0 = non-epileptic, 1 = epileptic).
    """
    X_list, y_list = [], []

    for set_name, label in BINARY_LABELS.items():
        folder = _find_set_folder(data_dir, set_name)

        if folder is None:
            print(f"  [WARNING] Set '{set_name}' not found in {data_dir}")
            continue

        count = 0
        for filename in sorted(os.listdir(folder)):
            # Only pick .txt files that start with the set letter
            if not filename.lower().endswith(".txt"):
                continue
            if not filename.upper().startswith(set_name):
                continue

            filepath = os.path.join(folder, filename)
            try:
                signal = np.loadtxt(filepath)

                # Truncate if longer than expected
                if len(signal) >= SIGNAL_LENGTH:
                    signal = signal[:SIGNAL_LENGTH]

                X_list.append(signal)
                y_list.append(label)
                count += 1
            except Exception:
                pass  # skip unreadable files silently

        print(f"  {set_name}: {count} signals loaded")

    X = np.array(X_list)
    y = np.array(y_list)

    n_non_epi = int(np.sum(y == 0))
    n_epi = int(np.sum(y == 1))
    print(f"  Total: {len(y)} signals | Non-Epileptic: {n_non_epi} | Epileptic: {n_epi}")

    return X, y


def _find_set_folder(data_dir, set_name):
    """
    Look for the sub-folder that matches a given set name.
    Handles naming variations (Z, z) and flat file layouts.
    """
    # Check for sub-folder with this name
    for variant in [set_name, set_name.lower(), set_name.upper()]:
        candidate = os.path.join(data_dir, variant)
        if os.path.isdir(candidate):
            return candidate

    # Maybe the files are flat (directly in data_dir)
    flat_files = [
        f for f in os.listdir(data_dir)
        if f.upper().startswith(set_name) and f.lower().endswith(".txt")
    ]
    if flat_files:
        return data_dir

    return None
