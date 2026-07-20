"""Dataset plumbing: scikit-learn digits, standardized, deterministic splits.

The students train on a deliberately small labeled subset — distillation's
benefit is easiest to see when the small model doesn't have enough data to
find good decision boundaries on its own, while the (frozen) teacher was
trained on everything.
"""
from __future__ import annotations

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def load_data(seed: int = 0, small_n: int = 400):
    """Returns (X_train, y_train, X_small, y_small, X_test, y_test)."""
    X, y = load_digits(return_X_y=True)
    X = X.astype(np.float64)
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=seed, stratify=y
    )
    rng = np.random.default_rng(seed)
    idx = rng.permutation(X_train.shape[0])[:small_n]
    return X_train, y_train, X_train[idx], y_train[idx], X_test, y_test
