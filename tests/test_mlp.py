import numpy as np
import pytest

from takd.mlp import MLP, one_hot, softmax


def test_softmax_rows_sum_to_one():
    z = np.array([[1.0, 2.0, 3.0], [100.0, 100.0, 100.0]])
    p = softmax(z)
    assert np.allclose(p.sum(axis=1), 1.0)
    assert np.all(p > 0)


def test_one_hot():
    y = np.array([0, 2, 1])
    Y = one_hot(y, 3)
    assert Y.shape == (3, 3) and np.allclose(Y.sum(axis=1), 1.0)
    assert Y[1, 2] == 1.0


def test_mlp_shapes_and_param_count():
    m = MLP([4, 8, 3], seed=0)
    assert m.n_parameters == 4 * 8 + 8 + 8 * 3 + 3
    X = np.random.default_rng(0).normal(size=(10, 4))
    assert m.predict_logits(X).shape == (10, 3)
    assert m.predict(X).shape == (10,)
    with pytest.raises(ValueError):
        MLP([4])


def test_mlp_learns_a_simple_problem():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 2))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    m = MLP([2, 16, 2], seed=0, lr=0.05)
    m.train(X, y, epochs=40, seed=0)
    assert m.accuracy(X, y) > 0.95


def test_kd_gradient_reduces_to_plain_ce_when_alpha_1():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(5, 3))
    Y = one_hot(np.array([0, 1, 2, 0, 1]), 3)
    g_plain = MLP._logit_gradient(logits, Y, None, alpha=1.0, T=1.0)
    soft = softmax(rng.normal(size=(5, 3)))
    g_kd_alpha1 = MLP._logit_gradient(logits, Y, soft, alpha=1.0, T=4.0)
    # alpha=1 zeroes the soft term's weight... except the (1-alpha)=0 factor
    assert np.allclose(g_plain, g_kd_alpha1)
