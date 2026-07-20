"""A small, dependency-light MLP classifier (NumPy only).

Supports ordinary supervised training and knowledge-distillation training
in one code path: the gradient at the logits is a weighted mix of the
hard-label term and the softened-teacher term.

Distillation loss (Hinton et al.):

    L = alpha * CE(y, p) + (1 - alpha) * T^2 * KL(q_T || p_T)

where p are student probabilities, q_T teacher probabilities at
temperature T, and p_T student probabilities at temperature T. The
gradient of that loss w.r.t. the student logits is

    alpha * (p - y_onehot) + (1 - alpha) * T * (p_T - q_T)

which is exactly what ``_logit_gradient`` computes.
"""
from __future__ import annotations

import numpy as np


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def one_hot(y: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.zeros((y.shape[0], n_classes))
    out[np.arange(y.shape[0]), y] = 1.0
    return out


class MLP:
    """Fully connected ReLU network with a softmax head.

    ``layer_sizes`` includes input and output, e.g. ``[64, 128, 64, 10]``.
    The number of hidden units is the "size" knob the teacher/assistant/
    student comparison turns.
    """

    def __init__(
        self,
        layer_sizes: list[int],
        seed: int = 0,
        lr: float = 0.05,
        momentum: float = 0.9,
        weight_decay: float = 1e-4,
    ):
        if len(layer_sizes) < 2:
            raise ValueError("need at least input and output sizes")
        self.layer_sizes = list(layer_sizes)
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        rng = np.random.default_rng(seed)
        self.W = [
            rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, n_out))
            for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:])
        ]
        self.b = [np.zeros(n_out) for n_out in layer_sizes[1:]]
        self._vW = [np.zeros_like(w) for w in self.W]
        self._vb = [np.zeros_like(b) for b in self.b]

    # ------------------------------------------------------------------
    @property
    def n_parameters(self) -> int:
        return int(sum(w.size for w in self.W) + sum(b.size for b in self.b))

    def _forward(self, X: np.ndarray):
        activations = [X]
        h = X
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            z = h @ w + b
            h = z if i == len(self.W) - 1 else np.maximum(z, 0.0)
            activations.append(h)
        return activations  # last entry: logits

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        return self._forward(X)[-1]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return softmax(self.predict_logits(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_logits(X).argmax(axis=1)

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        return float((self.predict(X) == y).mean())

    # ------------------------------------------------------------------
    @staticmethod
    def _logit_gradient(
        logits: np.ndarray,
        y_onehot: np.ndarray,
        soft_targets: np.ndarray | None,
        alpha: float,
        T: float,
    ) -> np.ndarray:
        p = softmax(logits)
        grad = alpha * (p - y_onehot)
        if soft_targets is not None:
            p_T = softmax(logits / T)
            grad = grad + (1.0 - alpha) * T * (p_T - soft_targets)
        return grad / logits.shape[0]

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 60,
        batch_size: int = 32,
        soft_targets: np.ndarray | None = None,
        alpha: float = 1.0,
        T: float = 1.0,
        seed: int = 0,
    ) -> "MLP":
        """Train on hard labels, optionally blended with soft targets.

        With ``soft_targets=None`` (and alpha=1) this is plain supervised
        training; with a teacher's softened probabilities it is knowledge
        distillation.
        """
        n_classes = self.layer_sizes[-1]
        Y = one_hot(y, n_classes)
        rng = np.random.default_rng(seed)
        n = X.shape[0]
        for _ in range(epochs):
            order = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = order[start : start + batch_size]
                acts = self._forward(X[idx])
                delta = self._logit_gradient(
                    acts[-1],
                    Y[idx],
                    None if soft_targets is None else soft_targets[idx],
                    alpha,
                    T,
                )
                # Backpropagate through the stack.
                for layer in range(len(self.W) - 1, -1, -1):
                    a_prev = acts[layer]
                    gW = a_prev.T @ delta + self.weight_decay * self.W[layer]
                    gb = delta.sum(axis=0)
                    if layer > 0:
                        delta = (delta @ self.W[layer].T) * (acts[layer] > 0)
                    self._vW[layer] = self.momentum * self._vW[layer] - self.lr * gW
                    self._vb[layer] = self.momentum * self._vb[layer] - self.lr * gb
                    self.W[layer] += self._vW[layer]
                    self.b[layer] += self._vb[layer]
        return self
