"""Knowledge distillation, with and without a teacher assistant.

Terminology used across the repo (matching the comparison in the paper
"Improved Knowledge Distillation via Teacher Assistant", Mirzadeh et al.,
https://arxiv.org/abs/1902.03393):

* **NOKD** — train the student directly on hard labels.
* **BLKD** — baseline KD: student distills straight from the teacher.
* **TAKD** — teacher-assistant KD: an intermediate model first distills
  from the teacher, then the student distills from the assistant.

TAKD exists because distillation only transfers well within a limited
teacher/student size gap: too large a gap and the student can't follow
the teacher's soft targets. Bridging the gap in two smaller steps keeps
each step inside the range where KD works.
"""
from __future__ import annotations

import numpy as np

from .mlp import MLP, softmax


def soften(logits: np.ndarray, T: float) -> np.ndarray:
    """Teacher probabilities at temperature T (the 'dark knowledge')."""
    return softmax(logits / T)


def train_with_kd(
    student: MLP,
    teacher: MLP,
    X: np.ndarray,
    y: np.ndarray,
    T: float = 4.0,
    alpha: float = 0.3,
    epochs: int = 80,
    batch_size: int = 32,
    seed: int = 0,
) -> MLP:
    """Train *student* to mimic *teacher* on (X, y); returns the student.

    ``alpha`` weights the hard-label loss; ``1 - alpha`` weights the
    softened-teacher loss at temperature ``T``. The teacher is frozen —
    only its logits on X are used.
    """
    teacher_soft = soften(teacher.predict_logits(X), T)
    student.train(
        X,
        y,
        epochs=epochs,
        batch_size=batch_size,
        soft_targets=teacher_soft,
        alpha=alpha,
        T=T,
        seed=seed,
    )
    return student


def train_with_takd(
    student: MLP,
    assistant: MLP,
    teacher: MLP,
    X: np.ndarray,
    y: np.ndarray,
    T: float = 4.0,
    alpha: float = 0.3,
    epochs: int = 80,
    batch_size: int = 32,
    seed: int = 0,
) -> MLP:
    """Two-step distillation: teacher -> assistant, then assistant -> student."""
    train_with_kd(assistant, teacher, X, y, T=T, alpha=alpha, epochs=epochs,
                  batch_size=batch_size, seed=seed)
    return train_with_kd(student, assistant, X, y, T=T, alpha=alpha, epochs=epochs,
                         batch_size=batch_size, seed=seed)
