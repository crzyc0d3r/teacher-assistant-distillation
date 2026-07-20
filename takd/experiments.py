"""The NOKD / BLKD / TAKD comparison and the size-gap sweep."""
from __future__ import annotations

from dataclasses import dataclass

from .data import load_data
from .distill import train_with_kd, train_with_takd
from .mlp import MLP

INPUT, CLASSES = 64, 10

# Architectures: sizes chosen so the assistant is >50% smaller than the
# teacher (parameter count), and the student is far smaller still.
TEACHER_HIDDEN = [128, 64]
ASSISTANT_HIDDEN = [32]
STUDENT_HIDDEN = [12]


def _make(hidden: list[int], seed: int, lr: float = 0.05) -> MLP:
    return MLP([INPUT, *hidden, CLASSES], seed=seed, lr=lr)


@dataclass
class ComparisonResult:
    teacher_acc: float
    assistant_acc: float
    nokd: float
    blkd: float
    takd: float
    teacher_params: int
    assistant_params: int
    student_params: int


def run_comparison(
    seed: int = 0,
    T: float = 4.0,
    alpha: float = 0.3,
    epochs: int = 80,
    small_n: int = 400,
) -> ComparisonResult:
    """Trains the teacher on the full split, then three identical students:

    * NOKD — hard labels only,
    * BLKD — distilled straight from the teacher,
    * TAKD — distilled from an assistant that distilled from the teacher.

    Students (and the assistant) see only the ``small_n``-sample subset;
    the teacher's advantage is both capacity and data, which is the
    production situation distillation is used in.
    """
    X_train, y_train, X_small, y_small, X_test, y_test = load_data(seed, small_n)

    teacher = _make(TEACHER_HIDDEN, seed).train(X_train, y_train, epochs=epochs, seed=seed)

    nokd = _make(STUDENT_HIDDEN, seed + 1)
    nokd.train(X_small, y_small, epochs=epochs, seed=seed)

    blkd = _make(STUDENT_HIDDEN, seed + 1)
    train_with_kd(blkd, teacher, X_small, y_small, T=T, alpha=alpha, epochs=epochs, seed=seed)

    takd_student = _make(STUDENT_HIDDEN, seed + 1)
    assistant = _make(ASSISTANT_HIDDEN, seed + 2)
    train_with_takd(
        takd_student, assistant, teacher, X_small, y_small,
        T=T, alpha=alpha, epochs=epochs, seed=seed,
    )

    return ComparisonResult(
        teacher_acc=teacher.accuracy(X_test, y_test),
        assistant_acc=assistant.accuracy(X_test, y_test),
        nokd=nokd.accuracy(X_test, y_test),
        blkd=blkd.accuracy(X_test, y_test),
        takd=takd_student.accuracy(X_test, y_test),
        teacher_params=teacher.n_parameters,
        assistant_params=assistant.n_parameters,
        student_params=takd_student.n_parameters,
    )


def size_gap_sweep(
    teacher_hiddens: list[list[int]] | None = None,
    seed: int = 0,
    T: float = 4.0,
    alpha: float = 0.3,
    epochs: int = 60,
    small_n: int = 400,
) -> list[tuple[str, int, float]]:
    """Fix the student, grow the teacher, distill directly (BLKD).

    Returns ``(teacher_arch, teacher_params, student_test_acc)`` rows.
    Motivates TAKD: past some capacity gap, a bigger teacher stops
    helping the same small student (and can hurt).
    """
    teacher_hiddens = teacher_hiddens or [[16], [32], [64], [128, 64], [256, 128, 64]]
    X_train, y_train, X_small, y_small, X_test, y_test = load_data(seed, small_n)
    rows = []
    for hidden in teacher_hiddens:
        teacher = _make(hidden, seed).train(X_train, y_train, epochs=epochs, seed=seed)
        student = _make(STUDENT_HIDDEN, seed + 1)
        train_with_kd(student, teacher, X_small, y_small, T=T, alpha=alpha,
                      epochs=epochs, seed=seed)
        rows.append(("-".join(map(str, hidden)), teacher.n_parameters,
                     student.accuracy(X_test, y_test)))
    return rows
