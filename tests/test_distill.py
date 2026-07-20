import numpy as np

from takd.data import load_data
from takd.distill import soften, train_with_kd
from takd.experiments import run_comparison
from takd.mlp import MLP


def test_soften_flattens_distribution():
    logits = np.array([[10.0, 0.0, -10.0]])
    sharp = soften(logits, T=1.0)
    flat = soften(logits, T=8.0)
    assert flat.max() < sharp.max()  # higher temperature => softer targets
    assert np.allclose(flat.sum(), 1.0)


def test_train_with_kd_returns_trained_student():
    X_train, y_train, X_small, y_small, X_test, y_test = load_data(seed=0, small_n=200)
    teacher = MLP([64, 64, 10], seed=0).train(X_train, y_train, epochs=25, seed=0)
    student = MLP([64, 12, 10], seed=1)
    before = student.accuracy(X_test, y_test)
    out = train_with_kd(student, teacher, X_small, y_small, epochs=25, seed=0)
    assert out is student
    assert student.accuracy(X_test, y_test) > max(before, 0.6)


def test_comparison_smoke_and_takd_helps():
    """Distillation (via the assistant) should beat hard-labels-only for
    the default configuration; all three recipes must produce a working
    model."""
    r = run_comparison(seed=0, epochs=50, small_n=300)
    assert r.teacher_acc > 0.9
    for acc in (r.nokd, r.blkd, r.takd):
        assert acc > 0.75
    assert r.takd >= r.nokd  # the headline claim, for the pinned seed/config
    # assistant genuinely intermediate in size
    assert r.student_params < r.assistant_params < r.teacher_params
    assert r.assistant_params < 0.5 * r.teacher_params  # >50% smaller
