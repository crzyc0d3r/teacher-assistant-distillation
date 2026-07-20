"""takd: teacher-assistant knowledge distillation with a NumPy MLP."""

from .distill import soften, train_with_kd, train_with_takd
from .experiments import ComparisonResult, run_comparison, size_gap_sweep
from .mlp import MLP, one_hot, softmax

__all__ = [
    "MLP",
    "softmax",
    "one_hot",
    "soften",
    "train_with_kd",
    "train_with_takd",
    "run_comparison",
    "size_gap_sweep",
    "ComparisonResult",
]
