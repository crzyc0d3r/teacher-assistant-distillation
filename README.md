# Teacher-assistant knowledge distillation

A student model can learn from a teacher’s softened output distribution alongside the training labels. A large gap in capacity can make direct distillation less effective. This experiment tests whether an intermediate model improves the student’s accuracy.

**Teacher-assistant KD (TAKD)** bridges large gaps in two smaller steps:

1. an intermediate **assistant** model (here >50% smaller than the teacher)
   distills from the teacher,
2. the student distills from the assistant.

Each hop stays inside the size range where distillation works. This repo
implements the full comparison from scratch in NumPy — no deep-learning
framework — on the scikit-learn digits dataset, so everything trains in seconds
on a laptop:

- **NOKD** — train the student directly (hard labels only).
- **BLKD** — baseline KD, student distills straight from the teacher.
- **TAKD** — teacher → assistant → student.

Based on ["Improved Knowledge Distillation via Teacher Assistant" (Mirzadeh et
al., 2019)](https://arxiv.org/abs/1902.03393).

## Code map

| Path | Responsibility |
|---|---|
| [`takd/mlp.py`](takd/mlp.py) | NumPy MLP (ReLU, softmax, SGD + momentum). One training path handles both plain CE and the KD loss: gradient at the logits is $`\alpha(p-y)+(1-\alpha)T(p_T-q_T)`$. |
| [`takd/distill.py`](takd/distill.py) | `soften` (temperature-scaled teacher probabilities), `train_with_kd(student, teacher, ...)`, and `train_with_takd(student, assistant, teacher, ...)` — the two-step recipe. |
| [`takd/data.py`](takd/data.py) | Digits dataset, standardization, deterministic split, and the small labeled subset the students train on (limited-data regime, where soft targets matter most). |
| [`takd/experiments.py`](takd/experiments.py) | `run_comparison` (NOKD/BLKD/TAKD with parameter counts) and `size_gap_sweep` (fixed student, growing teacher — why TAKD exists). |
| [`examples/run_comparison.py`](examples/run_comparison.py) | Prints the three-recipe comparison table. |
| [`examples/size_gap_sweep.py`](examples/size_gap_sweep.py) | Prints the capacity-gap sweep. |
| `tests/` | Gradient correctness (KD term vanishes at `alpha=1`), softening behavior, learning sanity checks, and the TAKD-beats-NOKD claim for the pinned config. |

## How the pieces fit

![Teacher-assistant knowledge distillation · Architecture and data flow](docs/architecture.svg)

## Run it

```bash
pip install -r requirements.txt
python examples/run_comparison.py       # NOKD vs BLKD vs TAKD
python examples/size_gap_sweep.py       # why the assistant is needed
python -m pytest tests/ -q
```

Sample run (`--seed 0`): teacher ≈ 0.97 test accuracy; the same 12-hidden-unit
(910-parameter) student lands around 0.94 with hard labels alone and around
0.95–0.96 with either distillation recipe. Distillation-beats-NOKD is the
robust effect at this scale and is asserted in `tests/test_distill.py`.
Whether TAKD also edges out BLKD depends on the capacity gap: on a dataset
this small the gap between a 17k-parameter teacher and a 910-parameter student
is modest, so the two recipes finish close together — consistent with the
original paper, where the assistant's advantage appears as the gap grows
(deep CNNs, much larger spreads). `size_gap_sweep.py` shows the mechanism:
past a point, a bigger teacher stops helping the same small student.

## Notes

- The KD loss follows Hinton et al.: $`L=\alpha\,\mathrm{CE}(y,p)+(1-\alpha)T^2\,\mathrm{KL}(q_T\Vert p_T)`$,
  implemented direc