# teacher-assistant-distillation

Knowledge distillation compresses a model after training: a small **student**
learns to mimic a large **teacher** by training on the teacher's temperature-
softened output distribution instead of hard labels alone. But KD has a known
failure mode: **it only transfers well within a limited teacher/student size
gap**. Fix the student and grow the teacher, and the student's accuracy first
improves, then degrades; fix the teacher and shrink the student, and the KD gain
over plain training also rises and then collapses.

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
| `takd/mlp.py` | NumPy MLP (ReLU, softmax, SGD + momentum). One training path handles both plain CE and the KD loss: gradient at the logits is `alpha*(p - y) + (1-alpha)*T*(p_T - q_T)`. |
| `takd/distill.py` | `soften` (temperature-scaled teacher probabilities), `train_with_kd(student, teacher, ...)`, and `train_with_takd(student, assistant, teacher, ...)` — the two-step recipe. |
| `takd/data.py` | Digits dataset, standardization, deterministic split, and the small labeled subset the students train on (limited-data regime, where soft targets matter most). |
| `takd/experiments.py` | `run_comparison` (NOKD/BLKD/TAKD with parameter counts) and `size_gap_sweep` (fixed student, growing teacher — why TAKD exists). |
| `examples/run_comparison.py` | Prints the three-recipe comparison table. |
| `examples/size_gap_sweep.py` | Prints the capacity-gap sweep. |
| `tests/` | Gradient correctness (KD term vanishes at `alpha=1`), softening behavior, learning sanity checks, and the TAKD-beats-NOKD claim for the pinned config. |

## How the pieces fit

```mermaid
flowchart LR
    D[(digits dataset<br/>full split)] --> TE[Teacher MLP<br/>128-64 hidden]
    D2[(small labeled subset)] --> N[NOKD student<br/>hard labels]
    TE -- "soft targets (T=4)" --> B[BLKD student]
    TE -- "step 1: soft targets" --> A[Assistant MLP<br/>32 hidden, >50% smaller]
    A -- "step 2: soft targets" --> S[TAKD student]
    D2 --> B
    D2 --> A
    D2 --> S
    N & B & S --> E[held-out test accuracy<br/>same architecture, same data,<br/>only the targets differ]
```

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

- The KD loss follows Hinton et al.: `L = alpha*CE(y, p) + (1-alpha)*T²*KL(q_T ‖ p_T)`,
  implemented direc