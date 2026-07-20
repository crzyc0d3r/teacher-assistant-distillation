"""NOKD vs BLKD vs TAKD on the digits dataset. Run:

    python examples/run_comparison.py [--seed 0]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from takd import run_comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    r = run_comparison(seed=args.seed)

    print("\nModels (parameter counts):")
    print(f"  teacher   : {r.teacher_params:>7,} params   test acc {r.teacher_acc:.3f}")
    shrink = 100 * (1 - r.assistant_params / r.teacher_params)
    print(f"  assistant : {r.assistant_params:>7,} params   test acc {r.assistant_acc:.3f}"
          f"   ({shrink:.0f}% smaller than teacher)")
    print(f"  student   : {r.student_params:>7,} params")

    print("\nStudent test accuracy by training recipe:")
    rows = [("NOKD  (hard labels only)", r.nokd),
            ("BLKD  (distill from teacher)", r.blkd),
            ("TAKD  (teacher -> assistant -> student)", r.takd)]
    best = max(acc for _, acc in rows)
    for name, acc in rows:
        marker = "  <-- best" if acc == best else ""
        print(f"  {name:<42}{acc:.3f}{marker}")
    print(
        "\nSame student architecture and data in all three rows — only the "
        "targets differ.\n"
    )


if __name__ == "__main__":
    main()
