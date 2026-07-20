"""Why TAKD exists: distill the same small student from ever-larger
teachers and watch the benefit stop growing (and often reverse) as the
capacity gap widens. Run:

    python examples/size_gap_sweep.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from takd import size_gap_sweep


def main() -> None:
    rows = size_gap_sweep()
    print("\nStudent fixed; teacher grows; direct KD (BLKD) each time:\n")
    print(f"{'teacher hidden layers':<24}{'teacher params':>16}{'student test acc':>20}")
    print("-" * 60)
    for arch, params, acc in rows:
        print(f"{arch:<24}{params:>16,}{acc:>20.3f}")
    print(
        "\nKD transfers well only within a limited size gap — the motivation "
        "for bridging\nbig gaps through an intermediate assistant (TAKD). "
        "Exact shape varies by seed\nand dataset; the plateau/regression at "
        "the largest gaps is the signal.\n"
    )


if __name__ == "__main__":
    main()
