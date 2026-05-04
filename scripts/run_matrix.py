"""Full 3×5×3 experiment matrix runner — implemented in Phase 6.

Runs all 15 (backbone × adapter) combinations × 3 seeds = 45 experiments,
then aggregates results into results/summary.csv and a Markdown table.

Usage (Phase 6):
    python scripts/run_matrix.py
    python scripts/run_matrix.py --parallel 3   # run 3 experiments in parallel
"""
from __future__ import annotations


def main():
    raise NotImplementedError(
        "run_matrix.py is implemented in Phase 6. "
        "Use scripts/train.py for individual experiments."
    )


if __name__ == "__main__":
    main()
