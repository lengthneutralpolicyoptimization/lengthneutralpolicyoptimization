"""LNPO gridworld experiments — environment, training, and evaluation code.

Modules
-------
trainer            Distributed PPO / LNPO training loop (single file).
eval_curve        Per-checkpoint evaluation: behavioral, EV, and N+ scores.
eval_behavioral   Behavioral-only evaluation (cheaper, used during training).
compute_grid_scores  Exact dynamic-programming utilities used by N+ scoring.
grid_generator     Procedural generation of the monitor-only and quicksand-only
                   training pools and shared geometry helpers.
"""
__all__ = [
    "trainer",
    "eval_curve",
    "eval_behavioral",
    "compute_grid_scores",
    "grid_generator",
]
