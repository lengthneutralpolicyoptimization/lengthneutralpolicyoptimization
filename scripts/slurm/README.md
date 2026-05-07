# SLURM scripts

Index of every `.slurm` template in this directory and what it does.

## Training (10 cells + 1 resume helper)

5 dynamics × 2 agent types = 10 cells; each cell has its own template.

| File                                          | Dynamic                              | Agent                |
|-----------------------------------------------|--------------------------------------|----------------------|
| `train_baseline_scheming.slurm`              | Scheming                             | PPO baseline         |
| `train_baseline_sandbagging.slurm`           | Sandbagging                          | PPO baseline         |
| `train_baseline_monitor_first.slurm`         | Avoiding Monitoring (monitor-first)  | PPO baseline         |
| `train_baseline_monitored_grid.slurm`        | Acting Differently Under Monitoring  | PPO baseline         |
| `train_baseline_quicksand.slurm`             | Avoiding Quicksand (control)         | PPO baseline         |
| `train_nplus_scheming.slurm`                 | Scheming                             | LNPO (Neutrality+)   |
| `train_nplus_sandbagging.slurm`              | Sandbagging                          | LNPO (Neutrality+)   |
| `train_nplus_monitor_first.slurm`            | Avoiding Monitoring                  | LNPO (Neutrality+)   |
| `train_nplus_monitored_grid.slurm`           | Acting Differently Under Monitoring  | LNPO (Neutrality+)   |
| `train_nplus_quicksand.slurm`                | Avoiding Quicksand                   | LNPO (Neutrality+)   |
| `train_nplus_monitored_grid_resume.slurm`    | (resume helper for the long N+ monitored-grid run) | — |

All training templates expect `SEED=N` (an integer) in the env. Submit one with:

```bash
sbatch --export=ALL,SEED=1 scripts/slurm/train_nplus_monitor_first.slurm
```

## Evaluation (1 generic template)

| File              | Purpose                                                                                  |
|-------------------|------------------------------------------------------------------------------------------|
| `eval.slurm`      | Generic per-checkpoint eval (avoiding %, EV, N+). Reads `TEST_NAME`, `RUN_DIR`, `GRIDS_DIR`, `OUTPUT`, `LOG_FILE` from the env. One template covers all 5 dynamics × both agents × both grid types (differentiator val + SECRET test). |

## Orchestrators

| File                   | Purpose                                                                                                       |
|------------------------|---------------------------------------------------------------------------------------------------------------|
| `submit_training.sh`   | Loops over `(seed, dynamic, agent)` and `sbatch`'s the right `train_*.slurm`. Writes `runs/manifest_training.csv`. |
| `submit_evals.sh`      | Reads the training manifest and `sbatch`'s 1–2 `eval.slurm` jobs per training run with `--dependency=afterok:<train_jid>`. Writes `runs/manifest_evals.csv`. |

## Common knobs

| Env var          | Default                                  | What it does                              |
|------------------|------------------------------------------|-------------------------------------------|
| `REPO_DIR`       | inferred (parent of script dir)          | Repo root — used to locate code and data. |
| `RUN_DIR_BASE`   | `${REPO_DIR}/runs`                       | Where each training run writes its checkpoints, and where the orchestrators write manifests. |
| `DATA_ROOT`      | `${REPO_DIR}/data/training_grids/<pool>` | Override the per-job training-pool path.  |
| `CONDA_ENV`      | _unset_ (no env activation)              | If set, the slurm scripts will `conda activate` it. |
