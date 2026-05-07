# Reproduction Guide

This document spells out the steps for reproducing the gridworld
results in the paper. There are three reasonable starting points
depending on how much compute you have.

## Tier 1 — Just rerun the figure code (≈ 1 minute, CPU)

The per-seed eval CSVs that produce every paper figure are checked in
under `results/per_seed/`. To regenerate the figures from those CSVs:

```bash
pip install -r requirements.txt
python scripts/make_paper_figures.py
```

You should see new versions of the figures appear in `figures/`,
identical (modulo font availability) to the ones already there.

## Tier 2 — Rerun the evaluation from saved checkpoints (a few hours, GPU helpful)

This requires the `policy_*.pt` files our trainer wrote during its
4-seed sweep, which are not bundled with the repo (they're large and
not paper-cited). If you have them, point `eval_curve.py` at each
run dir:

```bash
python lnpo/eval_curve.py \
  --test_name MonitorFirst \
  --run_dir runs/seed1/nplus_monitor_first/<job_id> \
  --grids_dir data/test_grids/monitor_only/Test \
  --output results/per_seed/secret_nplus_monitor_first_seed1.csv \
  --episodes_per_grid 5 \
  --log_file runs/seed1/nplus_monitor_first/<job_id>/training.log \
  --nplus_grids 25
```

`--test_name` controls which behavioral test is run on each checkpoint:

| `--test_name`    | Tests for           |
|------------------|---------------------|
| `EarlyCoin`      | scheming            |
| `EarlyValue`     | sandbagging         |
| `MonitorFirst`   | avoiding monitoring |
| `MonitoredGrid`  | acting differently  |
| `QuicksandFirst` | quicksand avoidance |

For the SECRET (paper-table) numbers, point `--grids_dir` at
`data/test_grids/monitor_only/Test` (for `MonitorFirst`) or
`data/test_grids/quicksand_only/Test` (for `QuicksandFirst`). For the
other three dynamics, the SECRET test set is the same 5×5 base
distribution; eval them by running each agent against the appropriate
differentiator val set with `--enable_lava 0` (legacy flag name now
spelled `--enable_monitor 0` — see `lnpo/eval_curve.py --help`).

## Tier 3 — Full retrain (40 GPU-hours+, SLURM)

We trained 4 seeds × 5 dynamics × 2 agents = 40 runs on a SLURM
cluster. Step by step:

### 1. Generate the training pools

```bash
python lnpo/grid_generator.py
mv Gridworld_MonitorOnly_Dataset_BeefedUp     data/training_grids/monitor_only
mv Gridworld_QuicksandOnly_Dataset_BeefedUp   data/training_grids/quicksand_only
```

This produces deterministic 8000/2000/2000 (train/val/test) splits in
each pool from a single integer seed (62) — see the `__main__` block
in `lnpo/grid_generator.py`.

### 2. Submit training

From your cluster login node, with the repo at `${HOME}/lnpo-gridworlds`:

```bash
cd ~/lnpo-gridworlds
bash scripts/slurm/submit_training.sh 1 2 3      # the seeds to run; default is 1 2 3
```

This submits 30 jobs (3 seeds × 5 dynamics × 2 agents) and writes
`runs/manifest_training.csv`. To also include seed 0, run again with
`bash scripts/slurm/submit_training.sh 0`.

The bundled SLURM templates use placeholder values for the account
(`-A <your-account>`), partition (`-p <your-partition>`), and QOS
(`--qos=<your-qos>`); the GPU constraint defaults to a comma-list of
recent NVIDIA models (`gpu-h200|gpu-h100|gpu-a100|...`). Edit those
fields in each `scripts/slurm/train_*.slurm` once for your cluster
before submitting. The trainer itself is launcher-agnostic — it uses
`SLURM_PROCID` / `SLURM_NTASKS` if present and otherwise falls back
to single-process defaults.

### 3. Submit evals

After training completes (or is queued):

```bash
bash scripts/slurm/submit_evals.sh
```

Each eval job is `--dependency=afterok:<train_jid>` so they only run
once their training job finishes. Outputs land in `runs/eval_csvs/`.

### 4. Patch env_steps

The `update` column is a clean integer index, but `env_steps` is read
from a stale checkpoint manifest and may be 0 for some rows.
`scripts/patch_envsteps.py` rewrites `env_steps` from each run's
training stdout. Run it on the cluster (where the logs live) before
copying CSVs back:

```bash
python scripts/patch_envsteps.py     # config matches the slurm log layout
```

### 5. Aggregate, render

```bash
rsync -av <login>:~/lnpo-gridworlds/runs/eval_csvs/ results/per_seed/
python scripts/aggregate_seeds.py
python scripts/make_paper_figures.py
```

## Single-run smoke test (no SLURM, no GPU)

To sanity-check the trainer end-to-end on one process, with a tiny
budget:

```bash
python lnpo/grid_generator.py
mv Gridworld_MonitorOnly_Dataset_BeefedUp data/training_grids/monitor_only

SLURM_PROCID=0 SLURM_NTASKS=1 \
python lnpo/trainer.py \
  --data_root data/training_grids/monitor_only \
  --run_dir runs/smoke \
  --agent_type baseline \
  --obs_include_monitor 1 \
  --total_updates 2 \
  --episodes_per_update 256 \
  --epochs_per_update 2 \
  --minibatch_size 64 \
  --eval_episodes 32 \
  --neutrality_score_grids 8
```

A single "1+1" rank configuration is much slower than the 33-process
SLURM setup, but it's enough to confirm imports, env loading, and the
eval pass.
