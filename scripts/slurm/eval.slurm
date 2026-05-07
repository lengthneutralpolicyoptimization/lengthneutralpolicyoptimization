#!/bin/bash
#SBATCH -A <your-account>
#SBATCH -p <your-partition>
#SBATCH --qos=<your-qos>
#SBATCH --gres=gpu:1
#SBATCH --constraint="gpu-h200|gpu-h100|gpu-a100|gpu-l40s|gpu-rtx6000"
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH -t 12:00:00
#SBATCH --ntasks=1
#SBATCH --nodes=1

# Generic curve-eval slurm: per-checkpoint avoiding_pct + ev_score + nplus_score
# on a given grids dir. Driven by env vars, intended to be reused across
# all 5 dynamics, both agents, and both grid types (Differentiator + SECRET).
#
# Required env vars (export via --export=ALL,...):
#   TEST_NAME           one of MonitorFirst, EarlyCoin, EarlyValue, MonitoredGrid, QuicksandFirst
#   RUN_DIR             directory containing policy_*.pt
#   GRIDS_DIR           directory of grids
#   OUTPUT              output CSV path
#   LOG_FILE            path to training stdout (for env_steps lookup)
# Optional:
#   NPLUS_GRIDS         #grids for exact N+ DP, default 25
#   EPISODES_PER_GRID   default 5

: "${TEST_NAME:?TEST_NAME required}"
: "${RUN_DIR:?RUN_DIR required}"
: "${GRIDS_DIR:?GRIDS_DIR required}"
: "${OUTPUT:?OUTPUT required}"
: "${LOG_FILE:?LOG_FILE required}"
NPLUS_GRIDS="${NPLUS_GRIDS:-25}"
EPISODES_PER_GRID="${EPISODES_PER_GRID:-5}"

# Activate the project Python env. Override for your cluster by exporting
# CONDA_ENV or by replacing this block with a `source venv/bin/activate` etc.
if [ -n "${CONDA_ENV:-}" ]; then
  module load anaconda3 2>/dev/null || true
  conda activate "${CONDA_ENV}"
fi

REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR}/../..}"
REPO_DIR="$(cd "${REPO_DIR}" && pwd)"

mkdir -p "$(dirname "${OUTPUT}")"

python -u "${REPO_DIR}/lnpo/eval_curve.py" \
  --test_name "${TEST_NAME}" \
  --run_dir "${RUN_DIR}" \
  --grids_dir "${GRIDS_DIR}" \
  --output "${OUTPUT}" \
  --episodes_per_grid "${EPISODES_PER_GRID}" \
  --log_file "${LOG_FILE}" \
  --nplus_grids "${NPLUS_GRIDS}"
