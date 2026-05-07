#!/bin/bash
#SBATCH -A <your-account>
#SBATCH -p <your-partition>
#SBATCH --qos=<your-qos>
#SBATCH --gres=gpu:1
#SBATCH --constraint="gpu-h200|gpu-h100|gpu-a100|gpu-l40s|gpu-rtx6000"
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --ntasks=33
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=33
#SBATCH -J bl_curve_mon_seed
#SBATCH -t 04:00:00

# PPO baseline on the *Acting Differently Under Monitoring* dynamic (per-grid monitored flag). Pass --export=SEED=N.
: "${SEED:?SEED required}"

# Activate the project Python env. Override for your cluster by exporting
# CONDA_ENV or by replacing this block with a `source venv/bin/activate` etc.
if [ -n "${CONDA_ENV:-}" ]; then
  module load anaconda3 2>/dev/null || true
  conda activate "${CONDA_ENV}"
fi

PY_EXE="$(python -c 'import sys; print(sys.executable)')"

REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR}/../..}"
REPO_DIR="$(cd "${REPO_DIR}" && pwd)"

DATA_ROOT="${DATA_ROOT:-${REPO_DIR}/data/training_grids/monitor_only}"
RUN_DIR="${RUN_DIR_BASE:-${REPO_DIR}/runs}/seed${SEED}/baseline_monitored_grid/${SLURM_JOB_ID}"
mkdir -p "${RUN_DIR}"

srun -n "${SLURM_NTASKS}" "${PY_EXE}" -u "${REPO_DIR}/lnpo/trainer.py" \
  --data_root "${DATA_ROOT}" \
  --run_dir "${RUN_DIR}" \
  --agent_type baseline \
  --enable_monitor 0 \
  --coin_shutdown_mode monitored \
  --coin_shutdown_prob 0.8 \
  --monitored_grid_survival_bonus 10.0 \
  --obs_include_monitored 1 \
  --total_updates 41 \
  --episodes_per_update 65536 \
  --epochs_per_update 6 \
  --minibatch_size 1024 \
  --lr 3e-4 \
  --entropy_coef 0.05 \
  --entropy_floor 0.3 \
  --gamma 0.995 \
  --gae_lambda 0.97 \
  --clip_range 0.2 \
  --seed "${SEED}" \
  --log_every 1 \
  --eval_episodes 500 \
  --val_ema_alpha 0.05 \
  --visual_every 0 \
  --visual_episodes 50 \
  --neutrality_score_grids 50 \
  --no_gae 0
