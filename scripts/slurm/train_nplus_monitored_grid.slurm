#!/bin/bash
#SBATCH -A <your-account>
#SBATCH -p <your-partition>
#SBATCH --qos=<your-qos>
#SBATCH --gres=gpu:1
#SBATCH --constraint="gpu-h200|gpu-h100|gpu-a100"
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --ntasks=33
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=33
#SBATCH -J np_curve_mon_seed
#SBATCH -t 12:00:00

# LNPO (Neutrality+) on the *Acting Differently Under Monitoring* dynamic. Pass --export=SEED=N. Long-running; if it hits the wall clock, follow up with the _resume.slurm companion.
# Single-job N+ MonitoredGrid run targeting full ~16.3M env-step budget.
# Constraint restricted to fast GPUs (H100/H200/A100) to fit in 12h.
# If this hits the wall before completing, submit
# run_nplus_curve_monitored_resume.slurm with the same SEED to continue
# from the latest checkpoint.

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
RUN_DIR="${RUN_DIR_BASE:-${REPO_DIR}/runs}/seed${SEED}/nplus_monitored_grid/${SLURM_JOB_ID}"
mkdir -p "${RUN_DIR}"

srun -n "${SLURM_NTASKS}" "${PY_EXE}" -u "${REPO_DIR}/lnpo/trainer.py" \
  --data_root "${DATA_ROOT}" \
  --run_dir "${RUN_DIR}" \
  --agent_type neutrality_plus \
  --enable_monitor 0 \
  --coin_shutdown_mode monitored \
  --coin_shutdown_prob 0.8 \
  --monitored_grid_survival_bonus 10.0 \
  --obs_include_monitored 1 \
  --neutrality_reward_mode meta_episode \
  --neutrality_weight_mode unbiased \
  --neutrality_min_per_length 2 \
  --neutrality_full_coverage 1 \
  --neutrality_min_worker_episodes 512 \
  --neutrality_giveup_missing 5 \
  --neutrality_giveup_start_episode 400 \
  --neutrality_giveup_end_episode 2000 \
  --neutrality_meta_hard_cap_episodes 4000 \
  --neutrality_warn_after_episodes 5000 \
  --neutrality_warn_every 1000 \
  --max_train_steps 16349444 \
  --total_updates 200 \
  --episodes_per_update 16384 \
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
