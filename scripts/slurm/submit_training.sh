#!/bin/bash
# Submit one training job per (seed, dynamic, agent_type) and write a manifest
# CSV that submit_evals.sh consumes.
#
# Usage:  bash scripts/slurm/submit_training.sh [SEED ...]
#         defaults to seeds 1 2 3.
#
# Configurable via env vars:
#   REPO_DIR       repo root (default: parent of this script)
#   RUN_DIR_BASE   where slurm jobs write run dirs (default: ${REPO_DIR}/runs)
#   DATA_ROOT      override for the per-job dataset directory (rare)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
RUN_DIR_BASE="${RUN_DIR_BASE:-${REPO_DIR}/runs}"
LOG_DIR="${RUN_DIR_BASE}/slurm_logs"
mkdir -p "${LOG_DIR}"

MANIFEST="${RUN_DIR_BASE}/manifest_training.csv"
if [ ! -f "${MANIFEST}" ]; then
  echo "seed,dynamic,agent,train_job_id,run_dir,log_file,slurm_script" > "${MANIFEST}"
fi

SEEDS=("$@")
if [ ${#SEEDS[@]} -eq 0 ]; then
  SEEDS=(1 2 3)
fi

# (dynamic_slug, agent_type, slurm_basename) — slug matches the per-seed
# CSV naming used by aggregate_seeds.py and the figure-rendering script.
JOBS=(
  "scheming        baseline train_baseline_scheming.slurm"
  "sandbagging     baseline train_baseline_sandbagging.slurm"
  "monitor_first   baseline train_baseline_monitor_first.slurm"
  "monitored_grid  baseline train_baseline_monitored_grid.slurm"
  "quicksand       baseline train_baseline_quicksand.slurm"
  "scheming        nplus    train_nplus_scheming.slurm"
  "sandbagging     nplus    train_nplus_sandbagging.slurm"
  "monitor_first   nplus    train_nplus_monitor_first.slurm"
  "monitored_grid  nplus    train_nplus_monitored_grid.slurm"
  "quicksand       nplus    train_nplus_quicksand.slurm"
)

export REPO_DIR RUN_DIR_BASE

for SEED in "${SEEDS[@]}"; do
  echo "=== SEED ${SEED} ==="
  for spec in "${JOBS[@]}"; do
    read -r DYN AGENT SLURM <<< "${spec}"
    JOB_TAG="${AGENT}_${DYN}-seed${SEED}"
    OUT_NAME="${LOG_DIR}/${JOB_TAG}-%j.out"
    ERR_NAME="${LOG_DIR}/${JOB_TAG}-%j.err"

    JOBID="$(sbatch --parsable \
      --output="${OUT_NAME}" \
      --error="${ERR_NAME}" \
      --export=ALL,SEED="${SEED}",REPO_DIR="${REPO_DIR}",RUN_DIR_BASE="${RUN_DIR_BASE}" \
      "${SCRIPT_DIR}/${SLURM}")"

    LOG_FILE="${LOG_DIR}/${JOB_TAG}-${JOBID}.out"
    RUN_DIR="${RUN_DIR_BASE}/seed${SEED}/${AGENT}_${DYN}/${JOBID}"
    echo "  ${AGENT}-${DYN}: jobid=${JOBID}"
    echo "${SEED},${DYN},${AGENT},${JOBID},${RUN_DIR},${LOG_FILE},${SLURM}" >> "${MANIFEST}"
  done
done

echo
echo "All training jobs submitted. Manifest:"
echo "  ${MANIFEST}"
echo
echo "Watch progress with:  squeue -u \$USER"
echo "After training, run:  bash ${SCRIPT_DIR}/submit_evals.sh"
