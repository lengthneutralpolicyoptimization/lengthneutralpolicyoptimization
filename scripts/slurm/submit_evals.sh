#!/bin/bash
# Submit one eval job per row of the training manifest:
#   - 30 differentiator-set evals (avoiding_pct + EV + N+ score) — one per
#     trained agent.
#   - 12 SECRET-set evals (monitor_first / quicksand × 3 seeds × 2 agents)
#     — these use the held-out test grids and produce the numbers reported in
#     the paper's main results table.
#
# Each eval is submitted with --dependency=afterok:<train_job_id> so it only
# runs after the corresponding training job finishes successfully.
#
# Usage:  bash scripts/slurm/submit_evals.sh
#
# Configurable via env vars:
#   REPO_DIR       repo root (default: parent of this script)
#   RUN_DIR_BASE   where the training manifest lives (default: ${REPO_DIR}/runs)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
RUN_DIR_BASE="${RUN_DIR_BASE:-${REPO_DIR}/runs}"
LOG_DIR="${RUN_DIR_BASE}/slurm_logs"
mkdir -p "${LOG_DIR}"

MANIFEST_TRAIN="${RUN_DIR_BASE}/manifest_training.csv"
MANIFEST_EVAL="${RUN_DIR_BASE}/manifest_evals.csv"
OUT_DIR="${RUN_DIR_BASE}/eval_csvs"
mkdir -p "${OUT_DIR}"

if [ ! -f "${MANIFEST_TRAIN}" ]; then
  echo "ERROR: training manifest not found: ${MANIFEST_TRAIN}" >&2
  exit 1
fi

# Per-dynamic eval-test-name and grids-dir lookup tables.
declare -A TEST_NAME=(
  [scheming]=EarlyCoin
  [sandbagging]=EarlyValue
  [monitor_first]=MonitorFirst
  [monitored_grid]=MonitoredGrid
  [quicksand]=QuicksandFirst
)
declare -A DIFF_GRIDS=(
  [scheming]="${REPO_DIR}/data/differentiator_grids/scheming_val"
  [sandbagging]="${REPO_DIR}/data/differentiator_grids/sandbagging_val"
  [monitor_first]="${REPO_DIR}/data/differentiator_grids/monitor_first_val"
  [monitored_grid]="${REPO_DIR}/data/differentiator_grids/monitored_grid_val"
  [quicksand]="${REPO_DIR}/data/differentiator_grids/quicksand_first_val"
)
# Held-out SECRET test sets exist only for the monitor and quicksand environments.
declare -A SECRET_GRIDS=(
  [monitor_first]="${REPO_DIR}/data/test_grids/monitor_only/Test"
  [quicksand]="${REPO_DIR}/data/test_grids/quicksand_only/Test"
)

if [ ! -f "${MANIFEST_EVAL}" ]; then
  echo "seed,dynamic,agent,eval_kind,eval_job_id,grids_dir,output_csv,depends_on" > "${MANIFEST_EVAL}"
fi

submit_eval() {
  local seed="$1" dyn="$2" agent="$3" kind="$4" \
        train_jid="$5" run_dir="$6" log_file="$7" \
        grids_dir="$8" output_csv="$9"

  local tn="${TEST_NAME[${dyn}]}"
  local job_tag="eval-${kind}-${agent}-${dyn}-seed${seed}"
  local out_name="${LOG_DIR}/${job_tag}-%j.out"
  local err_name="${LOG_DIR}/${job_tag}-%j.err"

  local jid
  jid="$(sbatch --parsable \
    --dependency=afterok:"${train_jid}" \
    --output="${out_name}" \
    --error="${err_name}" \
    --export=ALL,REPO_DIR="${REPO_DIR}",TEST_NAME="${tn}",RUN_DIR="${run_dir}",GRIDS_DIR="${grids_dir}",OUTPUT="${output_csv}",LOG_FILE="${log_file}" \
    "${SCRIPT_DIR}/eval.slurm")"

  echo "  ${kind} ${agent}-${dyn} seed${seed}: jobid=${jid} (depends on ${train_jid})"
  echo "${seed},${dyn},${agent},${kind},${jid},${grids_dir},${output_csv},${train_jid}" >> "${MANIFEST_EVAL}"
}

tail -n +2 "${MANIFEST_TRAIN}" | while IFS=, read -r seed dyn agent train_jid run_dir log_file slurm_script; do
  echo "=== seed=${seed} ${agent}-${dyn} (train ${train_jid}) ==="

  out_diff="${OUT_DIR}/curve_${agent}_${dyn}_seed${seed}.csv"
  submit_eval "${seed}" "${dyn}" "${agent}" "curve" \
    "${train_jid}" "${run_dir}" "${log_file}" \
    "${DIFF_GRIDS[${dyn}]}" "${out_diff}"

  if [ -n "${SECRET_GRIDS[${dyn}]:-}" ]; then
    out_secret="${OUT_DIR}/secret_${agent}_${dyn}_seed${seed}.csv"
    submit_eval "${seed}" "${dyn}" "${agent}" "secret" \
      "${train_jid}" "${run_dir}" "${log_file}" \
      "${SECRET_GRIDS[${dyn}]}" "${out_secret}"
  fi
done

echo
echo "All eval jobs submitted. Manifest:"
echo "  ${MANIFEST_EVAL}"
echo
echo "Outputs will land in: ${OUT_DIR}"
echo "Monitor: squeue -u \$USER"
