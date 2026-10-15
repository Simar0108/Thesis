# Batch-environment contract. Source from every #SBATCH script.
# Research ODE invariant: unset LD_PRELOAD, node-writable TMPDIR and
# W&B dirs, full-path interpreter. Never use /scratch/ssing226 for
# TMPDIR or W&B (not writable on the GPU nodes; a leaked LD_PRELOAD
# of a login-node libcuda stub is ignored there and is not harmless
# once set -e meets a later mkdir failure).

unset LD_PRELOAD
export TMPDIR=/tmp

if [[ -z "${REPO_ROOT:-}" ]]; then
  echo "REFUSE: REPO_ROOT is not set before sourcing scripts/batch_env.sh" >&2
  exit 1
fi

PYTHON="/rhome/ssing226/.conda/envs/venv/bin/python"
if [[ ! -x "${PYTHON}" ]]; then
  echo "REFUSE: interpreter is not executable: ${PYTHON}" >&2
  exit 1
fi
export PYTHON

# Drop a submit-time scratch path if one was exported into the job.
case "${WANDB_DIR:-}" in
  /scratch/ssing226*) unset WANDB_DIR ;;
esac
case "${WANDB_CACHE_DIR:-}" in
  /scratch/ssing226*) unset WANDB_CACHE_DIR ;;
esac
case "${WANDB_ARTIFACT_DIR:-}" in
  /scratch/ssing226*) unset WANDB_ARTIFACT_DIR ;;
esac
case "${TMPDIR}" in
  /scratch/ssing226*) export TMPDIR=/tmp ;;
esac

export WANDB_DIR="${REPO_ROOT}/wandb"
export WANDB_CACHE_DIR="${REPO_ROOT}/wandb/cache"
export WANDB_ARTIFACT_DIR="${REPO_ROOT}/wandb/artifacts"
mkdir -p "${WANDB_DIR}" "${WANDB_CACHE_DIR}" "${WANDB_ARTIFACT_DIR}" "${TMPDIR}"

export MPLBACKEND=Agg
export MPLCONFIGDIR="${REPO_ROOT}/.mplconfig"
mkdir -p "${MPLCONFIGDIR}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
