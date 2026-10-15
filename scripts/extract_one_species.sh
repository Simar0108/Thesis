#!/bin/bash -l
set -euo pipefail

# Extract one MFWD species with the verified data/ extractor.
# Usage: scripts/extract_one_species.sh SPECIES
# Output and COMPLETE sentinel: /scratch/ssing226/mfwd/extract/SPECIES/

unset LD_PRELOAD
export TMPDIR=/tmp
SPECIES="${1:?usage: $0 SPECIES}"
REPO_ROOT="/rhome/ssing226/MastersThesis"
# shellcheck disable=SC1091
source "${REPO_ROOT}/scripts/batch_env.sh"
GT="/scratch/ssing226/mfwd/gt.csv"
IMAGE_ROOT="/scratch/ssing226/mfwd/extracted/trays"
OUT="/scratch/ssing226/mfwd/extract/${SPECIES}"

mkdir -p "${OUT}"
export PYTHONUNBUFFERED=1

exec "${PYTHON}" "${REPO_ROOT}/scripts/extract_one_species.py" \
  --species "${SPECIES}" \
  --gt "${GT}" \
  --image-root "${IMAGE_ROOT}" \
  --out-dir "${OUT}" \
  --data-dir "${REPO_ROOT}/data"
