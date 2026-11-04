#!/bin/bash
# D-028 smokes. No checkpoint and no sbatch. Safe to run before the receipt commit.

unset LD_PRELOAD
export TMPDIR=/tmp
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
set -euo pipefail
REPO_ROOT="/rhome/ssing226/MastersThesis"
# shellcheck disable=SC1091
source "${REPO_ROOT}/scripts/batch_env.sh"
cd "$REPO_ROOT"
LAM="$("$PYTHON" -c "
import json
from pathlib import Path
print(format(json.loads(Path('research/log/d028_lambda.json').read_text())['lambda'], '.16g'))
")"
"$PYTHON" -m ode.train_d028 --arm param --seed 0 --smoke --accelerator cpu --lambda "$LAM"
"$PYTHON" -m ode.train_d028 --arm gate --seed 0 --smoke --accelerator cpu
"$PYTHON" -m ode.train_d028 --arm stage --seed 0 --smoke --accelerator cpu
echo SMOKE_OK
