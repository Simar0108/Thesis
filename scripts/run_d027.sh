#!/bin/bash
# Wave 1 has already run. Its checkpoints under checkpoints/h2resreg/loso_CHEAL/
# are a raw record. The one allowed relaunch is scripts/run_d027_wave2.sh.
set -euo pipefail
echo "REFUSE: D-027 wave 1 is a raw record. The one relaunch is scripts/run_d027_wave2.sh." >&2
exit 1
