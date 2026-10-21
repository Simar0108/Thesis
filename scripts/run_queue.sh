#!/bin/bash
# H2 extraction queue. Heartbeat goes to the shared repo log so a dead
# queue is visible from any host. Completed species are skipped.
# Does not conda-activate. extract_one_species.sh sources batch_env.sh.
set -euo pipefail
unset LD_PRELOAD
export TMPDIR=/tmp
export CONDA_PREFIX=/rhome/ssing226/.conda/envs/venv
REPO=/rhome/ssing226/MastersThesis
ROOT=/scratch/ssing226/mfwd/extract
HEARTBEAT="${REPO}/logs/h2_queue_heartbeat.log"
MAX=2
SPECIES=(
  AGRRE ALOMY ARTVU CHEAL CIRAR CONAR ECHCG GALAP GASPA GERMO
  LAMAL MATCH PLAMA POAAN POLAM POLAV POLCO POROL PULDY SOLNI
  SORFR SORHA SORKM SORKS SORRS SORSA SSYOF STEME THLAR VEROF
  VIOAR Weed ZEAKJ ZEALP AETCY
)
log() { echo "$(date -Is) $*"; }
heartbeat() {
  local last="none" line state="${1:-running}"
  line=$(find "$ROOT" -mindepth 2 -maxdepth 2 -name COMPLETE -printf '%T@ %h\n' 2>/dev/null | sort -n | tail -1 || true)
  if [[ -n "${line}" ]]; then
    last=$(basename "${line#* }")
  fi
  printf '%s state=%s last_complete=%s\n' "$(date -Is)" "$state" "$last" >> "$HEARTBEAT"
}
heartbeat running
(
  while true; do
    sleep 300
    heartbeat running
  done
) &
BEAT_PID=$!
trap 'kill "$BEAT_PID" 2>/dev/null || true' EXIT
running() {
  local n=0
  for s in "${SPECIES[@]}"; do
    if [[ -f "$ROOT/$s/PID" ]] && [[ ! -f "$ROOT/$s/COMPLETE" ]]; then
      pid=$(cat "$ROOT/$s/PID")
      if kill -0 "$pid" 2>/dev/null; then
        n=$((n+1))
      fi
    fi
  done
  echo "$n"
}
for s in "${SPECIES[@]}"; do
  if [[ -f "$ROOT/$s/COMPLETE" ]]; then
    log "SKIP $s already COMPLETE"
    continue
  fi
  while [[ "$(running)" -ge "$MAX" ]]; do
    sleep 20
  done
  mkdir -p "$ROOT/$s"
  log "START $s"
  nohup "$REPO/scripts/extract_one_species.sh" "$s" >"$ROOT/$s/job.log" 2>&1 &
  echo $! >"$ROOT/$s/PID"
done
# wait for stragglers
for s in "${SPECIES[@]}"; do
  if [[ -f "$ROOT/$s/PID" ]] && [[ ! -f "$ROOT/$s/COMPLETE" ]]; then
    pid=$(cat "$ROOT/$s/PID")
    if kill -0 "$pid" 2>/dev/null; then
      log "WAIT $s pid $pid"
      wait "$pid" || log "FAIL $s pid $pid"
    fi
  fi
done
log "QUEUE DONE"
heartbeat done
