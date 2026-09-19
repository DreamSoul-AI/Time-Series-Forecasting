#!/usr/bin/env bash
set -uo pipefail

EXP_ROOT="${1:?usage: auto_continue_timemixer_ct_paddingfix.sh EXP_ROOT}"
POLL_SECONDS="${POLL_SECONDS:-60}"
MAX_WAIT_HOURS="${MAX_WAIT_HOURS:-12}"
MAX_PARALLEL="${MAX_PARALLEL:-3}"
PROJECT_ROOT="/root/Smart-Home-Assistant-pushu/Two-tower"
SELECTION="$EXP_ROOT/lr_selection_summary.json"
LOG="$EXP_ROOT/auto_full_driver.log"
START_EPOCH="$(date +%s)"

log() {
  printf '[%s] %s\n' "$(date --iso-8601=seconds)" "$*" | tee -a "$LOG"
}

log "Waiting for completed LR selection: $SELECTION"
while [[ ! -f "$SELECTION" ]]; do
  for status_file in "$EXP_ROOT"/status/full/*.status; do
    [[ -e "$status_file" ]] || continue
    status="$(<"$status_file")"
    case "$status" in
      FAILED*|BLOCKED*)
        log "Abort: pilot status failure in $status_file: $status"
        exit 1
        ;;
    esac
  done

  now="$(date +%s)"
  if (( now - START_EPOCH > MAX_WAIT_HOURS * 3600 )); then
    log "Abort: LR selection did not finish within ${MAX_WAIT_HOURS} hours"
    exit 1
  fi
  sleep "$POLL_SECONDS"
done

cd "$PROJECT_ROOT" || exit 1
log "LR selection found; generating full 15-device configs"
if ! python3 src/manage_timemixer_ct_paddingfix.py generate-full --exp-root "$EXP_ROOT" >> "$LOG" 2>&1; then
  log "Abort: full config generation failed"
  exit 1
fi

FULL_LAUNCHER="$EXP_ROOT/full_selected_lr/run_full_selected_lr.sh"
if [[ ! -x "$FULL_LAUNCHER" ]]; then
  log "Abort: full launcher missing or not executable: $FULL_LAUNCHER"
  exit 1
fi

log "Starting full TimeMixer-CT run with MAX_PARALLEL=$MAX_PARALLEL"
MAX_PARALLEL="$MAX_PARALLEL" bash "$FULL_LAUNCHER" >> "$LOG" 2>&1
rc=$?
done_count=0
for status_file in "$EXP_ROOT"/full_selected_lr/status/full/*.status; do
  [[ -e "$status_file" ]] || continue
  status="$(<"$status_file")"
  case "$status" in
    DONE*)
      ((done_count += 1))
      ;;
    FAILED*|BLOCKED*)
      log "Full-run failure in $status_file: $status"
      rc=1
      ;;
  esac
done

if (( done_count != 15 )); then
  log "Full run incomplete: expected 15 DONE statuses, found $done_count"
  rc=1
fi
if [[ $rc -ne 0 ]]; then
  log "Full TimeMixer-CT launcher exited with rc=$rc"
  exit "$rc"
fi
log "Full TimeMixer-CT run completed with all 15 devices DONE"
