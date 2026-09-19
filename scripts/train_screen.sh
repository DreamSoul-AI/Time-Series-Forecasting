#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/train_screen.sh [SESSION_NAME]
# Example:
#   bash scripts/train_screen.sh tm_3d1d

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SESSION_NAME="${1:-timemixer_3d1d}"
TS="$(date +%Y%m%d_%H%M%S)"

LOG_DIR="$ROOT_DIR/output/screen_logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/${SESSION_NAME}_${TS}.log"

# If you use a different venv, change it here.
VENV_ACTIVATE="$HOME/pytorch_venv/bin/activate"

CMD="cd \"$ROOT_DIR\" && \
  source \"$VENV_ACTIVATE\" && \
  export PYTHONPATH=\"$ROOT_DIR/src:$ROOT_DIR/ss/src${PYTHONPATH:+:$PYTHONPATH}\" && \
  python -u src/train_model.py 2>&1 | tee -a \"$LOG_FILE\""

echo "Session: $SESSION_NAME"
echo "Log: $LOG_FILE"

echo "Starting screen session in background..."
screen -dmS "$SESSION_NAME" bash -lc "$CMD"

echo "OK. Check status with:  screen -ls"
echo "Attach with:            screen -r $SESSION_NAME"
echo "Follow log with:        tail -f $LOG_FILE"
