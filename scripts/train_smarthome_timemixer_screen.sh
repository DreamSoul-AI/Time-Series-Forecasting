#!/usr/bin/env bash
set -euo pipefail

# Run SmartHome TimeMixer training in a detached `screen` session.
# - Activates ~/pytorch_venv
# - Sets PYTHONPATH so both src/ and ss/src/ are importable
# - Writes stdout/stderr to output/screen_logs/<session>.log
# - After training completes successfully, generates a loss plot PNG

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
SESSION_NAME="${1:-timemixer_${TIMESTAMP}}"

LOG_DIR="${REPO_ROOT}/output/screen_logs"
PLOT_DIR="${REPO_ROOT}/output/plots"
mkdir -p "$LOG_DIR" "$PLOT_DIR"

LOG_FILE="${LOG_DIR}/${SESSION_NAME}.log"
PLOT_FILE="${PLOT_DIR}/${SESSION_NAME}_loss.png"

if ! command -v screen >/dev/null 2>&1; then
  echo "ERROR: 'screen' not found. Please install it (e.g., 'sudo apt-get install screen') or use tmux." >&2
  exit 1
fi

# Use bash -lc so that venv activation works in a login-style shell.
SCREEN_CMD=$(cat <<EOF
set -euo pipefail
cd "$REPO_ROOT"
source ~/pytorch_venv/bin/activate
export PYTHONPATH="src:ss/src:\$PYTHONPATH"

echo "===== START ====="
echo "time: $(date)"
echo "session: ${SESSION_NAME}"
echo "cwd: $(pwd)"
echo "python: $(command -v python)"
echo "PYTHONPATH: \$PYTHONPATH"
echo "log: ${LOG_FILE}"
echo "==============="

# Training
python src/train_model.py

# Plot (only if training exits with code 0)
python scripts/plot_loss.py --runs_root "output/logger/train/runs" --out "${PLOT_FILE}"

echo "===== DONE ====="
echo "time: $(date)"
echo "plot: ${PLOT_FILE}"
EOF
)

screen -dmS "$SESSION_NAME" bash -lc "$SCREEN_CMD"' 2>&1 | tee "$LOG_FILE"

cat <<MSG
Started detached screen session: $SESSION_NAME

How to view live output:
  screen -r $SESSION_NAME
(detach with: Ctrl-a d)

Where logs are:
  $LOG_FILE

Where TensorBoard logs are:
  $REPO_ROOT/output/logger/train/runs/

Where the loss plot will be written after training completes:
  $PLOT_FILE
MSG
