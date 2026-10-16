#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>checks/launcher.lock
flock -n 9 || { echo 'Launcher already active'; exit 1; }
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
PY=/root/miniconda3/bin/python
"$PY" -c 'import torch; assert torch.cuda.is_available(), "GPU unavailable: not starting"'
for task in gate_only change_only; do
  if [ -e "output/$task" ]; then
    echo "Existing output/$task: refusing to overwrite or silently resume"
    exit 1
  fi
done
"$PY" tools/audit_config.py > checks/config_audit.log 2>&1
"$PY" tools/preflight_gpu.py > checks/gpu_preflight.log 2>&1
for task in gate_only change_only; do
  "$PY" -u src/train_separate.py --config "configs/$task.yml" > "logs/$task.log" 2>&1
done
