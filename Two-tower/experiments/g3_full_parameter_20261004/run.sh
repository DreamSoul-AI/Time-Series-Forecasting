#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -e output ]]; then
  echo 'Output already exists; refusing to overwrite.' >&2
  exit 1
fi
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
/root/miniconda3/bin/python -c 'import torch; assert torch.cuda.is_available()'
/root/miniconda3/bin/python run_posttraining.py 2>&1 | tee logs/train.log
