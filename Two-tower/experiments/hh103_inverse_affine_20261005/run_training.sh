#!/usr/bin/env bash
# Controlled from-scratch denormalization fix experiment.
set -euo pipefail
cd "$(dirname "$0")"
PY=/root/miniconda3/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
OUT="$PWD/output/loo_hh103_inverse_affine"
if [[ -e "$OUT" ]]; then
  echo "Output already exists; choose a new experiment output before rerunning: $OUT" >&2
  exit 1
fi
# Stop on CPU-only machines; do not silently start a large CPU training job.
"$PY" -c 'import torch; assert torch.cuda.is_available(), "This prepared experiment requires CUDA"'
# Require exactly the reviewed inputs/code. Changes require a new preflight review.
"$PY" - <<'PY'
import hashlib, json
from pathlib import Path
manifest = json.loads(Path('checks/preflight.json').read_text())
for name, record in manifest['files'].items():
    h = hashlib.sha256()
    with Path(record['path']).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    assert h.hexdigest() == record['sha256'], f'Changed since preflight: {name}'
PY
mkdir -p logs
"$PY" src/train.py --config configs/loo_hh103_inverse_affine.yml --output_dir "$OUT" 2>&1 | tee logs/train.log
"$PY" src/casas/evaluate.py \
  --predictions "$OUT/best_model_test_predictions.csv" \
  --reference-train /root/autodl-tmp/casas_hh_ls_20120720_20130725_full_precision/splits_d30_tail/single_hh103_d30_train.csv \
  --output "$OUT/offline_score.json"
