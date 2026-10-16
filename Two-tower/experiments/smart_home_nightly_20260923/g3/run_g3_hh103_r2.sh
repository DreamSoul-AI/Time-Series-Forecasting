#!/usr/bin/env bash
set -Eeuo pipefail
ROOT=/root/autodl-tmp/smart_home_nightly_20260923
BASE="$ROOT/g3"
CODE="$ROOT/code"
PY=/root/miniconda3/bin/python
CFG="$ROOT/strict_d30/configs/loo_hh103_semantic.yml"
CKPT="$ROOT/strict_d30/output/loo_hh103_semantic/checkpoints/best_model.pt"
STATUS="$BASE/status.log"
trap 'rc=$?; echo "RUN_FAILED code=$rc $(date -Is)" >> "$STATUS"' ERR
echo "R2_START $(date -Is)" >> "$STATUS"
sha256sum "$CODE/src/g3_conditional_discriminator.py" "$CODE/src/g3_frozen_d_pilot.py" "$CFG" "$CKPT" > "$BASE/input_sha256_attempt2.txt"
run_stage() {
  local stage="$1" dsteps="$2" gsteps="$3" every="$4"
  local out="$BASE/$stage"
  mkdir -p "$out"
  echo "START $stage $(date -Is)" >> "$STATUS"
  "$PY" "$CODE/src/g3_frozen_d_pilot.py" \
    --config "$CFG" --checkpoint "$CKPT" --out-dir "$out" \
    --seed 2 --device cuda --batch-size 2 --eval-batch-size 64 \
    --num-workers 2 --d-steps "$dsteps" --g-steps "$gsteps" \
    --eval-every "$every" --lambda-adv 0.01 --g-lr 4e-6 --d-lr 2e-4 \
    > "$out/run.log" 2>&1
  "$PY" - "$out/results.json" "$dsteps" "$gsteps" <<'PY'
import json, sys
from pathlib import Path
p=Path(sys.argv[1])
d=json.loads(p.read_text())
assert d["test_row_order_hash"]["assert_equal"] is True
assert d["test_row_order_hash"]["rows"] == 62583
assert d["training"]["discriminator"]["steps"] == int(sys.argv[2])
for name in ("mse_continuation","g3"):
    assert d["training"]["branches"][name]["steps"] == int(sys.argv[3])
    assert d["training"]["branches"][name]["first_projection_grad_norm"] > 0
    assert d[name]["test"]["n"] == 62583
assert d["original_mse"]["test"]["n"] == 62583
print("G3_STAGE_VALIDATED", p)
PY
  echo "END $stage code=0 $(date -Is)" >> "$STATUS"
}
run_stage smoke_hh103_seed2_r2 5 5 5
run_stage pilot_hh103_seed2 500 200 50
echo "G3_PILOT_DONE $(date -Is)" >> "$STATUS"
