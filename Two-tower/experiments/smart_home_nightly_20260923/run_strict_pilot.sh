#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/autodl-tmp/smart_home_nightly_20260923
CODE="$ROOT/code"
PY=/root/miniconda3/bin/python
LOG="$ROOT/strict_d30/logs"
mkdir -p "$LOG" "$ROOT/strict_d2/logs"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
cd "$CODE"
status="$LOG/status.log"
trap 'rc=$?; echo "RUN_FAILED code=$rc $(date -Is)" >> "$status"' ERR
echo "START $(date -Is)" >> "$status"
"$PY" - <<'PY'
import csv, json
from pathlib import Path
import yaml
root=Path('/root/autodl-tmp/smart_home_nightly_20260923')
manifest=json.loads((root/'strict_d30/protocol_manifest.json').read_text())
for name, case in manifest['cases'].items():
    cfg=yaml.safe_load(Path(case['config']).read_text())
    ds=cfg['dataset']
    assert ds['strict_source_stats'] is True
    assert ds['vocab_stats_csv'] is None
    assert ds['value_normalization']=='global'
    assert cfg['model']['device_embedding_mode']=='semantic'
    assert len(ds['sensor_vocab_names'])==119
    assert str(cfg['checkpoint']['dir']).startswith(str(root)+'/')
    for split in ('train','val','test'):
        with (Path(ds['data_dir'])/ds[split+'_csv']).open(newline='') as f:
            houses={row['house'] for row in csv.DictReader(f)}
        if split=='test':
            assert houses=={'hh103'}, (name, split, houses)
        elif name=='loo_hh103_semantic':
            assert 'hh103' not in houses and houses=={'hh101','hh102','hh104','hh105','hh106'}, (name,split,houses)
        elif name=='single_hh103':
            assert houses=={'hh103'}, (name,split,houses)
        elif name=='joint_all6_hh103':
            assert houses=={'hh101','hh102','hh103','hh104','hh105','hh106'}, (name,split,houses)
print('STRICT_PROTOCOL_AUDIT_PASS')
PY
sha256sum "$CODE/src/train.py" "$CODE/src/casas/data_module.py" "$CODE/src/casas/evaluate.py" "$ROOT"/strict_d30/configs/*.yml > "$LOG/sha256.txt"
run_case() {
  local tag="$1" cfg="$2" out="$3" logfile="$4"
  echo "START $tag $(date -Is)" >> "$status"
  if "$PY" "$CODE/src/train.py" --config "$cfg" --output_dir "$out" > "$logfile" 2>&1; then
    test -s "$out/training_summary.json"
    test -s "$out/checkpoints/best_model.pt"
    test -s "$out/best_model_test_predictions.csv"
    local ref
    if [[ "$tag" == strict_d2_* ]]; then
      ref=/root/autodl-tmp/casas_hh_ls_20120720_20130725_full_precision/splits_d2/single_hh103_d2_train.csv
    else
      ref=/root/autodl-tmp/casas_hh_ls_20120720_20130725_full_precision/splits_d30/single_hh103_d30_train.csv
    fi
    "$PY" "$CODE/src/casas/evaluate.py" --predictions "$out/best_model_test_predictions.csv" --reference-train "$ref" --output "$out/offline_score.json" > "$logfile.score" 2>&1
    test -s "$out/offline_score.json"
    echo "END $tag code=0 $(date -Is)" >> "$status"
  else
    rc=$?
    echo "END $tag code=$rc $(date -Is)" >> "$status"
    exit "$rc"
  fi
}
run_case strict_d2_loo_hh103_semantic "$ROOT/strict_d2/configs/loo_hh103_semantic.yml" "$ROOT/strict_d2/output/loo_hh103_semantic" "$ROOT/strict_d2/logs/loo_hh103_semantic.log"
run_case strict_d30_loo_hh103_semantic "$ROOT/strict_d30/configs/loo_hh103_semantic.yml" "$ROOT/strict_d30/output/loo_hh103_semantic" "$LOG/loo_hh103_semantic.log"
run_case strict_d30_single_hh103 "$ROOT/strict_d30/configs/single_hh103.yml" "$ROOT/strict_d30/output/single_hh103" "$LOG/single_hh103.log"
run_case strict_d30_joint_all6_hh103 "$ROOT/strict_d30/configs/joint_all6_hh103.yml" "$ROOT/strict_d30/output/joint_all6_hh103" "$LOG/joint_all6_hh103.log"
"$PY" - <<'PY'
import json
from pathlib import Path
root=Path('/root/autodl-tmp/smart_home_nightly_20260923/strict_d30/output')
cases=['loo_hh103_semantic','single_hh103','joint_all6_hh103']
hashes={case:json.loads((root/case/'offline_score.json').read_text())['query_identity_hash'] for case in cases}
assert len(set(hashes.values()))==1, hashes
print('SAME_TARGET_QUERIES_PASS', hashes)
PY
echo "PILOT_DONE $(date -Is)" >> "$status"
