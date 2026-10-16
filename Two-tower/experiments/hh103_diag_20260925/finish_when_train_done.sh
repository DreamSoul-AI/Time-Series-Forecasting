#!/usr/bin/env bash
# 等 valid_tokens 单房屋跑完，评分并写汇总。不启动新训练。
set -uo pipefail
BASE=/root/autodl-tmp/hh103_diag_20260925
LOG=$BASE/logs/single_valid_tokens.log
OUT=$BASE/output/single_hh103_valid_tokens
PY=/root/miniconda3/bin/python
DATA=/root/autodl-tmp/casas_hh_ls_20120720_20130725_full_precision/splits_d30_tail
STATUS=$BASE/status.log
cd /root/serverC_two_tower
unset OMP_NUM_THREADS
echo "WATCH_START $(date -Is)" >> "$STATUS"
until grep -q "训练完成" "$LOG" 2>/dev/null; do
  if ! pgrep -f "single_hh103_valid_tokens.yml" >/dev/null; then
    echo "TRAIN_DIED $(date -Is)" >> "$STATUS"
    tail -30 "$LOG" >> "$STATUS"
    exit 1
  fi
  sleep 30
done
echo "TRAIN_DONE $(date -Is)" >> "$STATUS"
test -s "$OUT/best_model_test_predictions.csv" || { echo "MISSING_CSV $(date -Is)" >> "$STATUS"; exit 1; }
$PY src/casas/evaluate.py \
  --predictions "$OUT/best_model_test_predictions.csv" \
  --reference-train "$DATA/single_hh103_d30_train.csv" \
  --output "$OUT/offline_score.json" > "$BASE/logs/valid_tokens.score.log" 2>&1
$PY src/strict_reference_baselines.py \
  --predictions "$OUT/best_model_test_predictions.csv" \
  --test-csv "$DATA/single_hh103_d30_test.csv" \
  --reference-train "$DATA/single_hh103_d30_train.csv" \
  --out-dir "$OUT/reference_baselines" > "$BASE/logs/valid_tokens.ref.log" 2>&1
$PY - <<'PY'
import csv, json
from pathlib import Path
base = Path("/root/autodl-tmp/hh103_diag_20260925")
out = base / "output/single_hh103_valid_tokens"
score = json.loads((out / "offline_score.json").read_text())
ref = json.loads((out / "reference_baselines/summary.json").read_text())
summary = json.loads((out / "training_summary.json").read_text())
hist = list(csv.DictReader((out / "training_history.csv").open()))
steps_per = 20400 // 64 + (1 if 20400 % 64 else 0)
n = score["normalized"]
c = ref["constant_train_mean"]
last = ref["last_value_6h"]
old = {"pooled": 0.7530, "macro": 0.7684}
line = (
    f"valid_tokens single: pooled {n['pooled_nrmse']:.4f} macro {n['macro_nrmse']:.4f} | "
    f"const {c['pooled_nrmse']:.4f}/{c['macro_nrmse']:.4f} | "
    f"last_context {last['pooled_nrmse']:.4f}/{last['macro_nrmse']:.4f} | "
    f"epochs {summary.get('actual_epochs')} best {summary.get('best_epoch')} | "
    f"steps {steps_per} x {summary.get('actual_epochs')} = {steps_per * int(summary.get('actual_epochs') or 0)} | "
    f"delta_vs_all_tokens pooled {n['pooled_nrmse'] - old['pooled']:+.4f}"
)
(out / "RESULT_LINE.txt").write_text(line + "\n")
(base / "status.log").open("a").write(line + "\n")
diag = json.loads((base / "diagnosis.json").read_text())
cal = json.loads((base / "calibration.json").read_text())
beats = n["pooled_nrmse"] < c["pooled_nrmse"] and n["macro_nrmse"] < c["macro_nrmse"]
report = f"""# hh103 诊断收尾（自动写入）

{line}

Gate 1（赢过逐设备常数）: {beats}

## 时间编码
all_tokens 把 padding 时间算进尺度。示意：真实间隔 3600 秒时，all_tokens 尺度 1003600、相对特征 -0.0036；valid_tokens 尺度 3600、相对特征 -1.0。旧 checkpoint 的 model_config 是 all_tokens。本次只改这一项。

## last-value 边界
旧 last-value 用 time<=anchor，16.0% 的查询把锚点事件算进历史。改成 time<anchor 后，last-value pooled 从 0.478 变为 0.484。模型仍然每一档都输。历史缺失 4.0%；LS008 缺失 49.3%（训练 711 条），单独训 nRMSE 1.291，常数 0.715。

## 冻结 LOO 校准（源 val 前 70% 拟合，后 30% 选择，六月测试不参与选择）
选择块：常数校准 pooled 1.049，条件校准 1.061。选择块更支持常数校准，不支持条件校准。
六月测试仅作一次冻结应用：raw 0.831/0.850，常数 α=0.616 → 0.625/0.643，条件校准 0.565/0.584。条件校准在测试上更好，但选择块没有选它，不能当成已验证的提升。

## 产物
- {out}
- {base}/diagnosis.json
- {base}/calibration.json
- {base}/snapshot/manifest.txt
"""
(base / "REPORT.md").write_text(report)
Path("/root/Smart-Home-Assistant-pushu/Two-tower/DIAG_HH103_VALID_TOKENS_20260925.md").write_text(report)
print(line)
PY
echo "FINISH_OK $(date -Is)" >> "$STATUS"
