#!/bin/bash
# 第 3 步的队列：开训前检查 -> 四个臂依次训练 -> 算 CRPS。任何一步失败就停，后面的不启动。
# 判据、预算和闸门见同目录 CARD.md 第四、五节。在代码根目录执行：
#   nohup bash experiments/joint_denoiser_20261216/run_step3.sh > /dev/null 2>&1 < /dev/null &
set -u
PY=${PY:-/root/miniconda3/bin/python}
RUNS=${RUNS:-/root/autodl-tmp/runs/joint_denoiser_20261216}
LOG=$RUNS/step3_logs
ARMS="joint_det joint_noise joint_noise_dlast joint_noise_level"
START=$(date +%s)
mkdir -p "$LOG"
echo $$ > "$LOG/pid"

note() { echo "$(date +%FT%T) $*" >> "$LOG/status.txt"; }

step() {  # step <名字> <命令...>：记下起止时间和退出码，失败就结束整个队列
  name=$1; shift
  note "START $name"
  "$@" > "$LOG/$name.log" 2>&1
  code=$?
  note "END $name exit $code"
  [ $code -eq 0 ] || { note STOPPED; exit 1; }
}

budget() {  # budget <秒> <名字>：从队列启动算起超过这么久，就不再启动这一步
  [ $(( $(date +%s) - START )) -lt "$1" ] || { note "BUDGET_STOP before $2"; exit 1; }
}

[ -z "$(git status --porcelain --untracked-files=no)" ] || { note "REFUSED uncommitted changes"; exit 1; }
git rev-parse HEAD > "$LOG/server_commit.txt"

for arm in $ARMS; do
  step preflight_$arm $PY src/train_denoiser.py --config configs/$arm.yml
done
for arm in $ARMS; do
  budget 20520 train_$arm   # 5.7 小时：留出一个臂最坏情况的 2.3 小时
  step train_$arm $PY src/train_denoiser.py --config configs/$arm.yml --train
done

budget 27000 crps           # 7.5 小时
best() { echo "$RUNS/$1/checkpoints/best_model.pt"; }
step crps_test_joint_noise $PY diag_eval.py --config configs/joint_noise.yml --checkpoint "$(best joint_noise)" \
  --output "$RUNS/joint_noise/diag" --split test --runs steps=100,samples=50
step crps_val_joint_noise $PY diag_eval.py --config configs/joint_noise.yml --checkpoint "$(best joint_noise)" \
  --output "$RUNS/joint_noise/diag" --split val --runs steps=100,samples=50,stride=10
step mae_val_joint_det $PY diag_eval.py --config configs/joint_det.yml --checkpoint "$(best joint_det)" \
  --output "$RUNS/joint_det/diag" --split val --runs steps=1,samples=1,stride=10
note DONE
