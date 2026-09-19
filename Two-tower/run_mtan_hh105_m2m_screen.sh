#!/usr/bin/env bash
set -euo pipefail

ROOT="/root/Smart-Home-Assistant-pushu/Two-tower"
EXP_DIR="/root/autodl-tmp/mtan_hh105_m2m_20260709"
CONFIG="$ROOT/config_mtan_hh105_m2m_cap4_time_seed2.yml"
LOG_DIR="$EXP_DIR/logs"
LOG="$LOG_DIR/hh105_mtan_direct_m2m_cap4_time_seed2.log"

mkdir -p "$LOG_DIR"
cd "$ROOT"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1

{
  date
  echo "config=$CONFIG"
  echo "log=$LOG"
  python3 src/train.py --config "$CONFIG"
  date
} > "$LOG" 2>&1
