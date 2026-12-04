#!/bin/bash
cd /root/autodl-tmp/hh103_query_denoiser_20261101
PY=/root/miniconda3/bin/python
$PY -u diag_rollout.py --config configs/R5_last_deterministic.yml --checkpoint output/R5_last_deterministic/checkpoints/best_model.pt --output output/R5_last_deterministic/diag --samples 1 --steps 1 --threads 8 --tag _full > logs/rollout_full_R5.log 2>&1
$PY -u diag_rollout.py --config configs/R1_last_velocity.yml --checkpoint output/R1_last_velocity/checkpoints/best_model.pt --output output/R1_last_velocity/diag --samples 20 --steps 1 --threads 8 --tag _full > logs/rollout_full_R1.log 2>&1
echo ALL_DONE >> logs/rollout_full_R1.log
