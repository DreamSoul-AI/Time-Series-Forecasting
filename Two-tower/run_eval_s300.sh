#!/bin/bash
# Evaluate the two single-block (5-minute) checkpoints, then rerun the block rollout with them.
cd /root/autodl-tmp/hh103_query_denoiser_20261101
PY=/root/miniconda3/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
A=S300_R5_last_deterministic; B=S300_R1_last_velocity
(
$PY -u diag_eval.py --config configs/$A.yml --checkpoint output/$A/checkpoints/best_model.pt --output output/$A/diag --runs steps=1,samples=1,export=1 steps=1,samples=1,context_zero=1 > logs/eval_${A}_test.log 2>&1
$PY -u diag_eval.py --config configs/$A.yml --checkpoint output/$A/checkpoints/best_model.pt --output output/$A/diag --split val --runs steps=1,samples=1,export=1 > logs/eval_${A}_val.log 2>&1
$PY -u diag_rollout.py --any-span --config configs/R5_last_deterministic.yml --checkpoint output/$A/checkpoints/best_model.pt --output output/$A/diag --samples 1 --steps 1 --threads 6 --tag _s300model > logs/rollout_${A}.log 2>&1
echo CHAIN_DONE >> logs/rollout_${A}.log
) &
(
$PY -u diag_eval.py --config configs/$B.yml --checkpoint output/$B/checkpoints/best_model.pt --output output/$B/diag --runs steps=1,samples=20,export=1 steps=10,samples=20 steps=1,samples=10,context_zero=1 > logs/eval_${B}_test.log 2>&1
$PY -u diag_rollout.py --any-span --config configs/R1_last_velocity.yml --checkpoint output/$B/checkpoints/best_model.pt --output output/$B/diag --samples 20 --steps 1 --threads 6 --tag _s300model > logs/rollout_${B}.log 2>&1
$PY -u diag_eval.py --config configs/$B.yml --checkpoint output/$B/checkpoints/best_model.pt --output output/$B/diag --split val --runs steps=1,samples=20,export=1 > logs/eval_${B}_val.log 2>&1
echo CHAIN_DONE >> logs/eval_${B}_val.log
) &
wait
echo ALL_DONE > logs/eval_s300.done
