"""Constant / naive baselines for the event-query task (M0 in EXPERIMENT_LOG).

Baselines (all computed per valid query point, in normalized value space):
  - train_mean   : predict 0.0 (per-device z-score space => train mean).
  - context_mean : mean of the query device's valid context values; fallback train_mean.
  - last_value   : most recent valid context value of the query device; fallback train_mean.

Reports pooled normalized RMSE (same metric as best_val_rmse in training_summary),
macro normalized RMSE (mean of per-device RMSE), and raw-space RMSE
(same space as test_prediction_metrics.rmse).

Usage:
  python src/run_constant_baselines.py --config configs/hh101_m2m_mahv_masked_zscore.yml \
      --output output/constant_baselines_hh101_m2m.json
"""

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train import load_config, prepare_runtime_paths, create_data_module  # noqa: E402

BASELINES = ("train_mean", "context_mean", "last_value")


def _baseline_predictions(batch):
    """Return dict of {name: [B, Nq] prediction tensor} in normalized space."""
    context_sensor = batch["context_sensor"]          # [B, L]
    context_value = batch["context_value"]            # [B, L] or [B, L, 1]
    context_time = batch["context_time"]              # [B, L]
    if context_value.dim() == 3:
        context_value = context_value.squeeze(-1)
    if context_time.dim() == 3:
        context_time = context_time.squeeze(-1)
    context_mask = batch.get("context_mask")          # [B, L] True = padding
    query_sensor = batch["query_sensor"]              # [B, Nq]

    bsz, ctx_len = context_sensor.shape
    n_query = query_sensor.shape[1]

    valid = torch.ones(bsz, ctx_len, dtype=torch.bool)
    if context_mask is not None:
        valid = ~context_mask.bool()

    same_device = context_sensor.unsqueeze(1) == query_sensor.unsqueeze(-1)  # [B, Nq, L]
    usable = same_device & valid.unsqueeze(1)                                 # [B, Nq, L]
    usable_f = usable.float()
    counts = usable_f.sum(dim=-1)                                             # [B, Nq]
    has_any = counts > 0

    # context_mean
    value_exp = context_value.unsqueeze(1).expand(-1, n_query, -1)
    ctx_mean = (value_exp * usable_f).sum(dim=-1) / counts.clamp(min=1.0)
    ctx_mean = torch.where(has_any, ctx_mean, torch.zeros_like(ctx_mean))

    # last_value: pick usable position with max timestamp
    time_exp = context_time.unsqueeze(1).expand(-1, n_query, -1).to(torch.float64)
    neg_inf = torch.finfo(torch.float64).min
    masked_time = torch.where(usable, time_exp, torch.full_like(time_exp, neg_inf))
    last_idx = masked_time.argmax(dim=-1)                                     # [B, Nq]
    last_val = torch.gather(value_exp, 2, last_idx.unsqueeze(-1)).squeeze(-1)
    last_val = torch.where(has_any, last_val, torch.zeros_like(last_val))

    return {
        "train_mean": torch.zeros(bsz, n_query),
        "context_mean": ctx_mean,
        "last_value": last_val,
    }


def _evaluate_split(loader, data_module):
    preds = {name: [] for name in BASELINES}
    labels = []
    device_ids = []
    fallback_points = 0
    total_points = 0

    for batch in loader:
        target_reg = batch.get("target_reg")
        mask_reg = batch.get("mask_reg")
        if target_reg is None:
            continue
        target = target_reg.squeeze(-1) if target_reg.dim() == 3 else target_reg
        if mask_reg is None:
            mask_reg = torch.ones_like(target, dtype=torch.bool)

        baseline_out = _baseline_predictions(batch)
        valid_mask = mask_reg.bool()

        labels.append(target.masked_select(valid_mask))
        device_ids.append(batch["query_sensor"].masked_select(valid_mask))
        for name in BASELINES:
            preds[name].append(baseline_out[name].masked_select(valid_mask))

        # fallback bookkeeping (query device absent from context)
        ctx_mask = batch.get("context_mask")
        valid_ctx = (
            ~ctx_mask.bool() if ctx_mask is not None
            else torch.ones_like(batch["context_sensor"], dtype=torch.bool)
        )
        same = batch["context_sensor"].unsqueeze(1) == batch["query_sensor"].unsqueeze(-1)
        has_any = (same & valid_ctx.unsqueeze(1)).any(dim=-1)
        fallback_points += (~has_any & valid_mask).sum().item()
        total_points += valid_mask.sum().item()

    labels = torch.cat(labels).numpy()
    device_ids = torch.cat(device_ids).numpy()
    result = {
        "num_points": int(total_points),
        "fallback_points": int(fallback_points),
    }

    for name in BASELINES:
        p = torch.cat(preds[name]).numpy()
        err = p - labels
        pooled = float(np.sqrt(np.mean(err ** 2)))

        per_dev = {}
        for dev in np.unique(device_ids):
            sel = device_ids == dev
            per_dev[int(dev)] = float(np.sqrt(np.mean(err[sel] ** 2)))
        macro = float(np.mean(list(per_dev.values())))

        raw_p = data_module.inverse_transform_values(p.tolist(), device_ids.tolist())
        raw_l = data_module.inverse_transform_values(labels.tolist(), device_ids.tolist())
        raw_rmse = float(np.sqrt(np.mean((np.asarray(raw_p) - np.asarray(raw_l)) ** 2)))

        result[name] = {
            "pooled_normalized_rmse": pooled,
            "macro_normalized_rmse": macro,
            "raw_rmse": raw_rmse,
            "per_device_normalized_rmse": per_dev,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description="Run constant/naive baselines")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    cfg = prepare_runtime_paths(load_config(args.config))
    data_module = create_data_module(cfg)
    data_module.setup()

    id_to_name = {}
    if data_module.sensor_vocab:
        id_to_name = {idx: name for name, idx in data_module.sensor_vocab.items()}

    summary = {"config": str(args.config)}
    for split, loader in (
        ("val", data_module.val_dataloader()),
        ("test", data_module.test_dataloader()),
    ):
        print(f"Evaluating split: {split}")
        res = _evaluate_split(loader, data_module)
        for name in BASELINES:
            res[name]["per_device_normalized_rmse"] = {
                id_to_name.get(k, str(k)): v
                for k, v in res[name]["per_device_normalized_rmse"].items()
            }
        summary[split] = res
        for name in BASELINES:
            m = res[name]
            print(
                f"  {name:<12} pooled_nrmse={m['pooled_normalized_rmse']:.6f} "
                f"macro_nrmse={m['macro_normalized_rmse']:.6f} raw_rmse={m['raw_rmse']:.4f}"
            )
        print(
            f"  points={res['num_points']} fallback(no device in ctx)={res['fallback_points']}"
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
