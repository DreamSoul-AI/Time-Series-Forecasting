"""Change-only 评估：只统计「未来值相对 context 最后读数发生变化」的 query 点。

动机（导师 8/28）：任务预测未来 30 分钟灯光读数，短时间内多数读数不变，
last-value 在不变点上误差恒为 0，把整体指标拉低。要看模型是否学到了东西，
必须把不变点排除，专看变化点上的对照。

对每个有效 query 点，取该设备在 context 内最后一次读数 last_value（归一化空间，
与 run_constant_baselines.py 完全同一实现），定义 delta = |target - last_value|。
按 delta 分档（0 / >0.1σ / >0.25σ / >0.5σ / >1σ，σ 为该设备训练集标准差），
分别报告模型与 last-value 的 pooled / macro nRMSE。

context 中没有该设备读数的点（fallback，占比 ~1%）没有 last_value，
单独计数并从所有分档中排除。

逐点数组（pred / target / last_value / device / has_last）会存成 npz，
后续换阈值分析无需重跑前向。

用法：
  python src/eval_change_only.py --config configs/hh101_g1_semantic_heldout.yml \
      --checkpoint output/.../best_model.pt --output output/.../change_only.json
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run_constant_baselines import _baseline_predictions  # noqa: E402
from train import (  # noqa: E402
    create_data_module,
    create_model,
    load_config,
    prepare_runtime_paths,
)

THRESHOLDS = (0.0, 0.1, 0.25, 0.5, 1.0)


def collect(model, loader, device, max_batches=None):
    """单遍前向，返回逐点 numpy 数组：pred, target, last_value, device_id, has_last。"""
    model.eval()
    preds, targets, last_vals, dev_ids, has_lasts = [], [], [], [], []
    t0 = time.time()
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            if batch.get("target_reg") is None:
                continue
            gbatch = {
                k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                for k, v in batch.items()
            }
            target = gbatch["target_reg"]
            target = target.squeeze(-1) if target.dim() == 3 else target
            mask = gbatch.get("mask_reg")
            vm = mask.bool() if mask is not None else torch.ones_like(target, dtype=torch.bool)

            # last-value 与 fallback 标记在 GPU 上算（实现与 run_constant_baselines 一致）
            lv = _baseline_predictions(gbatch)["last_value"]
            ctx_mask = gbatch.get("context_mask")
            valid_ctx = (
                ~ctx_mask.bool()
                if ctx_mask is not None
                else torch.ones_like(gbatch["context_sensor"], dtype=torch.bool)
            )
            same = gbatch["context_sensor"].unsqueeze(1) == gbatch["query_sensor"].unsqueeze(-1)
            has_any = (same & valid_ctx.unsqueeze(1)).any(dim=-1)

            pred = model(gbatch)["prediction"]
            pred = pred.squeeze(-1) if pred.dim() == 3 else pred

            preds.append(pred.detach().masked_select(vm).cpu())
            targets.append(target.masked_select(vm).cpu())
            last_vals.append(lv.masked_select(vm).cpu())
            dev_ids.append(gbatch["query_sensor"].masked_select(vm).cpu())
            has_lasts.append(has_any.masked_select(vm).cpu())
            if (i + 1) % 20 == 0:
                print(f"  batch {i + 1}, {time.time() - t0:.1f}s elapsed", flush=True)

    return (
        torch.cat(preds).numpy().astype(np.float64),
        torch.cat(targets).numpy().astype(np.float64),
        torch.cat(last_vals).numpy().astype(np.float64),
        torch.cat(dev_ids).numpy().astype(np.int64),
        torch.cat(has_lasts).numpy().astype(bool),
    )


def subset_metrics(pred, target, lv, dev, sel, id_to_name):
    """在布尔子集 sel 上算模型与 last-value 的 pooled/macro nRMSE。"""
    out = {"num_points": int(sel.sum())}
    if not sel.any():
        return out
    for name, p in (("model", pred), ("last_value", lv)):
        err = p[sel] - target[sel]
        pooled = float(np.sqrt(np.mean(err ** 2)))
        per_dev = {}
        for d in np.unique(dev[sel]):
            m = sel & (dev == d)
            per_dev[id_to_name.get(int(d), str(int(d)))] = {
                "nrmse": float(np.sqrt(np.mean((p[m] - target[m]) ** 2))),
                "n": int(m.sum()),
            }
        macro = float(np.mean([v["nrmse"] for v in per_dev.values()]))
        out[name] = {
            "pooled_nrmse": pooled,
            "macro_nrmse": macro,
            "per_device": per_dev,
        }
    return out


def analyze(pred, target, lv, dev, has_last, id_to_name):
    delta = np.abs(target - lv)
    n_total = pred.size
    result = {
        "num_points_total": int(n_total),
        "num_fallback_no_last_value": int((~has_last).sum()),
        "subsets": {},
    }
    subsets = [("all", np.ones(n_total, dtype=bool))]
    subsets.append(("unchanged_delta_eq_0", has_last & (delta == 0)))
    for thr in THRESHOLDS:
        subsets.append((f"changed_delta_gt_{thr}", has_last & (delta > thr)))
    for name, sel in subsets:
        m = subset_metrics(pred, target, lv, dev, sel, id_to_name)
        m["share_of_total"] = round(float(sel.sum()) / n_total, 6)
        result["subsets"][name] = m
    return result


def main():
    parser = argparse.ArgumentParser(description="Change-only nRMSE from a checkpoint")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-batches", type=int, default=None, help="仅测速用")
    parser.add_argument("--splits", default="val,test")
    args = parser.parse_args()

    cfg = prepare_runtime_paths(load_config(args.config))
    data_module = create_data_module(cfg)
    data_module.setup()

    if data_module.sensor_vocab is not None:
        cfg.setdefault("model", {})["num_sensors"] = len(data_module.sensor_vocab)
        cfg["model"]["semantic_device_names"] = [
            name for name, _ in sorted(data_module.sensor_vocab.items(), key=lambda kv: kv[1])
        ]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    model = create_model(cfg, device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"loaded checkpoint @ epoch {ckpt.get('epoch')} val_rmse={ckpt.get('val_rmse'):.6f}")

    id_to_name = {}
    if data_module.sensor_vocab:
        id_to_name = {idx: name for name, idx in data_module.sensor_vocab.items()}

    loaders = {"val": data_module.val_dataloader, "test": data_module.test_dataloader}
    summary = {"config": args.config, "checkpoint": args.checkpoint, "thresholds": THRESHOLDS}
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for split in args.splits.split(","):
        print(f"== split: {split}")
        arrays = collect(model, loaders[split](), device, max_batches=args.max_batches)
        pred, target, lv, dev, has_last = arrays
        npz_path = out_path.with_suffix("") .as_posix() + f"_{split}_points.npz"
        np.savez_compressed(
            npz_path, pred=pred, target=target, last_value=lv,
            device_id=dev, has_last=has_last,
        )
        print(f"  saved per-point arrays: {npz_path} (n={pred.size})")
        summary[split] = analyze(pred, target, lv, dev, has_last, id_to_name)
        for name, m in summary[split]["subsets"].items():
            if "model" not in m:
                continue
            print(
                f"  {name:<24} n={m['num_points']:>8} ({m['share_of_total']:.1%})  "
                f"model macro={m['model']['macro_nrmse']:.4f} pooled={m['model']['pooled_nrmse']:.4f}  "
                f"last_value macro={m['last_value']['macro_nrmse']:.4f} pooled={m['last_value']['pooled_nrmse']:.4f}"
            )

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
