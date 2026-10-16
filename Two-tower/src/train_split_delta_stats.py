"""统计 train split（11 个训练 query 设备）的 delta 分布——MSE 训练时实际看到的类型构成。

delta = |target - last_value|（σ 单位），实现与 eval_change_only.py 一致，不跑模型前向。

用法：python src/train_split_delta_stats.py
"""

import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run_constant_baselines import _baseline_predictions  # noqa: E402
from train import create_data_module, load_config, prepare_runtime_paths  # noqa: E402

CONFIG = "configs/hh101_g1_semantic_heldout.yml"
BIN_EDGES = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, float("inf"))
OUT = "output/exp_g1_heldout_20260826/change_only/train_split_delta_stats.json"


def main():
    cfg = prepare_runtime_paths(load_config(CONFIG))
    data_module = create_data_module(cfg)
    data_module.setup()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loader = data_module.train_dataloader()
    targets, lvs, devs, hass = [], [], [], []
    t0 = time.time()
    for i, batch in enumerate(loader):
        if batch.get("target_reg") is None:
            continue
        gbatch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        target = gbatch["target_reg"]
        target = target.squeeze(-1) if target.dim() == 3 else target
        mask = gbatch.get("mask_reg")
        vm = mask.bool() if mask is not None else torch.ones_like(target, dtype=torch.bool)
        lv = _baseline_predictions(gbatch)["last_value"]
        ctx_mask = gbatch.get("context_mask")
        valid_ctx = ~ctx_mask.bool() if ctx_mask is not None else torch.ones_like(gbatch["context_sensor"], dtype=torch.bool)
        same = gbatch["context_sensor"].unsqueeze(1) == gbatch["query_sensor"].unsqueeze(-1)
        has_any = (same & valid_ctx.unsqueeze(1)).any(dim=-1)

        targets.append(target.masked_select(vm).cpu())
        lvs.append(lv.masked_select(vm).cpu())
        devs.append(gbatch["query_sensor"].masked_select(vm).cpu())
        hass.append(has_any.masked_select(vm).cpu())
        if (i + 1) % 200 == 0:
            print(f"  batch {i + 1}, {time.time() - t0:.0f}s", flush=True)

    y = torch.cat(targets).numpy().astype(np.float64)
    lv = torch.cat(lvs).numpy().astype(np.float64)
    dev = torch.cat(devs).numpy().astype(np.int64)
    has = torch.cat(hass).numpy().astype(bool)
    delta = np.abs(y - lv)

    id_to_name = {idx: name for name, idx in data_module.sensor_vocab.items()}
    n_has = int(has.sum())
    result = {"num_points_total": int(y.size), "num_fallback": int((~has).sum()), "bins": []}
    sq_lv = (lv - y) ** 2
    tot = sq_lv[has].sum()

    print(f"\ntrain split: {y.size} 点（fallback {int((~has).sum())}），query 设备 {len(np.unique(dev))} 台")
    print(f"{'bin':<16}{'n':>10}{'share':>8}{'lastvalue误差质量':>14}")
    sels = [("delta=0", has & (delta == 0))]
    for lo, hi in zip(BIN_EDGES[:-1], BIN_EDGES[1:]):
        label = f"({lo}, {hi}]" if np.isfinite(hi) else f"> {lo}"
        sels.append((label, has & (delta > lo) & (delta <= hi)))
    for label, m in sels:
        row = {"bin": label, "n": int(m.sum()), "share": float(m.sum() / n_has),
               "lastvalue_sqerr_mass": float(sq_lv[m].sum() / tot)}
        result["bins"].append(row)
        print(f"{label:<16}{row['n']:>10}{row['share']:>8.1%}{row['lastvalue_sqerr_mass']:>14.1%}")

    result["per_device_unchanged_share"] = {
        id_to_name[int(i)]: float((has & (dev == i) & (delta == 0)).sum() / (has & (dev == i)).sum())
        for i in np.unique(dev)
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"Saved: {OUT}")


if __name__ == "__main__":
    main()
