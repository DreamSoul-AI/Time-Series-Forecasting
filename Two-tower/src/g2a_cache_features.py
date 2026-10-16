"""G2a 第一步：缓存逐点预测 + 校正器特征（基座冻结，不训练）。

对每个有效 query 点，除 pred / target / last_value / device_id / has_last 外，
再缓存一组推断时可得的因果特征（全部由 context 与 query 元数据算出，不看未来）：

  ctx_std          该设备在 context 内有效读数的标准差（归一化空间，波动性）
  n_dev_events     该设备在 context 内的有效事件数
  last_minus_mean  last_value 与该设备 context 均值之差（last 是否离群，均值回归信号）
  time_since_last  query 时刻距该设备最后一次读数的秒数
  horizon          query_time - anchor_time（秒）
  tod_sin/tod_cos  一天内时刻的正余弦（query_time mod 86400）

用法：
  python src/g2a_cache_features.py --config configs/xxx.yml \
      --checkpoint output/.../best_model.pt --splits val,test --out-prefix output/.../g2a_xxx
输出：{out-prefix}_{split}.npz
"""

import argparse
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train import (  # noqa: E402
    create_data_module,
    create_model,
    load_config,
    prepare_runtime_paths,
)


def collect(model, loader, device):
    model.eval()
    acc = {k: [] for k in (
        "pred", "target", "last_value", "device_id", "has_last",
        "ctx_std", "n_dev_events", "last_minus_mean", "time_since_last",
        "horizon", "tod_sin", "tod_cos", "query_time",
    )}
    t0 = time.time()
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if batch.get("target_reg") is None:
                continue
            g = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

            target = g["target_reg"]
            target = target.squeeze(-1) if target.dim() == 3 else target
            mask = g.get("mask_reg")
            vm = mask.bool() if mask is not None else torch.ones_like(target, dtype=torch.bool)

            ctx_sensor = g["context_sensor"]
            ctx_value = g["context_value"]
            ctx_value = ctx_value.squeeze(-1) if ctx_value.dim() == 3 else ctx_value
            ctx_time = g["context_time"]
            ctx_time = ctx_time.squeeze(-1) if ctx_time.dim() == 3 else ctx_time
            ctx_mask = g.get("context_mask")
            valid_ctx = ~ctx_mask.bool() if ctx_mask is not None else torch.ones_like(ctx_sensor, dtype=torch.bool)
            q_sensor = g["query_sensor"]
            q_time = g["query_time"].to(torch.float64)
            anchor = g["anchor_time"].to(torch.float64)

            same = ctx_sensor.unsqueeze(1) == q_sensor.unsqueeze(-1)          # [B,Nq,L]
            usable = same & valid_ctx.unsqueeze(1)
            uf = usable.float()
            cnt = uf.sum(-1)                                                   # [B,Nq]
            has_any = cnt > 0
            cnt_c = cnt.clamp(min=1.0)

            val_exp = ctx_value.unsqueeze(1)
            mean = (val_exp * uf).sum(-1) / cnt_c
            var = (((val_exp - mean.unsqueeze(-1)) ** 2) * uf).sum(-1) / cnt_c
            ctx_std = var.clamp(min=0).sqrt()

            t_exp = ctx_time.unsqueeze(1).to(torch.float64)
            neg_inf = torch.finfo(torch.float64).min
            masked_t = torch.where(usable, t_exp, torch.full_like(t_exp, neg_inf))
            last_idx = masked_t.argmax(dim=-1)                                 # [B,Nq]
            last_val = torch.gather(val_exp.expand(-1, q_sensor.shape[1], -1), 2, last_idx.unsqueeze(-1)).squeeze(-1)
            last_val = torch.where(has_any, last_val, torch.zeros_like(last_val))
            last_t = torch.gather(masked_t, 2, last_idx.unsqueeze(-1)).squeeze(-1)
            time_since = torch.where(has_any, q_time - last_t, torch.zeros_like(q_time))

            horizon = q_time - anchor.unsqueeze(1)
            tod = torch.remainder(q_time, 86400.0) / 86400.0 * (2 * math.pi)

            pred = model(g)["prediction"]
            pred = pred.squeeze(-1) if pred.dim() == 3 else pred

            rows = {
                "pred": pred.detach(), "target": target, "last_value": last_val,
                "device_id": q_sensor, "has_last": has_any,
                "ctx_std": ctx_std, "n_dev_events": cnt,
                "last_minus_mean": last_val - mean, "time_since_last": time_since,
                "horizon": horizon, "tod_sin": tod.sin(), "tod_cos": tod.cos(),
                "query_time": q_time,  # 绝对时间戳（秒），案例可视化叠加预测用
            }
            for k, v in rows.items():
                acc[k].append(v.masked_select(vm).cpu())
            if (i + 1) % 200 == 0:
                print(f"  batch {i + 1}, {time.time() - t0:.0f}s", flush=True)

    out = {}
    for k, v in acc.items():
        cat = torch.cat(v)
        if k == "device_id":
            out[k] = cat.numpy().astype(np.int64)
        elif k == "has_last":
            out[k] = cat.numpy().astype(bool)
        elif k == "query_time":
            out[k] = cat.numpy().astype(np.float64)
        else:
            out[k] = cat.numpy().astype(np.float32)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--splits", default="val")
    parser.add_argument("--out-prefix", required=True)
    args = parser.parse_args()

    cfg = prepare_runtime_paths(load_config(args.config))
    data_module = create_data_module(cfg)
    data_module.setup()
    if data_module.sensor_vocab is not None:
        cfg.setdefault("model", {})["num_sensors"] = len(data_module.sensor_vocab)
        cfg["model"]["semantic_device_names"] = [
            n for n, _ in sorted(data_module.sensor_vocab.items(), key=lambda kv: kv[1])
        ]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(cfg, device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"loaded checkpoint @ epoch {ckpt.get('epoch')}")

    loaders = {"val": data_module.val_dataloader, "test": data_module.test_dataloader}
    id_to_name = {idx: name for name, idx in (data_module.sensor_vocab or {}).items()}
    for split in args.splits.split(","):
        print(f"== split: {split}")
        out = collect(model, loaders[split](), device)
        out["device_name"] = np.asarray([id_to_name.get(int(i), str(int(i))) for i in out["device_id"]])
        path = f"{args.out_prefix}_{split}.npz"
        np.savez_compressed(path, **out)
        print(f"saved {path} (n={out['pred'].size})")


if __name__ == "__main__":
    main()
