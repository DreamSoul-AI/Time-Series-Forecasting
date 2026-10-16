"""从已训练 checkpoint 计算 per-device 归一化 RMSE（macro 口径）。

主指标 pooled nRMSE 按点数加权，高频设备主导；macro 按设备等权。
last-value 基线在两个口径下排序相反（见 EXPERIMENT_LOG §四·E），
故模型侧也需 macro 才能完成对照。

用法：
  python src/eval_macro_nrmse.py --config configs/xxx.yml \
      --checkpoint output/.../best_model.pt --output output/xxx_macro.json
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train import (  # noqa: E402
    collect_split_predictions,
    create_data_module,
    create_model,
    load_config,
    prepare_runtime_paths,
)


def main():
    parser = argparse.ArgumentParser(description="Per-device macro nRMSE from a checkpoint")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    cfg = prepare_runtime_paths(load_config(args.config))
    data_module = create_data_module(cfg)
    data_module.setup()

    # 训练时 num_sensors / semantic_device_names 由数据推导覆盖配置（train.py main()），
    # 单独评估必须复刻，否则 device_embedding 形状对不上 checkpoint。
    if data_module.sensor_vocab is not None:
        cfg.setdefault("model", {})["num_sensors"] = len(data_module.sensor_vocab)
        cfg["model"]["semantic_device_names"] = [
            name for name, _ in sorted(data_module.sensor_vocab.items(), key=lambda kv: kv[1])
        ]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(cfg, device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"loaded checkpoint @ epoch {ckpt.get('epoch')} val_rmse={ckpt.get('val_rmse'):.6f}")

    id_to_name = {}
    if data_module.sensor_vocab:
        id_to_name = {idx: name for name, idx in data_module.sensor_vocab.items()}

    summary = {"config": args.config, "checkpoint": args.checkpoint}
    for split, loader in (
        ("val", data_module.val_dataloader()),
        ("test", data_module.test_dataloader()),
    ):
        preds, labels, metadata = collect_split_predictions(model, loader, device)
        preds = np.asarray(preds, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.float64)
        devices = np.asarray(metadata["device_ids"], dtype=np.int64)

        err = preds - labels
        pooled = float(np.sqrt(np.mean(err ** 2)))
        per_device = {}
        per_device_n = {}
        for dev in np.unique(devices):
            sel = devices == dev
            name = id_to_name.get(int(dev), str(int(dev)))
            per_device[name] = float(np.sqrt(np.mean(err[sel] ** 2)))
            per_device_n[name] = int(sel.sum())
        macro = float(np.mean(list(per_device.values())))

        summary[split] = {
            "pooled_normalized_rmse": pooled,
            "macro_normalized_rmse": macro,
            "num_points": int(labels.size),
            "per_device_normalized_rmse": per_device,
            # 点数：多房屋联合训练时按房屋子集重算 pooled 需要它
            "per_device_num_points": per_device_n,
        }
        print(
            f"{split}: pooled={pooled:.6f} macro={macro:.6f} n={labels.size}"
        )

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
