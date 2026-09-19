"""交叉测试 eval-only 脚本。

加载任一已训 checkpoint + 其原始配置，按指定的测试口径
（context_sensors / query_sensors）在 test 集前向，输出 per-device RMSE/MAE。
不重训，仅推理。用于把 Hyper(E3a) 降级到单→单/多→单口径，
与 Single-Tower / E2 基线在同一口径下逐设备比较。

复用 train.py 的：load_config / prepare_runtime_paths / create_data_module /
create_model / collect_split_predictions。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train import (  # noqa: E402
    load_config,
    prepare_runtime_paths,
    create_data_module,
    create_model,
    collect_split_predictions,
    PROJECT_ROOT,
)


def _parse_sensor_list(value):
    """'all'/'null'/'' -> None（不过滤）；'LS003,LS004' -> ['LS003','LS004']。"""
    if value is None:
        return None
    v = str(value).strip()
    if v == "" or v.lower() in {"all", "null", "none"}:
        return None
    return [s.strip() for s in v.split(",") if s.strip()]


def parse_args():
    p = argparse.ArgumentParser(description="交叉测试 eval-only：按指定口径在 test 集评估已训模型")
    p.add_argument("--config", required=True, help="该 run 的原始 yml（提供数据路径/窗口/模型结构）")
    p.add_argument("--checkpoint", default=None,
                   help="best_model.pt 路径；缺省则用 config 的 checkpoint.dir/checkpoints/best_model.pt")
    p.add_argument("--context-sensors", default=None,
                   help="context 设备过滤：'all'/'null' 表示全部；或逗号分隔列表")
    p.add_argument("--query-sensors", default=None,
                   help="query(预测) 设备过滤：'all'/'null' 表示全部；或逗号分隔列表")
    p.add_argument("--out", required=True, help="结果 JSON 输出路径")
    p.add_argument("--tag", default="", help="可选标签，写入结果 JSON 便于汇总")
    p.add_argument("--split", default="test", choices=["test", "val"], help="评估的数据划分")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config_path = args.config
    if not os.path.isabs(config_path):
        config_path = str((PROJECT_ROOT / config_path).resolve())
    cfg = prepare_runtime_paths(load_config(config_path))

    # 覆盖测试口径（仅改 query_config 的设备过滤，窗口/归一化保持与训练一致）。
    qc = dict(cfg.get("query_config", {}))
    ctx = _parse_sensor_list(args.context_sensors)
    qry = _parse_sensor_list(args.query_sensors)
    qc["context_sensors"] = ctx
    qc["query_sensors"] = qry
    cfg["query_config"] = qc

    # 定位 checkpoint
    ckpt_path = args.checkpoint
    if ckpt_path is None:
        ckpt_dir = cfg.get("checkpoint", {}).get("dir")
        if ckpt_dir is None:
            raise ValueError("未提供 --checkpoint 且 config 无 checkpoint.dir")
        ckpt_path = str(Path(ckpt_dir) / "checkpoints" / "best_model.pt")
    if not os.path.isabs(ckpt_path):
        ckpt_path = str((PROJECT_ROOT / ckpt_path).resolve())
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"checkpoint 不存在: {ckpt_path}")

    print(f"[crosstest] config={config_path}")
    print(f"[crosstest] checkpoint={ckpt_path}")
    print(f"[crosstest] context_sensors={ctx if ctx else 'ALL'} | query_sensors={qry if qry else 'ALL'}")

    # 数据管线（归一化统计从同一 train CSV 重算，与训练一致）
    data_module = create_data_module(cfg)
    data_module.setup()

    # 与 train.py 一致：用实际 vocab 大小覆盖 num_sensors（vocab 从 train CSV 建，
    # 不受 context/query 过滤影响，恒为全设备数），否则 device_embedding 尺寸不匹配。
    if data_module.sensor_vocab is not None:
        cfg.setdefault("model", {})["num_sensors"] = len(data_module.sensor_vocab)

    if args.split == "test":
        loader = data_module.test_dataloader()
    else:
        loader = data_module.val_dataloader()

    # 模型 + 权重
    model = create_model(cfg, device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state["model_state_dict"])

    # 前向
    predictions, labels, metadata = collect_split_predictions(model, loader, device)
    if not predictions:
        raise RuntimeError("空预测：该口径下 test 集没有有效样本，检查 query_sensors 是否存在于数据。")

    device_ids = metadata.get("device_ids")
    preds = data_module.inverse_transform_values(predictions, device_ids)
    labs = data_module.inverse_transform_values(labels, device_ids)
    preds = np.asarray(preds, dtype=np.float64)
    labs = np.asarray(labs, dtype=np.float64)

    diff = preds - labs
    overall = {
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "mae": float(np.mean(np.abs(diff))),
        "num_points": int(diff.size),
    }

    per_device = {}
    id_to_name = {}
    if data_module.sensor_vocab:
        id_to_name = {idx: name for name, idx in data_module.sensor_vocab.items()}
    if device_ids is not None:
        sids = np.asarray(device_ids, dtype=np.int64)
        for sid in np.unique(sids):
            m = sids == sid
            if not m.any():
                continue
            d = preds[m] - labs[m]
            name = id_to_name.get(int(sid), str(int(sid)))
            per_device[name] = {
                "rmse": float(np.sqrt(np.mean(d ** 2))),
                "mae": float(np.mean(np.abs(d))),
                "num_points": int(m.sum()),
            }

    result = {
        "tag": args.tag,
        "config": config_path,
        "checkpoint": ckpt_path,
        "split": args.split,
        "context_sensors": ctx,
        "query_sensors": qry,
        "overall": overall,
        "per_device": per_device,
    }

    out_path = args.out
    if not os.path.isabs(out_path):
        out_path = str((PROJECT_ROOT / out_path).resolve())
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"[crosstest] overall RMSE={overall['rmse']:.4f} MAE={overall['mae']:.4f} "
          f"points={overall['num_points']} | per-device={len(per_device)}")
    print(f"[crosstest] 写出 -> {out_path}")


if __name__ == "__main__":
    main()
