#!/usr/bin/env python3
"""Evaluate one M2M checkpoint on the repository's O2O test protocol."""

from __future__ import annotations

import argparse
import json
import math
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from casas.data_module import build_event_query_collate_fn
from casas.dataset import CasasDataset, casas_collate_fn
from train import (
    create_model,
    create_query_config,
    load_config,
    prepare_runtime_paths,
    set_random_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained M2M MAHV model on per-device O2O test inputs"
    )
    parser.add_argument("--config", required=True, help="Original M2M training config")
    parser.add_argument("--checkpoint", required=True, help="M2M best_model.pt")
    parser.add_argument(
        "--length-stats",
        required=True,
        help="O2O length_stats.csv containing per-device query_max_len",
    )
    parser.add_argument("--house", default="hh101")
    parser.add_argument("--out", required=True, help="Output JSON path")
    return parser.parse_args()


def _value_stats(
    train_df: pd.DataFrame,
) -> tuple[float, float, dict[str, tuple[float, float]]]:
    values = pd.to_numeric(train_df["d_value"], errors="coerce").fillna(0.0).to_numpy(np.float32)
    mean = float(values.mean()) if values.size else 0.0
    std = float(values.std()) if values.size else 1.0
    if not np.isfinite(std) or std < 1e-8:
        std = 1.0

    by_sensor: dict[str, tuple[float, float]] = {}
    clean = train_df[["d_name", "d_value"]].copy()
    clean["d_value"] = pd.to_numeric(clean["d_value"], errors="coerce").fillna(0.0)
    for sensor, group in clean.groupby("d_name"):
        sensor_values = group["d_value"].to_numpy(np.float32)
        sensor_mean = float(sensor_values.mean())
        sensor_std = float(sensor_values.std())
        if not np.isfinite(sensor_std) or sensor_std < 1e-8:
            sensor_std = 1.0
        by_sensor[str(sensor)] = (sensor_mean, sensor_std)
    return mean, std, by_sensor


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)


def main() -> dict:
    args = parse_args()
    config_path = Path(args.config).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    output_path = Path(args.out).resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    cfg = prepare_runtime_paths(load_config(str(config_path)))
    seed = int(cfg.get("control", {}).get("seed", 0))
    set_random_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset_cfg = cfg["dataset"]
    data_dir = Path(dataset_cfg["data_dir"])
    train_df = pd.read_csv(data_dir / dataset_cfg["train_csv"])
    test_df = pd.read_csv(data_dir / dataset_cfg["test_csv"])
    sensor_vocab = {
        name: index
        for index, name in enumerate(sorted(train_df["d_name"].astype(str).unique()))
    }
    value_mean, value_std, value_stats_by_sensor = _value_stats(train_df)

    length_stats = pd.read_csv(args.length_stats)
    house_stats = length_stats[length_stats["house"].astype(str) == str(args.house)].copy()
    if house_stats.empty:
        raise ValueError(f"No O2O length rows for house={args.house!r}")
    house_stats = house_stats.sort_values("target_sensor")
    selected_sensors = [str(sensor) for sensor in house_stats["target_sensor"].tolist()]
    if selected_sensors != sorted(sensor_vocab):
        raise ValueError(
            "O2O length sensors do not match the M2M training vocabulary: "
            f"stats={selected_sensors}, vocab={sorted(sensor_vocab)}"
        )

    cfg.setdefault("model", {})["num_sensors"] = len(sensor_vocab)
    model = create_model(cfg, device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    fixed_context_len = int(cfg["model"]["context_max_len"])
    fixed_query_len = int(cfg["model"]["pred_len"])
    batch_size = int(dataset_cfg.get("batch_size", 64))
    num_workers = int(dataset_cfg.get("num_workers", 4))
    pin_memory = bool(dataset_cfg.get("pin_memory", True))
    result = {
        "status": "running",
        "protocol": "m2m_checkpoint_on_o2o_inputs",
        "config": str(config_path),
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "house": str(args.house),
        "seed": seed,
        "device": str(device),
        "fixed_model_context_len": fixed_context_len,
        "fixed_model_query_len": fixed_query_len,
        "selected_sensors": selected_sensors,
        "per_device": {},
    }
    _write_json(output_path, result)

    total_norm_sse = 0.0
    total_norm_sae = 0.0
    total_original_sse = 0.0
    total_original_sae = 0.0
    total_points = 0
    start_time = time.time()

    for _, stats_row in house_stats.iterrows():
        sensor = str(stats_row["target_sensor"])
        observed_query_max_len = int(stats_row["query_max_len"])
        eval_cfg = deepcopy(cfg)
        eval_cfg["task"] = {
            "mode": "o2o",
            "target_sensor": sensor,
            "selected_sensors": selected_sensors,
        }
        eval_cfg["query_config"] = dict(eval_cfg["query_config"])
        eval_cfg["query_config"].update(
            {
                "context_max_len": fixed_context_len,
                "context_per_device_cap": None,
                "query_max_len": fixed_query_len,
                "query_per_device_cap": None,
                "query_mode": "first",
            }
        )
        query_cfg = create_query_config(eval_cfg)
        dataset = CasasDataset(
            test_df,
            query_cfg,
            split="test",
            sensor_vocab=sensor_vocab,
            value_mean=value_mean,
            value_std=value_std,
            value_stats_by_sensor=value_stats_by_sensor,
        )
        collate_fn = build_event_query_collate_fn(
            casas_collate_fn,
            fixed_context_len,
            fixed_query_len,
        )
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
            collate_fn=collate_fn,
        )

        norm_sse = 0.0
        norm_sae = 0.0
        point_count = 0
        sensor_start = time.time()
        with torch.inference_mode():
            for batch in loader:
                for key, value in batch.items():
                    if isinstance(value, torch.Tensor):
                        batch[key] = value.to(device)
                prediction = model(batch)["prediction"]
                target = batch["target_reg"]
                mask = batch["mask_reg"].bool().unsqueeze(-1).expand_as(prediction)
                if not mask.any():
                    continue
                error = prediction.masked_select(mask) - target.masked_select(mask)
                error64 = error.to(dtype=torch.float64)
                norm_sse += float(error64.square().sum().item())
                norm_sae += float(error64.abs().sum().item())
                point_count += int(error64.numel())

        sensor_std = float(value_stats_by_sensor[sensor][1])
        original_sse = norm_sse * sensor_std * sensor_std
        original_sae = norm_sae * sensor_std
        metrics = {
            "num_samples": len(dataset),
            "num_points": point_count,
            "observed_query_max_len": observed_query_max_len,
            "fixed_model_query_len": fixed_query_len,
            "normalized_rmse": math.sqrt(norm_sse / point_count),
            "normalized_mae": norm_sae / point_count,
            "original_rmse": math.sqrt(original_sse / point_count),
            "original_mae": original_sae / point_count,
            "elapsed_sec": time.time() - sensor_start,
        }
        result["per_device"][sensor] = metrics
        total_norm_sse += norm_sse
        total_norm_sae += norm_sae
        total_original_sse += original_sse
        total_original_sae += original_sae
        total_points += point_count
        result["completed_sensors"] = len(result["per_device"])
        result["elapsed_sec"] = time.time() - start_time
        _write_json(output_path, result)
        print(
            f"{sensor}: norm RMSE={metrics['normalized_rmse']:.6f}, "
            f"norm MAE={metrics['normalized_mae']:.6f}, points={point_count}",
            flush=True,
        )

    result["status"] = "completed"
    result["overall"] = {
        "num_points": total_points,
        "pooled_normalized_rmse": math.sqrt(total_norm_sse / total_points),
        "pooled_normalized_mae": total_norm_sae / total_points,
        "pooled_original_rmse": math.sqrt(total_original_sse / total_points),
        "pooled_original_mae": total_original_sae / total_points,
    }
    result["elapsed_sec"] = time.time() - start_time
    _write_json(output_path, result)
    print(json.dumps(result["overall"], indent=2), flush=True)
    return result


if __name__ == "__main__":
    main()
