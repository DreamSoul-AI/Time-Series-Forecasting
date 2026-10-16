#!/usr/bin/env python3
"""Evaluate an ensemble of per-device O2O checkpoints on M2M context."""

from __future__ import annotations

import argparse
import json
import math
import time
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
        description="Route M2M target devices to independently trained O2O checkpoints"
    )
    parser.add_argument("--experiment-dir", required=True)
    parser.add_argument(
        "--run-glob",
        default="hh101_time_MAHV_o2o_LS*_nocap_fp_leftpad_seed2",
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--expected-points", type=int, default=0)
    parser.add_argument("--reference-m2m-context-len", type=int, default=0)
    parser.add_argument("--limit-sensors", type=int, default=0)
    return parser.parse_args()


def value_stats(
    train_df: pd.DataFrame,
) -> tuple[float, float, dict[str, tuple[float, float]]]:
    values = (
        pd.to_numeric(train_df["d_value"], errors="coerce")
        .fillna(0.0)
        .to_numpy(np.float32)
    )
    mean = float(values.mean()) if values.size else 0.0
    std = float(values.std()) if values.size else 1.0
    if not np.isfinite(std) or std < 1e-8:
        std = 1.0

    per_sensor = {}
    clean = train_df[["d_name", "d_value"]].copy()
    clean["d_value"] = pd.to_numeric(
        clean["d_value"], errors="coerce"
    ).fillna(0.0)
    for sensor, group in clean.groupby("d_name"):
        sensor_values = group["d_value"].to_numpy(np.float32)
        sensor_mean = float(sensor_values.mean())
        sensor_std = float(sensor_values.std())
        if not np.isfinite(sensor_std) or sensor_std < 1e-8:
            sensor_std = 1.0
        per_sensor[str(sensor)] = (sensor_mean, sensor_std)
    return mean, std, per_sensor


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)


def aggregate(
    per_device: dict[str, dict],
    norm_sse: float,
    norm_sae: float,
    raw_sse: float,
    raw_sae: float,
    points: int,
) -> dict:
    rows = list(per_device.values())
    return {
        "devices": len(rows),
        "num_points": points,
        "pooled_normalized_rmse": math.sqrt(norm_sse / points),
        "pooled_normalized_mae": norm_sae / points,
        "macro_normalized_rmse": float(
            np.mean([row["normalized_rmse"] for row in rows])
        ),
        "macro_normalized_mae": float(
            np.mean([row["normalized_mae"] for row in rows])
        ),
        "pooled_original_rmse": math.sqrt(raw_sse / points),
        "pooled_original_mae": raw_sae / points,
    }


def main() -> dict:
    args = parse_args()
    experiment_dir = Path(args.experiment_dir).resolve()
    output_path = Path(args.out).resolve()
    run_dirs = sorted(
        path
        for path in experiment_dir.glob(args.run_glob)
        if (path / "training_summary.json").exists()
    )
    if args.limit_sensors > 0:
        run_dirs = run_dirs[: args.limit_sensors]
    if not run_dirs:
        raise RuntimeError(
            f"No completed runs matching {args.run_glob!r} in {experiment_dir}"
        )

    config_dir = experiment_dir / "configs"
    first_config_path = config_dir / f"{run_dirs[0].name}.yml"
    first_cfg = prepare_runtime_paths(load_config(str(first_config_path)))
    dataset_cfg = first_cfg["dataset"]
    data_dir = Path(dataset_cfg["data_dir"])
    train_df = pd.read_csv(data_dir / dataset_cfg["train_csv"])
    test_df = pd.read_csv(data_dir / dataset_cfg["test_csv"])
    sensor_vocab = {
        name: index
        for index, name in enumerate(sorted(train_df["d_name"].astype(str).unique()))
    }
    selected_sensors = sorted(sensor_vocab)
    value_mean, value_std, value_stats_by_sensor = value_stats(train_df)

    seed = int(first_cfg.get("control", {}).get("seed", 0))
    set_random_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = {
        "status": "running",
        "protocol": "o2o_checkpoint_ensemble_on_m2m_context",
        "experiment_dir": str(experiment_dir),
        "run_glob": args.run_glob,
        "seed": seed,
        "device": str(device),
        "selected_sensors": selected_sensors,
        "reference_m2m_context_len": args.reference_m2m_context_len,
        "context_policy": (
            "All selected M2M context devices are retained up to each O2O "
            "checkpoint's fixed context length; overflow keeps the latest events."
        ),
        "per_device": {},
    }
    write_json(output_path, result)

    total_norm_sse = 0.0
    total_norm_sae = 0.0
    total_raw_sse = 0.0
    total_raw_sae = 0.0
    total_points = 0
    start_time = time.time()

    for run_dir in run_dirs:
        config_path = config_dir / f"{run_dir.name}.yml"
        cfg = prepare_runtime_paths(load_config(str(config_path)))
        target_sensor = str(cfg["task"]["target_sensor"])
        if target_sensor in result["per_device"]:
            raise ValueError(f"Duplicate target sensor: {target_sensor}")
        if sorted(cfg["task"]["selected_sensors"]) != selected_sensors:
            raise ValueError(f"{run_dir.name}: selected sensor pool differs")
        if cfg["query_config"].get("context_per_device_cap") is not None:
            raise ValueError(f"{run_dir.name}: expected uncapped context")
        if cfg["query_config"].get("query_per_device_cap") is not None:
            raise ValueError(f"{run_dir.name}: expected uncapped query")

        fixed_context_len = int(cfg["model"]["context_max_len"])
        fixed_query_len = int(cfg["model"]["pred_len"])
        cfg["model"]["num_sensors"] = len(sensor_vocab)
        model = create_model(cfg, device)
        checkpoint_path = run_dir / "checkpoints/best_model.pt"
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        eval_cfg = dict(cfg)
        eval_cfg["task"] = {
            "mode": "m2o",
            "target_sensor": target_sensor,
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
        loader = DataLoader(
            dataset,
            batch_size=int(dataset_cfg.get("batch_size", 64)),
            shuffle=False,
            num_workers=int(dataset_cfg.get("num_workers", 4)),
            pin_memory=bool(dataset_cfg.get("pin_memory", True)),
            drop_last=False,
            collate_fn=build_event_query_collate_fn(
                casas_collate_fn,
                fixed_context_len,
                fixed_query_len,
            ),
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

        sensor_std = float(value_stats_by_sensor[target_sensor][1])
        raw_sse = norm_sse * sensor_std * sensor_std
        raw_sae = norm_sae * sensor_std
        metrics = {
            "run_name": run_dir.name,
            "checkpoint": str(checkpoint_path),
            "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
            "num_samples": len(dataset),
            "num_points": point_count,
            "fixed_context_len": fixed_context_len,
            "fixed_query_len": fixed_query_len,
            "normalized_rmse": math.sqrt(norm_sse / point_count),
            "normalized_mae": norm_sae / point_count,
            "original_rmse": math.sqrt(raw_sse / point_count),
            "original_mae": raw_sae / point_count,
            "elapsed_sec": time.time() - sensor_start,
        }
        result["per_device"][target_sensor] = metrics
        total_norm_sse += norm_sse
        total_norm_sae += norm_sae
        total_raw_sse += raw_sse
        total_raw_sae += raw_sae
        total_points += point_count
        result["completed_sensors"] = len(result["per_device"])
        result["elapsed_sec"] = time.time() - start_time
        write_json(output_path, result)
        print(
            f"{target_sensor}: norm RMSE={metrics['normalized_rmse']:.6f}, "
            f"norm MAE={metrics['normalized_mae']:.6f}, points={point_count}, "
            f"context_len={fixed_context_len}",
            flush=True,
        )

        del loader, dataset, model, checkpoint
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.expected_points and total_points != args.expected_points:
        raise AssertionError(
            f"Merged point count {total_points} != expected {args.expected_points}"
        )
    result["status"] = "completed"
    result["overall"] = aggregate(
        result["per_device"],
        total_norm_sse,
        total_norm_sae,
        total_raw_sse,
        total_raw_sae,
        total_points,
    )
    result["elapsed_sec"] = time.time() - start_time
    write_json(output_path, result)
    print(json.dumps(result["overall"], indent=2), flush=True)
    return result


if __name__ == "__main__":
    main()
