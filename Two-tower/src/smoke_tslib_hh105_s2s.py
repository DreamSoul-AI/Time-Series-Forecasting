"""Real-data smoke checks for hh105 TSLib single-device baselines."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from casas.data_module import (
    CasasDataConfig,
    CasasDataModule,
    build_single_device_collate_fn,
)
from casas.dataset import casas_collate_fn
from casas.tslib_adapter import TSLibAdapterConfig, TSLibForecastAdapter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = Path("/root/autodl-tmp/casas_hh_ls_20120720_20130725/splits")
DEFAULT_OUTPUT = Path("/root/autodl-tmp/tslib_hh105_s2s_20260710/smoke/ls019_smoke.json")
MODELS = ("DLinear", "TSMixer", "PatchTST", "TimesNet", "TimeMixer")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sensor", default="LS019")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--subset-size", type=int, default=128)
    parser.add_argument("--overfit-steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(name)


def create_data_module(data_dir: Path, sensor: str, batch_size: int) -> CasasDataModule:
    cfg = CasasDataConfig(
        data_dir=str(data_dir),
        train_csv="hh105_20120720_20130725_18LS_train.csv",
        val_csv="hh105_20120720_20130725_18LS_val.csv",
        test_csv="hh105_20120720_20130725_18LS_test.csv",
        batch_size=batch_size,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        dataset_mode="single_device_forecast",
        dataset_kwargs={
            "target_sensor": sensor,
            "hist_events": 32,
            "pred_events": 4,
            "context_max_len": 32,
            "include_aux_context": False,
        },
        normalize_values=True,
        value_normalization="per_device",
    )
    module = CasasDataModule(cfg, query_cfg=None)
    module.setup()
    return module


def move_batch(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def masked_mae(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    diff = torch.abs(prediction - target)
    return diff.masked_select(mask.unsqueeze(-1)).mean()


def evaluate_mae(model, loader, device: torch.device) -> float:
    model.eval()
    absolute_error = 0.0
    num_points = 0
    with torch.no_grad():
        for raw_batch in loader:
            batch = move_batch(raw_batch, device)
            prediction = model(batch)["prediction"]
            valid = batch["mask_reg"].unsqueeze(-1)
            diff = torch.abs(prediction - batch["target_reg"]).masked_select(valid)
            absolute_error += diff.sum().item()
            num_points += diff.numel()
    return absolute_error / max(num_points, 1)


def collect_last_metrics(data_module: CasasDataModule):
    predictions = []
    labels = []
    query_times = []
    for batch in data_module.test_dataloader():
        mask = batch["mask_reg"]
        last = batch["context_value"][:, -1:, :].expand(-1, batch["target_reg"].shape[1], -1)
        predictions.append(last.masked_select(mask.unsqueeze(-1)).numpy())
        labels.append(batch["target_reg"].masked_select(mask.unsqueeze(-1)).numpy())
        query_times.append(batch["query_time"].masked_select(mask).numpy())

    prediction = np.concatenate(predictions).astype(np.float32)
    label = np.concatenate(labels).astype(np.float32)
    times = np.concatenate(query_times).astype(np.float32)
    diff = prediction - label
    raw_prediction = data_module.inverse_transform_values(prediction)
    raw_label = data_module.inverse_transform_values(label)
    raw_diff = raw_prediction - raw_label
    digest = hashlib.sha256()
    digest.update(times.tobytes())
    digest.update(label.tobytes())
    return {
        "num_points": int(diff.size),
        "normalized_rmse": float(np.sqrt(np.mean(diff ** 2))),
        "normalized_mae": float(np.mean(np.abs(diff))),
        "raw_rmse": float(np.sqrt(np.mean(raw_diff ** 2))),
        "raw_mae": float(np.mean(np.abs(raw_diff))),
        "target_query_sha256": digest.hexdigest(),
    }


def adapter_config(model_name: str) -> TSLibAdapterConfig:
    return TSLibAdapterConfig(
        model_name=model_name,
        tslib_root=str(PROJECT_ROOT / "external" / "Time-Series-Library"),
        seq_len=32,
        pred_len=4,
        enc_in=1,
        d_model=64,
        d_ff=128,
        e_layers=2,
        n_heads=4,
        dropout=0.1,
        moving_avg=25,
        top_k=3,
        num_kernels=6,
        down_sampling_layers=3,
        down_sampling_window=2,
        patch_len=8,
        patch_stride=4,
    )


def full_test_shape_check(model, loader, device: torch.device, expected_points: int) -> int:
    model.eval()
    points = 0
    with torch.no_grad():
        for raw_batch in loader:
            batch = move_batch(raw_batch, device)
            prediction = model(batch)["prediction"]
            points += prediction.masked_select(batch["mask_reg"].unsqueeze(-1)).numel()
    if points != expected_points:
        raise AssertionError(f"model emitted {points} test points, expected {expected_points}")
    return points


def run_model_smoke(
    model_name: str,
    data_module: CasasDataModule,
    real_batch: dict,
    tiny_loader: DataLoader,
    device: torch.device,
    overfit_steps: int,
    expected_points: int,
    seed: int,
):
    set_seed(seed)
    model = TSLibForecastAdapter(adapter_config(model_name)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    batch = move_batch(real_batch, device)

    model.train()
    if device.type == "cuda":
        torch.cuda.synchronize()
    forward_start = time.perf_counter()
    prediction = model(batch)["prediction"]
    if device.type == "cuda":
        torch.cuda.synchronize()
    forward_ms = (time.perf_counter() - forward_start) * 1000.0
    loss = masked_mae(prediction, batch["target_reg"], batch["mask_reg"])
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    gradient_l1 = sum(
        parameter.grad.abs().sum().item()
        for parameter in model.parameters()
        if parameter.grad is not None
    )
    if not math.isfinite(gradient_l1) or gradient_l1 <= 0.0:
        raise AssertionError(f"{model_name} produced invalid gradients: {gradient_l1}")

    model.eval()
    changed = dict(batch)
    changed["target_reg"] = torch.randn_like(batch["target_reg"]) * 1000.0
    changed["query_time"] = torch.full_like(batch["query_time"], 123456.0)
    with torch.no_grad():
        leak_a = model(batch)["prediction"]
        leak_b = model(changed)["prediction"]
    leakage_max_abs_diff = torch.max(torch.abs(leak_a - leak_b)).item()
    if leakage_max_abs_diff != 0.0:
        raise AssertionError(f"{model_name} prediction depends on query/target values")

    initial_mae = evaluate_mae(model, tiny_loader, device)
    iterator = iter(tiny_loader)
    model.train()
    for _ in range(overfit_steps):
        try:
            raw_tiny_batch = next(iterator)
        except StopIteration:
            iterator = iter(tiny_loader)
            raw_tiny_batch = next(iterator)
        tiny_batch = move_batch(raw_tiny_batch, device)
        tiny_prediction = model(tiny_batch)["prediction"]
        tiny_loss = masked_mae(
            tiny_prediction,
            tiny_batch["target_reg"],
            tiny_batch["mask_reg"],
        )
        optimizer.zero_grad(set_to_none=True)
        tiny_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
    final_mae = evaluate_mae(model, tiny_loader, device)
    if not final_mae < initial_mae:
        raise AssertionError(
            f"{model_name} tiny-set MAE did not decrease: {initial_mae} -> {final_mae}"
        )

    emitted_points = full_test_shape_check(
        model,
        data_module.test_dataloader(),
        device,
        expected_points,
    )
    result = {
        "model": model.model_name,
        "num_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "prediction_shape": list(prediction.shape),
        "forward_ms_first_batch": forward_ms,
        "gradient_l1": gradient_l1,
        "leakage_max_abs_diff": leakage_max_abs_diff,
        "tiny_initial_mae": initial_mae,
        "tiny_final_mae": final_mae,
        "tiny_relative_improvement": (initial_mae - final_mae) / max(initial_mae, 1e-12),
        "test_points_emitted": emitted_points,
        "status": "passed",
    }
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def main():
    args = parse_args()
    device = resolve_device(args.device)
    set_seed(args.seed)
    data_module = create_data_module(args.data_dir, args.sensor, args.batch_size)
    train_loader = data_module.train_dataloader()
    real_batch = next(iter(train_loader))

    subset_size = min(args.subset_size, len(data_module.train_dataset))
    tiny_dataset = Subset(data_module.train_dataset, range(subset_size))
    tiny_loader = DataLoader(
        tiny_dataset,
        batch_size=min(args.batch_size, subset_size),
        shuffle=True,
        num_workers=0,
        collate_fn=build_single_device_collate_fn(casas_collate_fn, 32),
    )

    last_metrics = collect_last_metrics(data_module)
    expected_points = len(data_module.test_dataset) * 4
    if last_metrics["num_points"] != expected_points:
        raise AssertionError(
            f"Last baseline emitted {last_metrics['num_points']} points, expected {expected_points}"
        )

    model_results = []
    for model_name in MODELS:
        print(f"[smoke] {model_name}", flush=True)
        model_results.append(
            run_model_smoke(
                model_name=model_name,
                data_module=data_module,
                real_batch=real_batch,
                tiny_loader=tiny_loader,
                device=device,
                overfit_steps=args.overfit_steps,
                expected_points=expected_points,
                seed=args.seed,
            )
        )

    result = {
        "task": "hh105 per-device next-event forecasting: 32 events -> next 4 events",
        "sensor": args.sensor,
        "seed": args.seed,
        "device": str(device),
        "data_dir": str(args.data_dir.resolve()),
        "dataset_sizes": {
            "train": len(data_module.train_dataset),
            "val": len(data_module.val_dataset),
            "test": len(data_module.test_dataset),
        },
        "normalization": {
            "mode": data_module.cfg.value_normalization,
            "mean": data_module.value_mean,
            "std": data_module.value_std,
        },
        "last_baseline": last_metrics,
        "models": model_results,
        "status": "passed",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Smoke report: {args.output}")


if __name__ == "__main__":
    main()
