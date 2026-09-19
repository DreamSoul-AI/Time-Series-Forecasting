"""Generate and summarize the full hh105 S2S baseline suite after LR tuning."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml

from casas.data_module import CasasDataConfig, CasasDataModule
from manage_tslib_hh105_s2s import (
    DATA_DIR,
    DEFAULT_EXP_ROOT,
    MODELS,
    PROJECT_ROOT,
    config_for,
)


SENSORS = (
    "LS001", "LS002", "LS003", "LS004", "LS005",
    "LS006", "LS007", "LS008", "LS010", "LS012",
    "LS014", "LS015", "LS017", "LS018", "LS019",
)
CURRENT_TIMEMIXER = "TimeMixer-CT"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate-full", "summarize-full"))
    parser.add_argument("--exp-root", type=Path, default=DEFAULT_EXP_ROOT)
    parser.add_argument(
        "--report",
        type=Path,
        default=PROJECT_ROOT / "TSLIB_HH105_S2S_SUMMARY.md",
    )
    return parser.parse_args()


def full_run_name(model_name: str, sensor: str) -> str:
    if model_name == CURRENT_TIMEMIXER:
        return f"current_timemixer_ct_{sensor}_seed2"
    return f"tslib_{model_name.lower()}_{sensor}_seed2"


def common_data_config(sensor: str) -> dict:
    return {
        "control": {
            "data_name": "SmartHome",
            "batch_size": 64,
            "num_workers": 4,
            "seed": 2,
            "run_lock": True,
        },
        "dataset": {
            "data_dir": DATA_DIR,
            "train_csv": "hh105_20120720_20130725_18LS_train.csv",
            "val_csv": "hh105_20120720_20130725_18LS_val.csv",
            "test_csv": "hh105_20120720_20130725_18LS_test.csv",
            "batch_size": 64,
            "num_workers": 4,
            "pin_memory": True,
            "dataset_mode": "single_device_forecast",
            "normalize_values": True,
            "value_normalization": "per_device",
        },
        "single_device_task": {
            "target_sensor": sensor,
            "hist_events": 32,
            "pred_events": 4,
            "context_max_len": 32,
            "include_aux_context": False,
        },
        "loss": {
            "binary_weight": 0.0,
            "count_weight": 0.0,
            "tte_weight": 0.0,
            "reg_weight": 1.0,
            "use_uncertainty": False,
        },
        "train": {
            "epochs": 20,
            "grad_clip": 1.0,
            "device": "cuda",
            "early_stop": True,
            "patience": 5,
        },
    }


def tslib_full_config(model_name: str, sensor: str, lr: float, exp_root: Path) -> dict:
    config = config_for(model_name, sensor, lr, exp_root)
    name = full_run_name(model_name, sensor)
    config["control"]["subset"] = (
        f"hh105-20120720-20130725-{sensor}-s2s-next4-TSLib-{model_name}-full-seed2"
    )
    config["checkpoint"]["dir"] = str(exp_root / "full" / name)
    config["experiment_note"] = (
        "Full hh105 TSLib per-device S2S baseline; 32 target events -> next 4; "
        "model-global LR selected using mean validation RMSE over predeclared "
        "low/medium/high-frequency devices; seed2."
    )
    return config


def current_timemixer_config(sensor: str, exp_root: Path) -> dict:
    config = common_data_config(sensor)
    name = full_run_name(CURRENT_TIMEMIXER, sensor)
    config["control"].update({
        "model_name": "current_timemixer_ct",
        "subset": f"hh105-20120720-20130725-{sensor}-s2s-next4-current-TimeMixer-CT",
    })
    config["model"] = {
        "d_model": 64,
        "num_sensors": 18,
        "pred_len": 4,
        "dropout": 0.25,
        "attention_heads": 4,
        "context_layers": 2,
        "context_max_len": 32,
        "down_sampling_window": 2,
        "down_sampling_layers": 3,
        "moving_avg": 25,
        "channel_independence": True,
        "rff_dim": 16,
        "rff_scale": 0.01,
        "context_backbone": "timemixer_full",
        "timemixer_pred_len": 4,
        "prediction_mode": "timemixer_direct",
        "query_input_mode": "explicit_future",
        "query_tower_mode": "mlp",
        "interaction_mode": "cross_attention",
        "head_mode": "linear",
        "use_role_embedding": True,
    }
    config["optimizer"] = {
        "name": "Adam",
        "lr": 8e-6,
        "weight_decay": 0.05,
    }
    config["scheduler"] = {"name": "StepLR", "step_size": 10, "gamma": 0.1}
    config["checkpoint"] = {
        "dir": str(exp_root / "full" / name),
        "resume": False,
        "save_best": True,
    }
    config["experiment_note"] = (
        "Current project continuous-time TimeMixer direct S2S control; target history only; "
        "32 events -> next 4; seed2."
    )
    return config


def launcher_text(entries: list[tuple[str, Path, Path]], exp_root: Path) -> str:
    lines = [
        "#!/usr/bin/env bash",
        "set -uo pipefail",
        f"cd {PROJECT_ROOT}",
        f"EXP_ROOT={exp_root}",
        'MAX_PARALLEL="${MAX_PARALLEL:-3}"',
        'mkdir -p "$EXP_ROOT/logs/full" "$EXP_ROOT/status/full"',
        'DRIVER_LOG="$EXP_ROOT/logs/full_driver.log"',
        'echo "=== full seed2 start $(date), MAX_PARALLEL=$MAX_PARALLEL ===" | tee -a "$DRIVER_LOG"',
        "",
        "run_one() {",
        '  local name="$1"',
        '  local config="$2"',
        '  local output="$3"',
        '  local log="$EXP_ROOT/logs/full/${name}.log"',
        '  local status="$EXP_ROOT/status/full/${name}.status"',
        '  if [[ -f "$output/training_summary.json" ]]; then',
        '    echo "SKIPPED_EXISTING $(date)" > "$status"',
        "    return 0",
        "  fi",
        '  echo "RUNNING $(date)" > "$status"',
        '  echo "=== $name start $(date) ===" | tee -a "$DRIVER_LOG"',
        '  python3 src/train.py --config "$config" --output_dir "$output" > "$log" 2>&1',
        "  local rc=$?",
        "  if [[ $rc -eq 0 ]]; then",
        '    echo "DONE $(date)" > "$status"',
        '    echo "=== $name done $(date) ===" | tee -a "$DRIVER_LOG"',
        "  else",
        '    echo "FAILED rc=$rc $(date)" > "$status"',
        '    echo "=== $name failed rc=$rc $(date) ===" | tee -a "$DRIVER_LOG"',
        "  fi",
        "  return $rc",
        "}",
        "",
    ]
    for name, config_path, output_path in entries:
        lines.extend([
            f"run_one '{name}' '{config_path}' '{output_path}' &",
            'while [[ "$(jobs -pr | wc -l)" -ge "$MAX_PARALLEL" ]]; do',
            "  wait -n || true",
            "done",
            "",
        ])
    lines.extend(["wait", 'echo "=== full seed2 finished $(date) ===" | tee -a "$DRIVER_LOG"', ""])
    return "\n".join(lines)


def generate_full(exp_root: Path):
    selected_path = exp_root / "selected_hyperparameters.json"
    if not selected_path.exists():
        raise FileNotFoundError(f"Run summarize-tune first: {selected_path}")
    selected_payload = json.loads(selected_path.read_text(encoding="utf-8"))
    if not selected_payload.get("complete"):
        raise RuntimeError("Tuning is incomplete; refusing to generate full runs")
    selected = selected_payload["selected"]

    config_dir = exp_root / "configs" / "full"
    config_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    # Interleave architectures per device so lightweight and heavyweight models share the GPU.
    for sensor in SENSORS:
        for model_name in MODELS:
            lr = float(selected[model_name]["lr"])
            config = tslib_full_config(model_name, sensor, lr, exp_root)
            name = full_run_name(model_name, sensor)
            path = config_dir / f"{name}.yml"
            path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
            entries.append((name, path, Path(config["checkpoint"]["dir"])))
        config = current_timemixer_config(sensor, exp_root)
        name = full_run_name(CURRENT_TIMEMIXER, sensor)
        path = config_dir / f"{name}.yml"
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        entries.append((name, path, Path(config["checkpoint"]["dir"])))

    launcher = exp_root / "run_full_seed2.sh"
    launcher.write_text(launcher_text(entries, exp_root), encoding="utf-8")
    os.chmod(launcher, 0o755)
    manifest = {
        "models": [*MODELS, CURRENT_TIMEMIXER],
        "sensors": list(SENSORS),
        "num_runs": len(entries),
        "selected_tslib_hyperparameters": selected,
        "current_timemixer_lr": 8e-6,
        "launcher": str(launcher),
    }
    (exp_root / "full_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


def last_metrics(sensor: str) -> dict:
    cfg = CasasDataConfig(
        data_dir=DATA_DIR,
        train_csv="hh105_20120720_20130725_18LS_train.csv",
        val_csv="hh105_20120720_20130725_18LS_val.csv",
        test_csv="hh105_20120720_20130725_18LS_test.csv",
        batch_size=256,
        num_workers=0,
        pin_memory=False,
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
    module = CasasDataModule(cfg, None)
    module.setup()
    predictions = []
    labels = []
    for batch in module.test_dataloader():
        mask = batch["mask_reg"]
        prediction = batch["context_value"][:, -1:, :].expand_as(batch["target_reg"])
        predictions.append(prediction.masked_select(mask.unsqueeze(-1)).numpy())
        labels.append(batch["target_reg"].masked_select(mask.unsqueeze(-1)).numpy())
    prediction = np.concatenate(predictions).astype(np.float32)
    label = np.concatenate(labels).astype(np.float32)
    diff = prediction - label
    raw_prediction = module.inverse_transform_values(prediction)
    raw_label = module.inverse_transform_values(label)
    raw_diff = raw_prediction - raw_label
    return {
        "sensor": sensor,
        "model": "Last",
        "status": "computed",
        "total_params": 0,
        "total_time_sec": 0.0,
        "test_norm_rmse": float(np.sqrt(np.mean(diff ** 2))),
        "test_norm_mae": float(np.mean(np.abs(diff))),
        "test_raw_rmse": float(np.sqrt(np.mean(raw_diff ** 2))),
        "test_raw_mae": float(np.mean(np.abs(raw_diff))),
        "num_points": int(diff.size),
    }


ALIGNMENT_COLUMNS = ("query_time", "device_id", "device_name", "horizon_sec", "label")


def prediction_target_hash(path: Path) -> tuple[str, int]:
    """Hash only target-side columns so model predictions cannot affect alignment."""
    digest = hashlib.sha256()
    count = 0
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = set(ALIGNMENT_COLUMNS).difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Prediction CSV {path} is missing alignment columns: {sorted(missing)}")
        for row in reader:
            digest.update("\x1f".join(row[column] for column in ALIGNMENT_COLUMNS).encode("utf-8"))
            digest.update(b"\n")
            count += 1
    return digest.hexdigest(), count


def load_model_row(exp_root: Path, model_name: str, sensor: str) -> dict:
    name = full_run_name(model_name, sensor)
    summary_path = exp_root / "full" / name / "training_summary.json"
    row = {"sensor": sensor, "model": model_name, "summary": str(summary_path)}
    if not summary_path.exists():
        row["status"] = "missing"
        return row
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    normalized = summary.get("test_normalized_metrics", {})
    raw = summary.get("test_prediction_metrics", {})
    output_files = summary.get("output_files", {})
    model_config_path = Path(output_files.get("model_config", summary_path.parent / "model_config.json"))
    prediction_path = Path(output_files.get(
        "test_predictions_csv",
        summary_path.parent / "best_model_test_predictions.csv",
    ))
    total_params = None
    if model_config_path.exists():
        model_config = json.loads(model_config_path.read_text(encoding="utf-8"))
        total_params = model_config.get("total_params")
    target_row_hash = None
    alignment_points = None
    if prediction_path.exists():
        target_row_hash, alignment_points = prediction_target_hash(prediction_path)
        expected_points = normalized.get("num_points")
        if expected_points is not None and int(expected_points) != alignment_points:
            raise ValueError(
                f"Prediction row mismatch for {model_name}/{sensor}: "
                f"CSV={alignment_points}, summary={expected_points}"
            )
    row.update({
        "status": summary.get("status"),
        "total_params": total_params,
        "best_val_rmse": summary.get("best_val_rmse"),
        "best_epoch": summary.get("best_epoch"),
        "actual_epochs": summary.get("actual_epochs"),
        "total_time_sec": summary.get("total_time_sec"),
        "test_norm_rmse": normalized.get("rmse"),
        "test_norm_mae": normalized.get("mae"),
        "test_raw_rmse": raw.get("rmse"),
        "test_raw_mae": raw.get("mae"),
        "num_points": normalized.get("num_points"),
        "target_row_hash": target_row_hash,
        "prediction_csv": str(prediction_path),
    })
    return row


def validate_target_alignment(rows: list[dict]) -> int:
    """Require every completed learned model for a sensor to evaluate identical rows."""
    validated = 0
    for sensor in SENSORS:
        sensor_rows = [
            row for row in rows
            if row["sensor"] == sensor and row["model"] != "Last" and row.get("target_row_hash")
        ]
        hashes = defaultdict(list)
        for row in sensor_rows:
            hashes[row["target_row_hash"]].append(row["model"])
        if len(hashes) > 1:
            details = "; ".join(f"{digest[:12]}={models}" for digest, models in hashes.items())
            raise RuntimeError(f"Target/timestamp alignment failed for {sensor}: {details}")
        if hashes:
            validated += 1
            for row in sensor_rows:
                row["alignment_ok"] = True
    return validated


def aggregate_rows(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        if row.get("test_norm_rmse") is not None:
            grouped[row["model"]].append(row)
    aggregates = []
    for model_name in ["Last", *MODELS, CURRENT_TIMEMIXER]:
        values = grouped.get(model_name, [])
        if not values:
            continue
        points = sum(int(row["num_points"]) for row in values)
        pooled_norm_rmse = math.sqrt(sum(
            float(row["test_norm_rmse"]) ** 2 * int(row["num_points"])
            for row in values
        ) / points)
        pooled_norm_mae = sum(
            float(row["test_norm_mae"]) * int(row["num_points"])
            for row in values
        ) / points
        pooled_raw_rmse = math.sqrt(sum(
            float(row["test_raw_rmse"]) ** 2 * int(row["num_points"])
            for row in values
        ) / points)
        pooled_raw_mae = sum(
            float(row["test_raw_mae"]) * int(row["num_points"])
            for row in values
        ) / points
        parameter_counts = {
            int(row["total_params"]) for row in values if row.get("total_params") is not None
        }
        aggregates.append({
            "model": model_name,
            "completed_devices": len(values),
            "total_params": next(iter(parameter_counts)) if len(parameter_counts) == 1 else None,
            "parameter_counts": sorted(parameter_counts),
            "macro_norm_rmse": sum(float(row["test_norm_rmse"]) for row in values) / len(values),
            "macro_norm_mae": sum(float(row["test_norm_mae"]) for row in values) / len(values),
            "pooled_norm_rmse": pooled_norm_rmse,
            "pooled_norm_mae": pooled_norm_mae,
            "macro_raw_rmse": sum(float(row["test_raw_rmse"]) for row in values) / len(values),
            "macro_raw_mae": sum(float(row["test_raw_mae"]) for row in values) / len(values),
            "pooled_raw_rmse": pooled_raw_rmse,
            "pooled_raw_mae": pooled_raw_mae,
            "num_points": points,
        })
    return aggregates


def summarize_full(exp_root: Path, report_path: Path):
    rows = [last_metrics(sensor) for sensor in SENSORS]
    for model_name in [*MODELS, CURRENT_TIMEMIXER]:
        rows.extend(load_model_row(exp_root, model_name, sensor) for sensor in SENSORS)
    aligned_sensors = validate_target_alignment(rows)

    fields = [
        "sensor", "model", "status", "total_params", "best_val_rmse", "best_epoch", "actual_epochs",
        "total_time_sec", "test_norm_rmse", "test_norm_mae", "test_raw_rmse",
        "test_raw_mae", "num_points", "target_row_hash", "alignment_ok",
        "prediction_csv", "summary",
    ]
    csv_path = exp_root / "full_seed2_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    aggregates = aggregate_rows(rows)
    aggregate_path = exp_root / "full_seed2_aggregate.json"
    aggregate_path.write_text(json.dumps(aggregates, indent=2), encoding="utf-8")
    last_by_sensor = {
        row["sensor"]: row for row in rows
        if row["model"] == "Last"
    }
    official_by_sensor = {
        row["sensor"]: row for row in rows
        if row["model"] == "TimeMixer" and row.get("test_norm_rmse") is not None
    }

    def win_tie_loss(model_rows: list[dict], references: dict[str, dict]) -> str:
        wins = ties = losses = 0
        for row in model_rows:
            reference = references.get(row["sensor"])
            if reference is None:
                continue
            delta = float(row["test_norm_rmse"]) - float(reference["test_norm_rmse"])
            if abs(delta) <= 1e-12:
                ties += 1
            elif delta < 0:
                wins += 1
            else:
                losses += 1
        return f"{wins}/{ties}/{losses}"

    lines = [
        "# TSLib hh105 S2S Baseline Summary",
        "",
        "- Task: per-device next-event forecasting, 32 target events -> next 4 target events.",
        "- Data: hh105, 2012-07-20 to 2013-07-25, fixed train/val/test splits.",
        "- Normalization: per-device train statistics.",
        "- Seed: 2.",
        "",
        "## Aggregate Results",
        "",
        "| model | params | devices | macro norm RMSE | pooled norm RMSE | pooled norm MAE | W/T/L vs Last | W/T/L vs official TimeMixer |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for aggregate in aggregates:
        model_name = aggregate["model"]
        model_rows = [row for row in rows if row["model"] == model_name and row.get("test_norm_rmse") is not None]
        versus_last = "-" if model_name == "Last" else win_tie_loss(model_rows, last_by_sensor)
        versus_official = "-" if model_name == "TimeMixer" else win_tie_loss(model_rows, official_by_sensor)
        params = aggregate.get("total_params")
        params_text = f"{params:,}" if params is not None else "varies/missing"
        lines.append(
            f"| {model_name} | {params_text} | {aggregate['completed_devices']} | "
            f"{aggregate['macro_norm_rmse']:.4f} | {aggregate['pooled_norm_rmse']:.4f} | "
            f"{aggregate['pooled_norm_mae']:.4f} | {versus_last} | {versus_official} |"
        )

    lines.extend([
        "",
        "## Raw-Scale Aggregate Results",
        "",
        "| model | macro raw RMSE | pooled raw RMSE | macro raw MAE | pooled raw MAE | points |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for aggregate in aggregates:
        lines.append(
            f"| {aggregate['model']} | {aggregate['macro_raw_rmse']:.4f} | "
            f"{aggregate['pooled_raw_rmse']:.4f} | {aggregate['macro_raw_mae']:.4f} | "
            f"{aggregate['pooled_raw_mae']:.4f} | {aggregate['num_points']} |"
        )

    complete_models = [
        row for row in aggregates if row["completed_devices"] == len(SENSORS)
    ]
    lines.extend([
        "",
        "## Status",
        "",
        f"- Complete learned models: {sum(row['model'] != 'Last' for row in complete_models)}/6.",
        f"- Target/timestamp alignment validated for {aligned_sensors}/{len(SENSORS)} devices with completed predictions.",
        f"- Per-device CSV: `{csv_path}`",
        f"- Aggregate JSON: `{aggregate_path}`",
        "- E3a/MAHV rows should only be merged after confirming identical target rows and split hashes.",
        "",
    ])
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"Report: {report_path}")


def main():
    args = parse_args()
    exp_root = args.exp_root.resolve()
    if args.action == "generate-full":
        generate_full(exp_root)
    else:
        summarize_full(exp_root, args.report.resolve())


if __name__ == "__main__":
    main()
