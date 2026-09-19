#!/usr/bin/env python3
"""Generate aligned figures and reports for single-device experiment outputs."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path(__file__).resolve().parents[1] / "output"
SEED_PATTERN = re.compile(r"_seed(\d+)$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate training/prediction figures and summary reports for single-device experiments."
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=OUTPUT_ROOT,
        help="Root directory containing experiment outputs.",
    )
    parser.add_argument(
        "--max-series-points",
        type=int,
        default=600,
        help="Maximum prediction points shown in line plots.",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def as_float(value: object, default: float = math.nan) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def fmt(value: object, digits: int = 4) -> str:
    number = as_float(value)
    if not math.isfinite(number):
        return "-"
    return f"{number:.{digits}f}"


def rel(path: Path, base: Path) -> str:
    try:
        return path.relative_to(base).as_posix()
    except ValueError:
        return path.as_posix()


def infer_group_and_run(summary_path: Path, output_root: Path) -> tuple[str, str]:
    run_dir = summary_path.parent
    try:
        parts = run_dir.relative_to(output_root).parts
    except ValueError:
        return run_dir.parent.name, run_dir.name
    if len(parts) >= 2:
        return parts[0], parts[-1]
    return parts[0], parts[0]


def strip_seed(run_name: str) -> tuple[str, int | None]:
    match = SEED_PATTERN.search(run_name)
    if not match:
        return run_name, None
    return run_name[: match.start()], int(match.group(1))


def load_history(run_dir: Path) -> list[dict[str, float]]:
    csv_path = run_dir / "training_history.csv"
    if csv_path.exists():
        rows = []
        for row in read_csv_dicts(csv_path):
            rows.append({key: as_float(value) for key, value in row.items()})
        return rows

    json_path = run_dir / "training_history.json"
    if json_path.exists():
        payload = read_json(json_path)
        rows = payload.get("epochs", payload if isinstance(payload, list) else [])
        return [{key: as_float(value) for key, value in row.items()} for row in rows]

    return []


def parse_datetime(value: str) -> dt.datetime:
    return dt.datetime.fromisoformat(str(value).strip())


def load_predictions(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, str]]]:
    rows = read_csv_dicts(path)
    labels = np.asarray([as_float(row.get("label")) for row in rows], dtype=np.float64)
    preds = np.asarray([as_float(row.get("prediction")) for row in rows], dtype=np.float64)
    errors = np.asarray([as_float(row.get("error")) for row in rows], dtype=np.float64)
    valid = np.isfinite(labels) & np.isfinite(preds)
    labels = labels[valid]
    preds = preds[valid]
    if errors.size == valid.size:
        errors = errors[valid]
    else:
        errors = preds - labels
    valid_rows = [row for row, keep in zip(rows, valid.tolist()) if keep]
    return labels, preds, errors, valid_rows


def load_run_config(run_dir: Path, group_dir: Path, run: str) -> dict:
    model_config_path = run_dir / "model_config.json"
    if model_config_path.exists():
        payload = read_json(model_config_path)
        if isinstance(payload.get("config"), dict):
            return payload["config"]

    config_path = group_dir / "configs" / f"{run}.yml"
    if config_path.exists():
        return read_yaml(config_path)

    candidates = sorted((group_dir / "configs").glob(f"{run}*.yml")) if (group_dir / "configs").exists() else []
    if candidates:
        return read_yaml(candidates[0])

    return {}


def _split_csv_config(dataset_cfg: dict, split: str):
    return dataset_cfg.get(f"{split}_csv")


def _iter_csv_names(csv_config) -> Iterable[str]:
    if isinstance(csv_config, str):
        yield csv_config
    elif isinstance(csv_config, list):
        for item in csv_config:
            yield str(item)


def _resolve_data_dir(config: dict) -> Path:
    data_dir = Path(str(config.get("dataset", {}).get("data_dir", "data")))
    if data_dir.is_absolute():
        return data_dir
    return PROJECT_ROOT / data_dir


def reconstruct_prediction_metadata(config: dict, split: str, expected_points: int) -> list[dict[str, str]]:
    dataset_cfg = config.get("dataset", {})
    if dataset_cfg.get("dataset_mode") != "single_device_forecast":
        return []

    task_cfg = config.get("single_device_task", {})
    target_sensor = str(task_cfg.get("target_sensor", "LS019"))
    hist_events = int(task_cfg.get("hist_events", config.get("model", {}).get("context_max_len", 32)))
    pred_events = int(task_cfg.get("pred_events", config.get("model", {}).get("pred_len", 4)))
    timestamp_key = str(task_cfg.get("timestamp_key", "ts"))
    sensor_key = str(task_cfg.get("sensor_key", "d_name"))
    value_key = str(task_cfg.get("value_key", "d_value"))

    csv_config = _split_csv_config(dataset_cfg, split)
    if not csv_config:
        return []

    rows: list[dict[str, str]] = []
    data_dir = _resolve_data_dir(config)
    for csv_name in _iter_csv_names(csv_config):
        csv_path = data_dir / csv_name
        if not csv_path.exists():
            return []
        rows.extend(read_csv_dicts(csv_path))
    if not rows:
        return []

    prepared = []
    for order, row in enumerate(rows):
        try:
            timestamp = parse_datetime(row[timestamp_key])
        except (KeyError, ValueError):
            return []
        prepared.append((timestamp, order, row))
    prepared.sort(key=lambda item: (item[0], item[1]))

    base_time = prepared[0][0]
    target_rows = [idx for idx, (_, _, row) in enumerate(prepared) if str(row.get(sensor_key, "")) == target_sensor]
    if len(target_rows) < hist_events + pred_events:
        return []

    metadata: list[dict[str, str]] = []
    for sample_idx in range(len(target_rows) - hist_events - pred_events + 1):
        hist_last_idx = target_rows[sample_idx + hist_events - 1]
        anchor_time = prepared[hist_last_idx][0]
        future_indices = target_rows[sample_idx + hist_events : sample_idx + hist_events + pred_events]
        for horizon_idx, row_idx in enumerate(future_indices, start=1):
            query_time = prepared[row_idx][0]
            raw_row = prepared[row_idx][2]
            metadata.append(
                {
                    "query_datetime": query_time.isoformat(sep=" "),
                    "query_time_sec": f"{(query_time - base_time).total_seconds():.6f}",
                    "anchor_time_sec": f"{(anchor_time - base_time).total_seconds():.6f}",
                    "horizon_sec": f"{(query_time - anchor_time).total_seconds():.6f}",
                    "horizon_step": str(horizon_idx),
                    "device_name": target_sensor,
                    "source_label": str(raw_row.get(value_key, "")),
                }
            )

    if len(metadata) != expected_points:
        return []
    return metadata


def write_predictions_with_time(pred_path: Path, rows: list[dict[str, str]], metadata: list[dict[str, str]]) -> Path | None:
    if not rows or len(rows) != len(metadata):
        return None

    out_path = pred_path.with_name(f"{pred_path.stem}_with_time.csv")
    metadata_fields = ["query_datetime", "query_time_sec", "anchor_time_sec", "horizon_sec", "horizon_step", "device_name"]
    fieldnames = list(rows[0].keys())
    for field in metadata_fields:
        if field not in fieldnames:
            fieldnames.append(field)

    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row, meta in zip(rows, metadata):
            merged = dict(row)
            merged.update({field: meta.get(field, "") for field in metadata_fields})
            writer.writerow(merged)
    return out_path


def infer_model_name(summary: dict, config: dict, run: str) -> str:
    model = str(summary.get("model", "") or "").strip()
    if model:
        return model
    control_model = str(config.get("control", {}).get("model_name", "") or "").strip()
    if control_model:
        return "TimeMixer" if "timemixer" in control_model.lower() else control_model
    lowered = run.lower()
    if "timemixer" in lowered or "_tm_" in lowered or lowered.startswith("tm"):
        return "TimeMixer"
    if "dual" in lowered or "_dt_" in lowered or lowered.startswith("dt"):
        return "Dual-Tower"
    return ""


def metric_from_predictions(labels: np.ndarray, preds: np.ndarray, errors: np.ndarray) -> dict[str, float]:
    if labels.size == 0:
        return {"mae": math.nan, "rmse": math.nan, "num_points": 0}
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "num_points": int(labels.size),
    }


def plot_training_curves(history: list[dict[str, float]], summary: dict, output_path: Path, title: str) -> bool:
    if not history:
        return False

    epochs = np.asarray([row.get("epoch", idx + 1) for idx, row in enumerate(history)], dtype=np.float64)
    train_loss = np.asarray([row.get("train_loss", math.nan) for row in history], dtype=np.float64)
    val_loss = np.asarray([row.get("val_loss", math.nan) for row in history], dtype=np.float64)
    train_rmse = np.asarray([row.get("train_rmse", math.nan) for row in history], dtype=np.float64)
    val_rmse = np.asarray([row.get("val_rmse", math.nan) for row in history], dtype=np.float64)
    lr = np.asarray([row.get("lr", math.nan) for row in history], dtype=np.float64)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    ax = axes[0]
    ax.plot(epochs, train_loss, marker="o", linewidth=1.8, label="Train Loss")
    ax.plot(epochs, val_loss, marker="s", linewidth=1.8, label="Val Loss")
    best_epoch = as_float(summary.get("best_epoch"))
    if math.isfinite(best_epoch):
        ax.axvline(best_epoch, color="tab:green", linestyle="--", alpha=0.7, label=f"Best epoch {int(best_epoch)}")
    ax.set_title("Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1]
    if np.isfinite(train_rmse).any() or np.isfinite(val_rmse).any():
        ax.plot(epochs, train_rmse, marker="o", linewidth=1.8, label="Train RMSE")
        ax.plot(epochs, val_rmse, marker="s", linewidth=1.8, label="Val RMSE")
        ax.set_ylabel("RMSE")
    else:
        ratio = val_loss / np.maximum(train_loss, 1e-12)
        ax.plot(epochs, ratio, marker="^", linewidth=1.8, color="tab:purple", label="Val/Train")
        ax.axhline(1.0, color="black", linestyle="--", alpha=0.5)
        ax.set_ylabel("Val/Train Loss")
    ax.set_title("Validation Trend")
    ax.set_xlabel("Epoch")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[2]
    if np.isfinite(lr).any():
        ax.plot(epochs, lr, marker="d", linewidth=1.8, color="tab:orange")
        finite_lr = lr[np.isfinite(lr) & (lr > 0)]
        if finite_lr.size:
            ax.set_yscale("log")
    ax.set_title("Learning Rate")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("LR")
    ax.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_prediction_dashboard(
    labels: np.ndarray,
    preds: np.ndarray,
    errors: np.ndarray,
    metadata: list[dict[str, str]],
    output_path: Path,
    title: str,
    max_series_points: int,
) -> dict[str, float]:
    metrics = metric_from_predictions(labels, preds, errors)
    if labels.size == 0:
        return metrics

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    x_axis = None
    line_labels = labels
    line_preds = preds
    xlabel = "Prediction Row"
    line_title = "Prediction Snapshot"
    if metadata and len(metadata) == labels.size:
        try:
            times = np.asarray([parse_datetime(row["query_datetime"]) for row in metadata], dtype=object)
            steps = np.asarray([int(row.get("horizon_step", "1") or 1) for row in metadata], dtype=np.int64)
            step = int(np.min(steps))
            mask = steps == step
            order = np.argsort(times[mask])
            x_axis = times[mask][order]
            line_labels = labels[mask][order]
            line_preds = preds[mask][order]
            xlabel = "Query Time"
            line_title = f"Time-Axis Snapshot (horizon step {step})"
        except (KeyError, ValueError):
            x_axis = None

    show_n = min(max_series_points, line_labels.size)
    start = line_labels.size - show_n
    if x_axis is None:
        x = np.arange(start, start + show_n)
    else:
        x = x_axis[start:]
    axes[0].plot(x, line_labels[start:], linewidth=1.7, label="Label")
    axes[0].plot(x, line_preds[start:], linewidth=1.7, alpha=0.85, label="Prediction")
    axes[0].set_title(f"{line_title} | Last {show_n} points")
    axes[0].set_xlabel(xlabel)
    axes[0].set_ylabel("Value")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    if x_axis is not None:
        fig.autofmt_xdate(rotation=25)

    axes[1].scatter(labels, preds, s=8, alpha=0.2, color="tab:green")
    lower = float(min(np.min(labels), np.min(preds)))
    upper = float(max(np.max(labels), np.max(preds)))
    axes[1].plot([lower, upper], [lower, upper], color="tab:red", linestyle="--", linewidth=1.5)
    axes[1].set_title("Prediction vs Label")
    axes[1].set_xlabel("Label")
    axes[1].set_ylabel("Prediction")
    axes[1].grid(True, alpha=0.3)

    axes[2].hist(errors, bins=60, color="tab:blue", alpha=0.75)
    axes[2].axvline(0, color="black", linestyle="--", linewidth=1)
    axes[2].set_title("Error Distribution")
    axes[2].set_xlabel("Prediction - Label")
    axes[2].set_ylabel("Count")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle(
        f"{title} | N={metrics['num_points']} | MAE={metrics['mae']:.4f} | RMSE={metrics['rmse']:.4f}",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return metrics


def plot_metric_bars(rows: list[dict], output_path: Path, metric_key: str, title: str) -> bool:
    valid_rows = [row for row in rows if math.isfinite(as_float(row.get(metric_key)))]
    if not valid_rows:
        return False
    valid_rows = sorted(valid_rows, key=lambda row: as_float(row.get(metric_key)))
    labels = [row["run"] for row in valid_rows]
    values = [as_float(row.get(metric_key)) for row in valid_rows]
    height = max(4.5, 0.36 * len(valid_rows))

    fig, ax = plt.subplots(figsize=(12, height))
    y = np.arange(len(valid_rows))
    ax.barh(y, values, color="tab:blue", alpha=0.82)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(metric_key.replace("_", " ").upper())
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    for idx, value in enumerate(values):
        ax.text(value, idx, f" {value:.4f}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_seed_mean_bars(rows: list[dict], output_path: Path, metric_key: str, title: str) -> bool:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        value = as_float(row.get(metric_key))
        if math.isfinite(value):
            grouped[row["variant"]].append(value)
    grouped = {key: values for key, values in grouped.items() if values}
    if not grouped:
        return False

    items = sorted(grouped.items(), key=lambda item: mean(item[1]))
    labels = [item[0] for item in items]
    means = [mean(item[1]) for item in items]
    errors = [stdev(item[1]) if len(item[1]) > 1 else 0.0 for item in items]
    height = max(4.5, 0.42 * len(items))

    fig, ax = plt.subplots(figsize=(12, height))
    y = np.arange(len(items))
    ax.barh(y, means, xerr=errors, color="tab:purple", alpha=0.78, capsize=3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(metric_key.replace("_", " ").upper())
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    for idx, value in enumerate(means):
        suffix = f" ± {errors[idx]:.4f}" if errors[idx] else ""
        ax.text(value, idx, f" {value:.4f}{suffix}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_group_training_overlay(group_rows: list[dict], output_path: Path) -> bool:
    plotted = False
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for row in sorted(group_rows, key=lambda item: item["run"]):
        history = row.get("history", [])
        if not history:
            continue
        epochs = np.asarray([point.get("epoch", idx + 1) for idx, point in enumerate(history)], dtype=np.float64)
        val_rmse = np.asarray([point.get("val_rmse", math.nan) for point in history], dtype=np.float64)
        val_loss = np.asarray([point.get("val_loss", math.nan) for point in history], dtype=np.float64)
        label = row["run"]
        if np.isfinite(val_rmse).any():
            axes[0].plot(epochs, val_rmse, linewidth=1.4, alpha=0.85, label=label)
            plotted = True
        if np.isfinite(val_loss).any():
            axes[1].plot(epochs, val_loss, linewidth=1.4, alpha=0.85, label=label)
            plotted = True

    if not plotted:
        plt.close(fig)
        return False

    axes[0].set_title("Validation RMSE")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("RMSE")
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Validation Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    if labels and len(labels) <= 16:
        axes[0].legend(fontsize=7)
    handles, labels = axes[1].get_legend_handles_labels()
    if labels and len(labels) <= 16:
        axes[1].legend(fontsize=7)

    fig.suptitle("Training Curves by Run", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return True


def write_group_tables(group: str, rows: list[dict], group_dir: Path, figures: list[Path]) -> None:
    rows = sorted(rows, key=lambda row: (row["variant"], row.get("seed") if row.get("seed") is not None else -1, row["run"]))
    csv_path = group_dir / "metrics_summary.csv"
    fields = [
        "group",
        "run",
        "variant",
        "seed",
        "model",
        "best_epoch",
        "best_val_loss",
        "best_val_rmse",
        "final_train_loss",
        "final_val_loss",
        "final_val_rmse",
        "test_mae",
        "test_rmse",
        "val_mae",
        "val_rmse",
        "num_test_points",
        "num_val_points",
        "test_time_axis",
        "val_time_axis",
        "test_predictions_with_time",
        "val_predictions_with_time",
        "status",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})

    md_path = group_dir / "metrics_summary.md"
    lines = [
        f"# {group} Single-Device Result Summary",
        "",
        "The figures and tables in this folder were regenerated from existing `training_summary.json`, `training_history.csv`, and `best_model_*_predictions.csv` files.",
        "When the run config is available, prediction CSVs are enriched with `query_datetime`, and the prediction snapshot uses real query time on the x-axis.",
        "",
        "## Metric Table",
        "",
        "| Run | Seed | Model | Best Val RMSE | Test MAE | Test RMSE | Best Epoch |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for row in sorted(rows, key=lambda item: as_float(item.get("test_rmse"))):
        lines.append(
            "| "
            + " | ".join(
                [
                    row["run"],
                    "" if row.get("seed") is None else str(row["seed"]),
                    str(row.get("model", "")),
                    fmt(row.get("best_val_rmse")),
                    fmt(row.get("test_mae")),
                    fmt(row.get("test_rmse")),
                    fmt(row.get("best_epoch"), 0),
                ]
            )
            + " |"
        )

    if figures:
        lines.extend(["", "## Figures", ""])
        for figure in figures:
            lines.append(f"- ![{figure.stem}]({rel(figure, group_dir)})")

    best = min((row for row in rows if math.isfinite(as_float(row.get("test_rmse")))), key=lambda r: as_float(r["test_rmse"]), default=None)
    if best:
        lines.extend(
            [
                "",
                "## Short Interpretation",
                "",
                f"- Best test RMSE in this group: `{best['run']}` with test_rmse={fmt(best.get('test_rmse'))}, test_mae={fmt(best.get('test_mae'))}.",
                "- Lower `best_val_rmse` is used for model selection during training; prediction CSV metrics are reported in the original value scale.",
                "- Prediction comparison figures use `horizon_step=1` as the time-axis snapshot to avoid overlapping multi-horizon forecasts being drawn as a misleading flattened row index.",
            ]
        )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def collect_run(summary_path: Path, output_root: Path, max_series_points: int) -> dict:
    group, run = infer_group_and_run(summary_path, output_root)
    run_dir = summary_path.parent
    group_dir = output_root / group
    summary = read_json(summary_path)
    variant, inferred_seed = strip_seed(run)
    seed = summary.get("seed", inferred_seed)
    run_config = load_run_config(run_dir, group_dir, run)

    history = load_history(run_dir)
    plot_training_curves(history, summary, run_dir / "loss_curves.png", run)

    row = {
        "group": group,
        "run": run,
        "variant": variant,
        "seed": seed,
        "model": infer_model_name(summary, run_config, run),
        "status": summary.get("status", ""),
        "best_epoch": summary.get("best_epoch", ""),
        "best_val_loss": summary.get("best_val_loss", ""),
        "best_val_rmse": summary.get("best_val_rmse", ""),
        "final_train_loss": summary.get("final_train_loss", ""),
        "final_val_loss": summary.get("final_val_loss", ""),
        "final_val_rmse": summary.get("final_val_rmse", ""),
        "history": history,
    }

    for split in ("val", "test"):
        pred_path = run_dir / f"best_model_{split}_predictions.csv"
        if not pred_path.exists():
            row[f"{split}_mae"] = summary.get(f"{split}_prediction_metrics", {}).get("mae", "")
            row[f"{split}_rmse"] = summary.get(f"{split}_prediction_metrics", {}).get("rmse", "")
            row[f"num_{split}_points"] = summary.get(f"{split}_prediction_metrics", {}).get("num_points", "")
            continue
        labels, preds, errors, pred_rows = load_predictions(pred_path)
        metadata: list[dict[str, str]] = []
        if pred_rows and "query_datetime" in pred_rows[0]:
            metadata = pred_rows
        else:
            metadata = reconstruct_prediction_metadata(run_config, split, labels.size)
            with_time_path = write_predictions_with_time(pred_path, pred_rows, metadata)
            if with_time_path is not None:
                row[f"{split}_predictions_with_time"] = str(with_time_path)
        metrics = plot_prediction_dashboard(
            labels,
            preds,
            errors,
            metadata,
            run_dir / f"best_model_{split}_prediction_comparison.png",
            f"{run} ({split})",
            max_series_points,
        )
        row[f"{split}_mae"] = metrics["mae"]
        row[f"{split}_rmse"] = metrics["rmse"]
        row[f"num_{split}_points"] = metrics["num_points"]
        row[f"{split}_time_axis"] = bool(metadata)

    return row


def main() -> None:
    args = parse_args()
    output_root = args.output_root.resolve()
    summary_paths = sorted(output_root.glob("**/training_summary.json"))
    if not summary_paths:
        raise FileNotFoundError(f"No training_summary.json files found under {output_root}")

    groups: dict[str, list[dict]] = defaultdict(list)
    for summary_path in summary_paths:
        row = collect_run(summary_path, output_root, args.max_series_points)
        groups[row["group"]].append(row)

    for group, rows in sorted(groups.items()):
        group_dir = output_root / group
        figure_dir = group_dir / "summary_figures"
        figure_dir.mkdir(parents=True, exist_ok=True)

        figures: list[Path] = []
        metric_specs = [
            ("test_rmse", "Test RMSE by Run"),
            ("test_mae", "Test MAE by Run"),
            ("best_val_rmse", "Best Validation RMSE by Run"),
        ]
        for metric_key, title in metric_specs:
            path = figure_dir / f"{metric_key}_by_run.png"
            if plot_metric_bars(rows, path, metric_key, title):
                figures.append(path)

            mean_path = figure_dir / f"{metric_key}_seed_mean.png"
            if plot_seed_mean_bars(rows, mean_path, metric_key, f"{title} (mean over seeds)"):
                figures.append(mean_path)

        overlay_path = figure_dir / "training_curves_by_run.png"
        if plot_group_training_overlay(rows, overlay_path):
            figures.append(overlay_path)

        write_group_tables(group, rows, group_dir, figures)

    print(f"Generated artifacts for {sum(len(rows) for rows in groups.values())} runs in {len(groups)} groups.")


if __name__ == "__main__":
    main()
