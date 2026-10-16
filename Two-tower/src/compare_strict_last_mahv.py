"""Compare strict six-hour last-value and completed MAHV runs on identical points."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from compute_o2o_last_value_baseline import (
    DATA_DIR,
    HISTORY_NS,
    OUTPUT_DIR,
    PROJECT_ROOT,
    QUERY_NS,
    SPLITS,
    base_valid_anchors,
    load_events,
    sensors_in_all_splits,
)
from generate_6house_m2m_cap4_order_configs import HOUSES


EXP_DIR = (
    PROJECT_ROOT
    / "output/exp_6house_o2o_uncapped_full_precision_20120720_20130725"
)


def strict_point_mask_and_labels(test, selected_sensors: list[str], sensor: str):
    times = test.timestamps_ns
    indices = np.arange(times.size, dtype=np.int64)
    target_indices = np.flatnonzero(test.sensors == sensor)
    target_times = times[target_indices]
    target_values = test.values[target_indices]

    query_left = np.searchsorted(target_times, times, side="right")
    query_right = np.searchsorted(target_times, times + QUERY_NS, side="right")
    query_counts = query_right - query_left
    model_valid = base_valid_anchors(test, selected_sensors) & (query_counts >= 1)

    previous_position = np.searchsorted(target_indices, indices, side="left") - 1
    safe_position = np.maximum(previous_position, 0)
    has_last = (
        (previous_position >= 0)
        & (target_times[safe_position] >= times - HISTORY_NS)
    )

    valid_indices = np.flatnonzero(model_valid)
    counts = query_counts[valid_indices]
    strict_mask = np.repeat(has_last[valid_indices], counts)
    total_points = int(counts.sum())
    query_positions = np.empty(total_points, dtype=np.int64)
    cursor = 0
    for left, right in zip(query_left[valid_indices], query_right[valid_indices]):
        length = int(right - left)
        query_positions[cursor : cursor + length] = np.arange(left, right, dtype=np.int64)
        cursor += length
    if cursor != total_points:
        raise AssertionError(f"Query expansion mismatch: {cursor} != {total_points}")
    return strict_mask, target_values[query_positions]


def completed_mahv_runs() -> list[Path]:
    return sorted(
        summary.parent
        for summary in EXP_DIR.glob("hh*_time_MAHV_o2o_*_nocap_fp_seed2/training_summary.json")
    )


def main() -> None:
    baseline_path = OUTPUT_DIR / "last_value_test_per_device.csv"
    if not baseline_path.exists():
        raise FileNotFoundError(
            f"Run compute_o2o_last_value_baseline.py first: {baseline_path}"
        )
    with baseline_path.open(newline="", encoding="utf-8") as fh:
        baseline = {
            (row["house"], row["target_sensor"]): row
            for row in csv.DictReader(fh)
        }

    events_cache = {}
    devices_cache = {}
    rows = []
    for run_dir in completed_mahv_runs():
        config_path = EXP_DIR / "configs" / f"{run_dir.name}.yml"
        with config_path.open(encoding="utf-8") as fh:
            config = yaml.safe_load(fh)
        house = str(config["control"]["subset"]).split("-", 1)[0]
        sensor = str(config["task"]["target_sensor"])
        prefix = HOUSES[house]

        if house not in events_cache:
            events_by_split = {
                split: load_events(DATA_DIR / f"{prefix}_{split}.csv")
                for split in SPLITS
            }
            events_cache[house] = events_by_split
            devices_cache[house] = sensors_in_all_splits(events_by_split)
        test = events_cache[house]["test"]
        strict_mask, expected_labels = strict_point_mask_and_labels(
            test,
            devices_cache[house],
            sensor,
        )

        predictions_path = run_dir / "best_model_test_predictions.csv"
        predictions = pd.read_csv(
            predictions_path,
            usecols=["label", "prediction"],
            dtype=np.float64,
        )
        if len(predictions) != strict_mask.size:
            raise AssertionError(
                f"{run_dir.name}: prediction rows {len(predictions)} != expected {strict_mask.size}"
            )
        saved_labels = predictions["label"].to_numpy(np.float64)
        if not np.allclose(saved_labels, expected_labels, rtol=0.0, atol=5e-6):
            max_delta = float(np.max(np.abs(saved_labels - expected_labels)))
            raise AssertionError(f"{run_dir.name}: label ordering mismatch, max delta={max_delta}")

        labels = saved_labels[strict_mask]
        predicted = predictions["prediction"].to_numpy(np.float64)[strict_mask]
        error = predicted - labels
        raw_mae = float(np.mean(np.abs(error)))
        raw_rmse = float(np.sqrt(np.mean(error * error)))
        base = baseline[(house, sensor)]
        train_std = float(base["train_std"])
        with (run_dir / "training_summary.json").open(encoding="utf-8") as fh:
            summary = json.load(fh)

        rows.append(
            {
                "house": house,
                "target_sensor": sensor,
                "best_epoch": int(summary["best_epoch"]),
                "all_test_query_points": int(strict_mask.size),
                "strict_query_points": int(strict_mask.sum()),
                "strict_point_coverage": float(strict_mask.mean()),
                "baseline_norm_mae_loss": float(base["last_norm_mae"]),
                "mahv_norm_mae_loss": raw_mae / train_std,
                "baseline_norm_rmse": float(base["last_norm_rmse"]),
                "mahv_norm_rmse": raw_rmse / train_std,
                "baseline_raw_mae_loss": float(base["last_raw_mae"]),
                "mahv_raw_mae_loss": raw_mae,
                "baseline_raw_rmse": float(base["last_raw_rmse"]),
                "mahv_raw_rmse": raw_rmse,
            }
        )

    if not rows:
        raise RuntimeError("No completed MAHV runs found")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "strict_last_vs_completed_mahv.csv"
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    weights = np.asarray([row["strict_query_points"] for row in rows], dtype=np.float64)
    pooled = {
        "completed_runs": len(rows),
        "strict_query_points": int(weights.sum()),
        "baseline_norm_mae_loss": float(
            np.average([row["baseline_norm_mae_loss"] for row in rows], weights=weights)
        ),
        "mahv_norm_mae_loss": float(
            np.average([row["mahv_norm_mae_loss"] for row in rows], weights=weights)
        ),
        "baseline_norm_rmse": float(
            np.sqrt(
                np.average(
                    np.square([row["baseline_norm_rmse"] for row in rows]),
                    weights=weights,
                )
            )
        ),
        "mahv_norm_rmse": float(
            np.sqrt(
                np.average(
                    np.square([row["mahv_norm_rmse"] for row in rows]),
                    weights=weights,
                )
            )
        ),
    }
    pooled_path = OUTPUT_DIR / "strict_last_vs_completed_mahv_pooled.csv"
    with pooled_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(pooled))
        writer.writeheader()
        writer.writerow(pooled)

    columns = [
        "house",
        "target_sensor",
        "strict_query_points",
        "strict_point_coverage",
        "baseline_norm_mae_loss",
        "mahv_norm_mae_loss",
        "baseline_norm_rmse",
        "mahv_norm_rmse",
    ]
    print(pd.DataFrame(rows)[columns].to_string(index=False))
    print()
    print(pd.DataFrame([pooled]).to_string(index=False))
    print(f"Per-device: {output_path}")
    print(f"Pooled:     {pooled_path}")


if __name__ == "__main__":
    main()
