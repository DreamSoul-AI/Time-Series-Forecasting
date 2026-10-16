"""Compute last-value baselines for the full-precision uncapped O2O task.

For every valid O2O anchor, the strict baseline predicts every target-sensor
event in the next 30 minutes with that sensor's last event value from the
previous six hours.  Samples without such a context event are excluded from
the strict metric and reported through explicit sample/point coverage.

A full-coverage companion metric falls back to the target sensor's train-split
mean when the six-hour context has no target event.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from generate_6house_m2m_cap4_order_configs import HOUSES


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path("/root/autodl-tmp/casas_hh_ls_20120720_20130725_full_precision/splits")
OUTPUT_DIR = (
    PROJECT_ROOT
    / "output/exp_6house_o2o_uncapped_full_precision_20120720_20130725/baselines"
)
HISTORY_NS = 6 * 60 * 60 * 1_000_000_000
QUERY_NS = 30 * 60 * 1_000_000_000
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Events:
    timestamps_ns: np.ndarray
    sensors: np.ndarray
    values: np.ndarray


@dataclass(frozen=True)
class ErrorSums:
    points: int
    absolute: float
    squared: float

    @property
    def mae(self) -> float:
        return self.absolute / self.points if self.points else float("nan")

    @property
    def rmse(self) -> float:
        return (self.squared / self.points) ** 0.5 if self.points else float("nan")


def parse_datetime(values: pd.Series) -> pd.Series:
    try:
        return pd.to_datetime(values, format="mixed")
    except (TypeError, ValueError):
        return pd.to_datetime(values)


def load_events(path: Path) -> Events:
    df = pd.read_csv(path, usecols=["ts", "d_name", "d_value"])
    timestamps = parse_datetime(df["ts"])
    if timestamps.isna().any():
        raise ValueError(f"Unparseable timestamps in {path}: {int(timestamps.isna().sum())}")
    df = (
        df.assign(_ts=timestamps, _order=np.arange(len(df), dtype=np.int64))
        .sort_values(["_ts", "_order"], kind="mergesort")
        .reset_index(drop=True)
    )
    return Events(
        timestamps_ns=df["_ts"].to_numpy(dtype="datetime64[ns]").astype(np.int64, copy=False),
        sensors=df["d_name"].astype(str).to_numpy(),
        values=pd.to_numeric(df["d_value"], errors="coerce").fillna(0.0).to_numpy(np.float32),
    )


def sensors_in_all_splits(events_by_split: dict[str, Events]) -> list[str]:
    present = [set(events.sensors.tolist()) for events in events_by_split.values()]
    return sorted(set.intersection(*present))


def base_valid_anchors(events: Events, selected_sensors: list[str]) -> np.ndarray:
    times = events.timestamps_ns
    indices = np.arange(times.size, dtype=np.int64)
    selected = np.isin(events.sensors, np.asarray(selected_sensors, dtype=events.sensors.dtype))
    selected_indices = np.flatnonzero(selected)
    selected_times = times[selected_indices]
    context_left = np.searchsorted(selected_times, times - HISTORY_NS, side="left")
    context_right = np.searchsorted(selected_indices, indices, side="left")
    return (
        (times >= times[0] + HISTORY_NS)
        & (times <= times[-1] - QUERY_NS)
        & ((context_right - context_left) > 0)
    )


def interval_error_sums(
    predictions: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    target_values: np.ndarray,
) -> ErrorSums:
    counts = right - left
    points = int(counts.sum())
    if points == 0:
        return ErrorSums(points=0, absolute=0.0, squared=0.0)

    values64 = target_values.astype(np.float64, copy=False)
    prefix = np.concatenate(([0.0], np.cumsum(values64, dtype=np.float64)))
    prefix_sq = np.concatenate(([0.0], np.cumsum(values64 * values64, dtype=np.float64)))
    sums = prefix[right] - prefix[left]
    sums_sq = prefix_sq[right] - prefix_sq[left]
    pred64 = predictions.astype(np.float64, copy=False)
    squared = float(np.sum(sums_sq - 2.0 * pred64 * sums + counts * pred64 * pred64))

    absolute = 0.0
    for prediction in np.unique(pred64):
        mask = pred64 == prediction
        absolute_values = np.abs(values64 - prediction)
        prefix_abs = np.concatenate(
            ([0.0], np.cumsum(absolute_values, dtype=np.float64))
        )
        absolute += float(
            np.sum(prefix_abs[right[mask]] - prefix_abs[left[mask]])
        )
    return ErrorSums(points=points, absolute=absolute, squared=max(0.0, squared))


def evaluate_sensor(
    test_events: Events,
    base_valid: np.ndarray,
    sensor: str,
    train_mean: float,
    train_std: float,
) -> dict:
    times = test_events.timestamps_ns
    indices = np.arange(times.size, dtype=np.int64)
    target_indices = np.flatnonzero(test_events.sensors == sensor)
    target_times = times[target_indices]
    target_values = test_events.values[target_indices]

    query_left = np.searchsorted(target_times, times, side="right")
    query_right = np.searchsorted(target_times, times + QUERY_NS, side="right")
    query_counts = query_right - query_left
    model_valid = base_valid & (query_counts >= 1)

    previous_position = np.searchsorted(target_indices, indices, side="left") - 1
    safe_position = np.maximum(previous_position, 0)
    has_last = (
        (previous_position >= 0)
        & (target_times[safe_position] >= times - HISTORY_NS)
    )
    strict_valid = model_valid & has_last

    strict_positions = safe_position[strict_valid]
    strict_predictions = target_values[strict_positions]
    strict_errors = interval_error_sums(
        strict_predictions,
        query_left[strict_valid],
        query_right[strict_valid],
        target_values,
    )

    full_positions = safe_position[model_valid]
    full_predictions = target_values[full_positions].astype(np.float64)
    full_has_last = has_last[model_valid]
    full_predictions[~full_has_last] = train_mean
    full_errors = interval_error_sums(
        full_predictions,
        query_left[model_valid],
        query_right[model_valid],
        target_values,
    )

    total_samples = int(model_valid.sum())
    strict_samples = int(strict_valid.sum())
    return {
        "target_sensor": sensor,
        "train_mean": train_mean,
        "train_std": train_std,
        "total_samples": total_samples,
        "total_query_points": full_errors.points,
        "last_samples": strict_samples,
        "last_query_points": strict_errors.points,
        "sample_coverage": strict_samples / total_samples if total_samples else float("nan"),
        "point_coverage": strict_errors.points / full_errors.points if full_errors.points else float("nan"),
        "last_raw_mae": strict_errors.mae,
        "last_raw_rmse": strict_errors.rmse,
        "last_norm_mae": strict_errors.mae / train_std,
        "last_norm_rmse": strict_errors.rmse / train_std,
        "last_or_mean_raw_mae": full_errors.mae,
        "last_or_mean_raw_rmse": full_errors.rmse,
        "last_or_mean_norm_mae": full_errors.mae / train_std,
        "last_or_mean_norm_rmse": full_errors.rmse / train_std,
        "_strict_abs": strict_errors.absolute,
        "_strict_sq": strict_errors.squared,
        "_full_abs": full_errors.absolute,
        "_full_sq": full_errors.squared,
    }


def aggregate(rows: list[dict], label: str) -> dict:
    total_points = sum(int(row["total_query_points"]) for row in rows)
    strict_points = sum(int(row["last_query_points"]) for row in rows)
    total_samples = sum(int(row["total_samples"]) for row in rows)
    strict_samples = sum(int(row["last_samples"]) for row in rows)
    strict_abs = sum(float(row["_strict_abs"]) for row in rows)
    strict_sq = sum(float(row["_strict_sq"]) for row in rows)
    full_abs = sum(float(row["_full_abs"]) for row in rows)
    full_sq = sum(float(row["_full_sq"]) for row in rows)
    strict_norm_abs = sum(
        float(row["_strict_abs"]) / float(row["train_std"])
        for row in rows
    )
    strict_norm_sq = sum(
        float(row["_strict_sq"]) / float(row["train_std"]) ** 2
        for row in rows
    )
    full_norm_abs = sum(
        float(row["_full_abs"]) / float(row["train_std"])
        for row in rows
    )
    full_norm_sq = sum(
        float(row["_full_sq"]) / float(row["train_std"]) ** 2
        for row in rows
    )
    return {
        "scope": label,
        "devices": len(rows),
        "total_samples": total_samples,
        "last_samples": strict_samples,
        "sample_coverage": strict_samples / total_samples,
        "total_query_points": total_points,
        "last_query_points": strict_points,
        "point_coverage": strict_points / total_points,
        "last_pooled_raw_mae": strict_abs / strict_points,
        "last_pooled_raw_rmse": (strict_sq / strict_points) ** 0.5,
        "last_pooled_norm_mae": strict_norm_abs / strict_points,
        "last_pooled_norm_rmse": (strict_norm_sq / strict_points) ** 0.5,
        "last_or_mean_pooled_raw_mae": full_abs / total_points,
        "last_or_mean_pooled_raw_rmse": (full_sq / total_points) ** 0.5,
        "last_or_mean_pooled_norm_mae": full_norm_abs / total_points,
        "last_or_mean_pooled_norm_rmse": (full_norm_sq / total_points) ** 0.5,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for house, prefix in HOUSES.items():
        events_by_split = {
            split: load_events(DATA_DIR / f"{prefix}_{split}.csv")
            for split in SPLITS
        }
        devices = sensors_in_all_splits(events_by_split)
        train = events_by_split["train"]
        test = events_by_split["test"]
        base_valid = base_valid_anchors(test, devices)

        for sensor in devices:
            train_values = train.values[train.sensors == sensor].astype(np.float32, copy=False)
            train_mean = float(train_values.mean())
            train_std = float(train_values.std())
            if not np.isfinite(train_std) or train_std < 1e-8:
                train_std = 1.0
            row = evaluate_sensor(test, base_valid, sensor, train_mean, train_std)
            row = {"house": house, **row}
            rows.append(row)

    private_fields = {"_strict_abs", "_strict_sq", "_full_abs", "_full_sq"}
    public_fields = [field for field in rows[0] if field not in private_fields]
    per_device_path = OUTPUT_DIR / "last_value_test_per_device.csv"
    with per_device_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=public_fields)
        writer.writeheader()
        writer.writerows(
            {key: value for key, value in row.items() if key not in private_fields}
            for row in rows
        )

    aggregate_rows = [
        aggregate([row for row in rows if row["house"] == house], house)
        for house in HOUSES
    ]
    aggregate_rows.append(aggregate(rows, "ALL"))
    aggregate_path = OUTPUT_DIR / "last_value_test_aggregate.csv"
    with aggregate_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(aggregate_rows[0]))
        writer.writeheader()
        writer.writerows(aggregate_rows)

    print(f"Per-device: {per_device_path}")
    print(f"Aggregate:  {aggregate_path}")
    print()
    display_columns = [
        "scope",
        "devices",
        "point_coverage",
        "last_pooled_norm_mae",
        "last_pooled_norm_rmse",
        "last_or_mean_pooled_norm_mae",
        "last_or_mean_pooled_norm_rmse",
    ]
    print(pd.DataFrame(aggregate_rows)[display_columns].to_string(index=False))


if __name__ == "__main__":
    main()
