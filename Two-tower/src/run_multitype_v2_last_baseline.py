"""Evaluate the per-device Last baseline on an event-query protocol.

For every future query event, the prediction is the latest context value from
the same device.  If the device has no observation inside the retained context,
the normalized training mean (zero) is used and the fallback is reported.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from prediction_comparison import save_prediction_artifacts
from train import create_data_module, prepare_runtime_paths


PROJECT_ROOT = Path("/root/Smart-Home-Assistant-pushu/Two-tower")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prefix", default="last")
    return parser.parse_args()


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return prepare_runtime_paths(yaml.safe_load(handle))


def latest_by_device(
    context_sensor: np.ndarray,
    context_value: np.ndarray,
    context_time: np.ndarray,
) -> dict[int, float]:
    latest: dict[int, tuple[float, float]] = {}
    for sensor, value, timestamp in zip(context_sensor, context_value, context_time):
        sensor_id = int(sensor)
        observed = latest.get(sensor_id)
        if observed is None or timestamp >= observed[0]:
            latest[sensor_id] = (float(timestamp), float(value[0]))
    return {sensor_id: value for sensor_id, (_, value) in latest.items()}


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    data_module = create_data_module(cfg)
    data_module.setup()
    dataset = getattr(data_module, f"{args.split}_dataset")
    if dataset is None:
        raise RuntimeError(f"{args.split} dataset was not initialized")

    normalized_predictions: list[float] = []
    normalized_labels: list[float] = []
    device_ids: list[int] = []
    query_times: list[float] = []
    horizons: list[float] = []
    fallback_points = 0

    for sample_index in range(len(dataset)):
        sample = dataset[sample_index]
        latest = latest_by_device(
            sample["context_sensor"].numpy(),
            sample["context_value"].numpy(),
            sample["context_time"].numpy(),
        )
        anchor_time = float(sample["anchor_time"].item())
        query_sensor = sample["query_sensor"].numpy()
        query_time = sample["query_time"].numpy()
        target = sample["target_reg"].numpy().reshape(-1)
        valid = sample["mask_reg"].numpy().astype(bool)

        for sensor, timestamp, label, is_valid in zip(
            query_sensor, query_time, target, valid
        ):
            if not is_valid:
                continue
            sensor_id = int(sensor)
            prediction = latest.get(sensor_id, 0.0)
            fallback_points += int(sensor_id not in latest)
            normalized_predictions.append(prediction)
            normalized_labels.append(float(label))
            device_ids.append(sensor_id)
            query_times.append(float(timestamp))
            horizons.append(float(timestamp - anchor_time))

    norm_pred = np.asarray(normalized_predictions, dtype=np.float32)
    norm_label = np.asarray(normalized_labels, dtype=np.float32)
    ids = np.asarray(device_ids, dtype=np.int64)
    raw_pred = data_module.inverse_transform_values(norm_pred, ids).reshape(-1)
    raw_label = data_module.inverse_transform_values(norm_label, ids).reshape(-1)
    id_to_name = {idx: name for name, idx in (data_module.sensor_vocab or {}).items()}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    artifact = save_prediction_artifacts(
        predictions=raw_pred,
        labels=raw_label,
        output_dir=args.output_dir,
        prefix=args.prefix,
        title=f"Last baseline on {args.split}",
        query_times=query_times,
        device_ids=device_ids,
        horizons=horizons,
        device_names=id_to_name,
    )
    norm_diff = norm_pred - norm_label
    summary = {
        "model": "Last",
        "split": args.split,
        "source_config": str(args.config),
        "prediction_csv": artifact["csv"],
        "num_points": int(norm_diff.size),
        "fallback_to_train_mean_points": int(fallback_points),
        "fallback_to_train_mean_pct": float(100.0 * fallback_points / max(1, norm_diff.size)),
        "normalized_metrics": {
            "rmse": float(np.sqrt(np.mean(norm_diff**2))),
            "mae": float(np.mean(np.abs(norm_diff))),
        },
        "raw_metrics": {"rmse": artifact["rmse"], "mae": artifact["mae"]},
    }
    (args.output_dir / f"{args.prefix}_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
