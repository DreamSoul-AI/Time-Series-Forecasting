"""Summarize pooled test metrics for the hh101 M2M history ablation."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from generate_hh101_m2m_mahv_history_ablation_configs import EXP_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-dir", type=Path, default=EXP_DIR)
    parser.add_argument("--allow-missing", action="store_true")
    return parser.parse_args()


def pooled_prediction_metrics(
    predictions_path: Path,
    per_device_stats: dict[str, dict[str, float]],
) -> dict[str, float | int]:
    original_sse = 0.0
    original_sae = 0.0
    normalized_sse = 0.0
    normalized_sae = 0.0
    num_points = 0

    for chunk in pd.read_csv(
        predictions_path,
        usecols=["device_name", "error"],
        chunksize=500_000,
    ):
        errors = pd.to_numeric(chunk["error"], errors="raise").to_numpy(np.float64)
        stds = chunk["device_name"].map(
            {name: float(stats["std"]) for name, stats in per_device_stats.items()}
        )
        if stds.isna().any():
            missing = sorted(chunk.loc[stds.isna(), "device_name"].astype(str).unique())
            raise KeyError(f"Missing train standard deviations for devices: {missing}")
        scale = stds.to_numpy(np.float64)
        if np.any(~np.isfinite(scale)) or np.any(scale <= 0):
            raise ValueError("All per-device train standard deviations must be positive")

        normalized_errors = errors / scale
        original_sse += float(np.square(errors).sum())
        original_sae += float(np.abs(errors).sum())
        normalized_sse += float(np.square(normalized_errors).sum())
        normalized_sae += float(np.abs(normalized_errors).sum())
        num_points += int(errors.size)

    if num_points == 0:
        raise ValueError(f"No prediction points in {predictions_path}")
    return {
        "num_points": num_points,
        "pooled_original_rmse": math.sqrt(original_sse / num_points),
        "pooled_original_mae": original_sae / num_points,
        "pooled_normalized_rmse": math.sqrt(normalized_sse / num_points),
        "pooled_normalized_mae": normalized_sae / num_points,
    }


def summarize(experiment_dir: Path, allow_missing: bool) -> list[dict]:
    manifest_path = experiment_dir / "manifest.csv"
    with manifest_path.open(newline="", encoding="utf-8") as fh:
        manifest = list(csv.DictReader(fh))

    rows: list[dict] = []
    for item in sorted(manifest, key=lambda row: int(row["history_hours"])):
        output_dir = Path(item["output_dir"])
        summary_path = output_dir / "training_summary.json"
        predictions_path = output_dir / "best_model_test_predictions.csv"
        if not summary_path.exists() or not predictions_path.exists():
            if not allow_missing:
                raise FileNotFoundError(
                    f"Incomplete run for {item['history_hours']}h: {output_dir}"
                )
            rows.append(
                {
                    "history_hours": int(item["history_hours"]),
                    "status": "missing",
                    "run_name": item["run_name"],
                    "source": item["source"],
                }
            )
            continue

        with summary_path.open(encoding="utf-8") as fh:
            summary = json.load(fh)
        normalization = summary.get("normalization", {})
        if normalization.get("mode") != "per_device":
            raise ValueError(f"Expected per-device normalization in {summary_path}")
        metrics = pooled_prediction_metrics(
            predictions_path,
            normalization["per_device_stats"],
        )
        rows.append(
            {
                "history_hours": int(item["history_hours"]),
                "status": "completed",
                "run_name": item["run_name"],
                "source": item["source"],
                "regression_loss": summary.get("regression_loss"),
                "best_epoch": summary.get("best_epoch"),
                "best_val_rmse": summary.get("best_val_rmse"),
                **metrics,
            }
        )

    csv_path = experiment_dir / "history_ablation_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        fieldnames = list(rows[0])
        for row in rows[1:]:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    json_path = experiment_dir / "history_ablation_summary.json"
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2, ensure_ascii=False)
    return rows


def main() -> None:
    args = parse_args()
    rows = summarize(args.experiment_dir.resolve(), args.allow_missing)
    print(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
