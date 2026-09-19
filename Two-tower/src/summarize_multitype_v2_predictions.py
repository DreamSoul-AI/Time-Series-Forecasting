"""Summarize aligned Protocol v2 prediction CSVs across models.

Reports pooled and macro normalized metrics, device-function breakdowns, and
five-minute horizon bins.  All input CSVs must use the standard
``save_prediction_artifacts`` schema.

Example:
  python src/summarize_multitype_v2_predictions.py \
    --config config_hh105_multitype_v2_m2m_uncapped_query_full.yml \
    --run MAHV=output/.../best_model_test_predictions.csv \
    --run Last=output/.../last_predictions.csv \
    --output-dir output/.../comparison
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train import create_data_module, prepare_runtime_paths


FUNCTIONS = ("light", "temperature", "motion", "motion_area", "door", "lamp", "other")
HORIZON_BINS_SEC = tuple(range(0, 1801, 300))


def device_function(device_name: str) -> str:
    name = str(device_name)
    if name.startswith("MA"):
        return "motion_area"
    if name.startswith("LS"):
        return "light"
    if name.startswith("T"):
        return "temperature"
    if name.startswith("M"):
        return "motion"
    if name.startswith("D"):
        return "door"
    if name.startswith("L"):
        return "lamp"
    return "other"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        metavar="NAME=CSV",
        help="May be supplied multiple times.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def parse_runs(values: list[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"--run must be NAME=CSV, got {value!r}")
        name, raw_path = value.split("=", 1)
        if not name or name in result:
            raise ValueError(f"Run name must be unique and nonempty: {name!r}")
        result[name] = Path(raw_path)
    return result


def metric(error: np.ndarray) -> dict[str, float | int]:
    return {
        "n": int(error.size),
        "nrmse": float(np.sqrt(np.mean(error**2))),
        "nmae": float(np.mean(np.abs(error))),
    }


def config_stats(config_path: Path) -> dict[str, tuple[float, float]]:
    with config_path.open(encoding="utf-8") as handle:
        config = prepare_runtime_paths(yaml.safe_load(handle))
    module = create_data_module(config)
    module.setup()
    return module.value_stats_by_sensor


def normalize_frame(frame: pd.DataFrame, stats: dict[str, tuple[float, float]]) -> pd.DataFrame:
    required = {"device_name", "label", "prediction", "horizon_sec"}
    missing = required - set(frame.columns)
    if missing:
        raise KeyError(f"prediction CSV is missing columns: {sorted(missing)}")
    result = frame.copy()
    result["device_name"] = result["device_name"].astype(str)
    result["device_type"] = result["device_name"].map(device_function)
    means = result["device_name"].map(lambda name: stats.get(name, (0.0, 1.0))[0]).astype(float)
    stds = result["device_name"].map(lambda name: stats.get(name, (0.0, 1.0))[1]).astype(float)
    stds = stds.clip(lower=1e-8)
    result["normalized_error"] = (result["prediction"] - result["label"]) / stds
    result["horizon_bin_start_sec"] = np.minimum(
        (result["horizon_sec"].clip(lower=0) // 300).astype(int) * 300,
        1500,
    )
    return result


def summarize_run(name: str, frame: pd.DataFrame) -> tuple[dict, list[dict], list[dict], list[dict]]:
    pooled = metric(frame["normalized_error"].to_numpy())
    per_device_rows = []
    for device, group in frame.groupby("device_name", sort=True):
        row = {"run": name, "device_name": device, "device_type": group["device_type"].iat[0]}
        row.update(metric(group["normalized_error"].to_numpy()))
        per_device_rows.append(row)
    per_device = pd.DataFrame(per_device_rows)
    macro = {
        "macro_nrmse": float(per_device["nrmse"].mean()),
        "macro_nmae": float(per_device["nmae"].mean()),
        "devices": int(len(per_device)),
    }
    overall = {"run": name, **pooled, **macro}

    type_rows = []
    for device_type, group in per_device.groupby("device_type", sort=True):
        point_group = frame[frame["device_type"] == device_type]
        type_rows.append(
            {
                "run": name,
                "device_type": device_type,
                "devices": int(len(group)),
                "macro_nrmse": float(group["nrmse"].mean()),
                "macro_nmae": float(group["nmae"].mean()),
                "pooled_nrmse": metric(point_group["normalized_error"].to_numpy())["nrmse"],
                "pooled_nmae": metric(point_group["normalized_error"].to_numpy())["nmae"],
                "n": int(len(point_group)),
            }
        )

    horizon_rows = []
    for start in range(0, 1800, 300):
        group = frame[frame["horizon_bin_start_sec"] == start]
        if group.empty:
            continue
        row = {"run": name, "horizon_start_sec": start, "horizon_end_sec": start + 300}
        row.update(metric(group["normalized_error"].to_numpy()))
        horizon_rows.append(row)
    return overall, per_device_rows, type_rows, horizon_rows


def validate_alignment(frames: dict[str, pd.DataFrame]) -> None:
    reference_name, reference = next(iter(frames.items()))
    columns = ["query_time", "device_id", "device_name", "horizon_sec", "label"]
    if not set(columns).issubset(reference.columns):
        return
    reference_values = reference[columns].to_numpy()
    for name, frame in list(frames.items())[1:]:
        if len(frame) != len(reference) or not set(columns).issubset(frame.columns):
            raise ValueError(f"{name} predictions are not aligned with {reference_name}")
        if not np.allclose(
            frame[["query_time", "device_id", "horizon_sec", "label"]].to_numpy(float),
            reference[["query_time", "device_id", "horizon_sec", "label"]].to_numpy(float),
            equal_nan=True,
        ) or not np.array_equal(frame["device_name"].to_numpy(), reference["device_name"].to_numpy()):
            raise ValueError(f"{name} target rows differ from {reference_name}")


def plot_horizon(horizon: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for run, group in horizon.groupby("run", sort=True):
        ax.plot(
            group["horizon_end_sec"] / 60.0,
            group["nrmse"],
            marker="o",
            linewidth=1.8,
            label=run,
        )
    ax.set_title("Normalized RMSE by Forecast Horizon")
    ax.set_xlabel("Horizon-bin end (minutes)")
    ax.set_ylabel("Pooled normalized RMSE")
    ax.set_xticks(np.arange(5, 31, 5))
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    runs = parse_runs(args.run)
    stats = config_stats(args.config)
    frames = {
        name: normalize_frame(pd.read_csv(path), stats)
        for name, path in runs.items()
    }
    validate_alignment(frames)

    overall_rows: list[dict] = []
    per_device_rows: list[dict] = []
    type_rows: list[dict] = []
    horizon_rows: list[dict] = []
    for name, frame in frames.items():
        overall, per_device, by_type, horizon = summarize_run(name, frame)
        overall_rows.append(overall)
        per_device_rows.extend(per_device)
        type_rows.extend(by_type)
        horizon_rows.extend(horizon)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    overall_frame = pd.DataFrame(overall_rows).sort_values("run")
    per_device_frame = pd.DataFrame(per_device_rows).sort_values(["run", "device_name"])
    type_frame = pd.DataFrame(type_rows).sort_values(["run", "device_type"])
    horizon_frame = pd.DataFrame(horizon_rows).sort_values(["run", "horizon_start_sec"])
    overall_frame.to_csv(args.output_dir / "overall_metrics.csv", index=False)
    per_device_frame.to_csv(args.output_dir / "per_device_metrics.csv", index=False)
    type_frame.to_csv(args.output_dir / "per_type_metrics.csv", index=False)
    horizon_frame.to_csv(args.output_dir / "horizon_metrics.csv", index=False)
    plot_horizon(horizon_frame, args.output_dir / "horizon_nrmse.png")
    summary = {
        "runs": overall_frame.to_dict(orient="records"),
        "output_dir": str(args.output_dir),
        "alignment_validated": True,
        "horizon_bins_sec": list(HORIZON_BINS_SEC),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
