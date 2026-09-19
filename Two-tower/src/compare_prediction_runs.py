from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from train import create_data_module, prepare_runtime_paths


def _read_config(path: Path) -> dict:
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload.get("config", payload)
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _metadata_from_config(config_path: Path, split: str, expected_rows: int) -> pd.DataFrame:
    cfg = prepare_runtime_paths(_read_config(config_path))
    data_module = create_data_module(cfg)
    data_module.setup()
    dataset = getattr(data_module, f"{split}_dataset")
    if dataset is None:
        raise RuntimeError(f"{split} dataset is not initialized.")

    query_times = []
    device_ids = []
    horizons = []
    horizon_steps = []
    sample_ids = []
    for sample_id in range(len(dataset)):
        sample = dataset[sample_id]
        q_time = sample["query_time"].numpy().reshape(-1)
        q_sensor = sample["query_sensor"].numpy().reshape(-1)
        anchor_time = float(sample["anchor_time"].item())
        query_times.extend(q_time.tolist())
        device_ids.extend(q_sensor.astype(int).tolist())
        horizons.extend((q_time - anchor_time).tolist())
        horizon_steps.extend(list(range(q_time.shape[0])))
        sample_ids.extend([sample_id] * q_time.shape[0])

    if len(query_times) != expected_rows:
        raise ValueError(
            f"metadata rows {len(query_times)} != prediction rows {expected_rows} for {config_path}"
        )

    id_to_name = {idx: name for name, idx in (data_module.sensor_vocab or {}).items()}
    return pd.DataFrame(
        {
            "query_time": query_times,
            "device_id": device_ids,
            "device_name": [id_to_name.get(int(device_id), "") for device_id in device_ids],
            "horizon_sec": horizons,
            "horizon_step": horizon_steps,
            "sample_id": sample_ids,
        }
    )


def _load_run(name: str, csv_path: Path, config_path: Path | None, split: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = {"label", "prediction"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"{csv_path} missing columns: {sorted(missing)}")

    if "query_time" not in df.columns or df["query_time"].isna().all():
        if config_path is None:
            raise ValueError(f"{csv_path} has no query_time; --config is required for {name}.")
        metadata = _metadata_from_config(config_path, split=split, expected_rows=len(df))
        for column in metadata.columns:
            df[column] = metadata[column].to_numpy()
    elif "horizon_step" not in df.columns:
        pred_len = int(df.groupby(df.index // 4).size().iloc[0]) if len(df) >= 4 else 1
        df["horizon_step"] = np.arange(len(df)) % pred_len
        df["sample_id"] = np.arange(len(df)) // pred_len

    if "error" not in df.columns:
        df["error"] = df["prediction"] - df["label"]
    if "abs_error" not in df.columns:
        df["abs_error"] = df["error"].abs()

    df["run"] = name
    return df


def _plot_time_overlay(runs: dict[str, pd.DataFrame], output_path: Path, title: str, max_points: int, tail: bool) -> None:
    reference = next(iter(runs.values())).sort_values("query_time").reset_index(drop=True)
    if tail:
        selected_index = reference.index[-max_points:]
        window_name = f"Last {len(selected_index)} Query Points"
    else:
        selected_index = reference.index[:max_points]
        window_name = f"First {len(selected_index)} Query Points"

    x_axis = reference.loc[selected_index, "query_time"].to_numpy()
    label = reference.loc[selected_index, "label"].to_numpy()

    fig, ax = plt.subplots(1, 1, figsize=(16, 6))
    ax.plot(x_axis, label, label="Label", color="black", linewidth=2.2)
    for name, df in runs.items():
        ordered = df.sort_values("query_time").reset_index(drop=True)
        ax.plot(
            x_axis,
            ordered.loc[selected_index, "prediction"].to_numpy(),
            label=name,
            linewidth=1.6,
            alpha=0.9,
        )

    ax.set_title(f"{title} | {window_name}")
    ax.set_xlabel("Query Time (sec from split start)")
    ax.set_ylabel("Value")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_horizon_error(combined: pd.DataFrame, output_path: Path, title: str) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(11, 5))
    for name, group in combined.groupby("run"):
        bins = min(20, max(4, int(np.sqrt(group["horizon_sec"].nunique()))))
        edges = np.linspace(group["horizon_sec"].min(), group["horizon_sec"].max(), bins + 1)
        centers = (edges[:-1] + edges[1:]) / 2.0
        means = []
        for left, right in zip(edges[:-1], edges[1:]):
            bucket = group[(group["horizon_sec"] >= left) & (group["horizon_sec"] <= right)]
            means.append(bucket["abs_error"].mean() if not bucket.empty else np.nan)
        ax.plot(centers, means, marker="o", linewidth=1.6, label=name)
    ax.set_title(f"{title} | MAE by Horizon")
    ax.set_xlabel("Horizon (sec)")
    ax.set_ylabel("Absolute Error")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_scatter(combined: pd.DataFrame, output_path: Path, title: str) -> None:
    fig, axes = plt.subplots(1, combined["run"].nunique(), figsize=(5.5 * combined["run"].nunique(), 5), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    lower = float(min(combined["label"].min(), combined["prediction"].min()))
    upper = float(max(combined["label"].max(), combined["prediction"].max()))
    for ax, (name, group) in zip(axes, combined.groupby("run")):
        ax.scatter(group["label"], group["prediction"], s=8, alpha=0.18)
        ax.plot([lower, upper], [lower, upper], "r--", linewidth=1.3)
        ax.set_title(name)
        ax.set_xlabel("Label")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Prediction")
    fig.suptitle(f"{title} | Prediction vs Label")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _write_metrics(combined: pd.DataFrame, output_dir: Path) -> None:
    rows = []
    lag_rows = []
    horizon_rows = []
    for name, group in combined.groupby("run"):
        ordered = group.sort_values("query_time").reset_index(drop=True)
        label = ordered["label"].to_numpy(np.float64)
        pred = ordered["prediction"].to_numpy(np.float64)
        error = pred - label
        by_sample = ordered.groupby("sample_id")
        pred_range = by_sample["prediction"].max() - by_sample["prediction"].min()
        label_range = by_sample["label"].max() - by_sample["label"].min()
        rows.append(
            {
                "run": name,
                "n": len(group),
                "mae": float(np.mean(np.abs(error))),
                "rmse": float(np.sqrt(np.mean(error**2))),
                "bias": float(np.mean(error)),
                "label_std": float(np.std(label)),
                "pred_std": float(np.std(pred)),
                "pred_to_label_std_ratio": float(np.std(pred) / max(np.std(label), 1e-8)),
                "mean_prediction": float(np.mean(pred)),
                "mean_label": float(np.mean(label)),
                "mean_within_sample_pred_range": float(pred_range.mean()),
                "mean_within_sample_label_range": float(label_range.mean()),
            }
        )
        for shift in range(-20, 21):
            if shift < 0:
                corr = _safe_corr(pred[-shift:], label[:shift])
            elif shift > 0:
                corr = _safe_corr(pred[:-shift], label[shift:])
            else:
                corr = _safe_corr(pred, label)
            lag_rows.append({"run": name, "label_shift_events": shift, "corr": corr})
        for step, step_group in group.groupby("horizon_step"):
            step_error = step_group["prediction"].to_numpy() - step_group["label"].to_numpy()
            horizon_rows.append(
                {
                    "run": name,
                    "horizon_step": int(step),
                    "mean_horizon_sec": float(step_group["horizon_sec"].mean()),
                    "mae": float(np.mean(np.abs(step_error))),
                    "rmse": float(np.sqrt(np.mean(step_error**2))),
                }
            )

    pd.DataFrame(rows).to_csv(output_dir / "metrics_summary.csv", index=False)
    pd.DataFrame(lag_rows).to_csv(output_dir / "lag_correlation.csv", index=False)
    pd.DataFrame(horizon_rows).to_csv(output_dir / "horizon_step_metrics.csv", index=False)


def _parse_run_arg(value: str) -> tuple[str, Path, Path | None]:
    parts = value.split("=", 2)
    if len(parts) < 2:
        raise argparse.ArgumentTypeError("run must be name=csv_path or name=csv_path=config_path")
    name = parts[0]
    csv_path = Path(parts[1])
    config_path = Path(parts[2]) if len(parts) == 3 and parts[2] else None
    return name, csv_path, config_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare prediction CSVs on real query time.")
    parser.add_argument("--run", action="append", required=True, type=_parse_run_arg)
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--title", default="Prediction Comparison")
    parser.add_argument("--max_points", type=int, default=800)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    runs = {
        name: _load_run(name, csv_path, config_path, args.split)
        for name, csv_path, config_path in args.run
    }
    combined = pd.concat(runs.values(), ignore_index=True)
    combined.to_csv(output_dir / f"{args.split}_combined_predictions.csv", index=False)

    _plot_time_overlay(runs, output_dir / f"{args.split}_time_overlay_first.png", args.title, args.max_points, tail=False)
    _plot_time_overlay(runs, output_dir / f"{args.split}_time_overlay_last.png", args.title, args.max_points, tail=True)
    _plot_horizon_error(combined, output_dir / f"{args.split}_horizon_error.png", args.title)
    _plot_scatter(combined, output_dir / f"{args.split}_scatter.png", args.title)
    _write_metrics(combined, output_dir)

    print(json.dumps({"output_dir": str(output_dir), "runs": list(runs)}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
