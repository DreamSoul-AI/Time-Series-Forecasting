from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _as_flat_array(values: Iterable | None, dtype=np.float32) -> np.ndarray | None:
    if values is None:
        return None
    return np.asarray(list(values), dtype=dtype).reshape(-1)


def _require_same_length(name: str, values: np.ndarray | None, expected: int) -> None:
    if values is not None and values.size != expected:
        raise ValueError(f"{name} 数量 {values.size} 与 predictions 数量 {expected} 不一致。")


def _format_float(value: float | np.floating | None) -> str:
    if value is None:
        return ""
    value = float(value)
    if not np.isfinite(value):
        return ""
    return f"{value:.6f}"


def _select_device_ids(device_ids: np.ndarray | None, limit: int = 4) -> list[int | None]:
    if device_ids is None:
        return [None]
    valid = device_ids[np.isfinite(device_ids)]
    if valid.size == 0:
        return [None]
    unique, counts = np.unique(valid.astype(np.int64), return_counts=True)
    order = np.argsort(counts)[::-1]
    return [int(unique[i]) for i in order[:limit]]


def _device_title(device_id: int | None, device_names: dict[int, str] | None) -> str:
    if device_id is None:
        return "All Devices"
    if device_names and device_id in device_names:
        return f"{device_names[device_id]} (id={device_id})"
    return f"device_id={device_id}"


def _plot_time_by_device(
    trues: np.ndarray,
    preds: np.ndarray,
    query_times: np.ndarray | None,
    device_ids: np.ndarray | None,
    device_names: dict[int, str] | None,
    output_path: Path,
    title: str,
    mae: float,
    rmse: float,
    max_line_points: int,
) -> None:
    selected_devices = _select_device_ids(device_ids)
    num_rows = len(selected_devices)
    fig, axes = plt.subplots(num_rows, 1, figsize=(14, max(4, 3.2 * num_rows)), sharex=False)
    axes = np.atleast_1d(axes)

    for ax, device_id in zip(axes, selected_devices):
        if device_id is None or device_ids is None:
            mask = np.ones(trues.size, dtype=bool)
        else:
            mask = device_ids == device_id

        indices = np.flatnonzero(mask)
        if indices.size == 0:
            continue
        indices = indices[-max_line_points:]

        if query_times is None:
            x_axis = indices
            xlabel = "Prediction Row Index"
        else:
            order = np.argsort(query_times[indices])
            indices = indices[order]
            x_axis = query_times[indices]
            xlabel = "Query Time (sec from split start)"

        ax.plot(x_axis, trues[indices], label="Label", color="tab:blue", linewidth=1.8)
        ax.plot(x_axis, preds[indices], label="Predict", color="tab:orange", linewidth=1.8, alpha=0.9)
        ax.set_title(_device_title(device_id, device_names))
        ax.set_ylabel("Value")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")
        ax.set_xlabel(xlabel)

    fig.suptitle(f"{title}\nN={preds.size} | MAE={mae:.4f} | RMSE={rmse:.4f}", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_error_by_horizon(
    error: np.ndarray,
    horizons: np.ndarray | None,
    output_path: Path,
    title: str,
) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    if horizons is None or horizons.size == 0:
        x_axis = np.arange(error.size)
        xlabel = "Prediction Row Index"
    else:
        order = np.argsort(horizons)
        x_axis = horizons[order]
        error = error[order]
        xlabel = "Horizon (sec)"

    abs_error = np.abs(error)
    ax.scatter(x_axis, abs_error, s=10, alpha=0.25, color="tab:red")

    if x_axis.size >= 10:
        bins = min(20, max(4, int(np.sqrt(x_axis.size))))
        edges = np.linspace(float(np.min(x_axis)), float(np.max(x_axis)), bins + 1)
        centers = (edges[:-1] + edges[1:]) / 2.0
        means = []
        for left, right in zip(edges[:-1], edges[1:]):
            bucket = (x_axis >= left) & (x_axis <= right)
            means.append(float(abs_error[bucket].mean()) if np.any(bucket) else np.nan)
        ax.plot(centers, means, color="black", linewidth=2, label="Binned MAE")
        ax.legend(loc="best")

    ax.set_title(f"{title} | Absolute Error by Horizon")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Absolute Error")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_scatter(
    trues: np.ndarray,
    preds: np.ndarray,
    output_path: Path,
    title: str,
) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    scatter_size = 12 if preds.size <= 5000 else 8
    ax.scatter(trues, preds, s=scatter_size, alpha=0.25, color="tab:green")
    lower = float(min(trues.min(), preds.min()))
    upper = float(max(trues.max(), preds.max()))
    ax.plot([lower, upper], [lower, upper], "r--", linewidth=1.5)
    ax.set_title(f"{title} | Prediction vs Label")
    ax.set_xlabel("Label")
    ax.set_ylabel("Predict")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_prediction_artifacts(
    predictions: Iterable[float],
    labels: Iterable[float],
    output_dir: str | Path,
    prefix: str,
    title: str,
    max_line_points: int = 200,
    query_times: Iterable[float] | None = None,
    device_ids: Iterable[int] | None = None,
    horizons: Iterable[float] | None = None,
    device_names: dict[int, str] | None = None,
) -> dict:
    """保存预测明细 CSV，以及按真实时间/设备分面的标准诊断图。"""
    preds = np.asarray(list(predictions), dtype=np.float32).reshape(-1)
    trues = np.asarray(list(labels), dtype=np.float32).reshape(-1)
    query_time_arr = _as_flat_array(query_times, dtype=np.float64)
    device_id_arr = _as_flat_array(device_ids, dtype=np.float64)
    horizon_arr = _as_flat_array(horizons, dtype=np.float64)

    if preds.size == 0 or trues.size == 0:
        raise ValueError("predictions/labels 为空，无法生成对比图。")
    if preds.size != trues.size:
        raise ValueError(f"predictions 数量 {preds.size} 与 labels 数量 {trues.size} 不一致。")
    _require_same_length("query_times", query_time_arr, preds.size)
    _require_same_length("device_ids", device_id_arr, preds.size)
    _require_same_length("horizons", horizon_arr, preds.size)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    error = preds - trues
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(np.square(error))))

    csv_path = output_path / f"{prefix}_predictions.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "query_time", "device_id", "device_name", "horizon_sec", "label", "prediction", "error", "abs_error"])
        for idx, (label, pred, err) in enumerate(zip(trues, preds, error)):
            device_id = None
            if device_id_arr is not None and np.isfinite(device_id_arr[idx]):
                device_id = int(device_id_arr[idx])
            writer.writerow([
                idx,
                _format_float(query_time_arr[idx] if query_time_arr is not None else None),
                "" if device_id is None else device_id,
                "" if device_id is None or not device_names else device_names.get(device_id, ""),
                _format_float(horizon_arr[idx] if horizon_arr is not None else None),
                f"{label:.6f}",
                f"{pred:.6f}",
                f"{err:.6f}",
                f"{abs(err):.6f}",
            ])

    time_plot_path = output_path / f"{prefix}_time_by_device.png"
    horizon_plot_path = output_path / f"{prefix}_error_by_horizon.png"
    scatter_plot_path = output_path / f"{prefix}_scatter.png"

    _plot_time_by_device(
        trues=trues,
        preds=preds,
        query_times=query_time_arr,
        device_ids=device_id_arr,
        device_names=device_names,
        output_path=time_plot_path,
        title=title,
        mae=mae,
        rmse=rmse,
        max_line_points=max_line_points,
    )
    _plot_error_by_horizon(error=error, horizons=horizon_arr, output_path=horizon_plot_path, title=title)
    _plot_scatter(trues=trues, preds=preds, output_path=scatter_plot_path, title=title)

    return {
        "csv": str(csv_path),
        "plot": str(time_plot_path),
        "time_by_device_plot": str(time_plot_path),
        "error_by_horizon_plot": str(horizon_plot_path),
        "scatter_plot": str(scatter_plot_path),
        "num_points": int(preds.size),
        "mae": mae,
        "rmse": rmse,
    }


def _read_prediction_csv(csv_path: Path) -> dict[str, list]:
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    required = {"label", "prediction"}
    missing = required - set(reader.fieldnames or [])
    if missing:
        raise KeyError(f"{csv_path} 缺少必要列: {sorted(missing)}")

    def column_float(name: str) -> list[float] | None:
        if name not in (reader.fieldnames or []):
            return None
        values = []
        for row in rows:
            raw = row.get(name, "")
            values.append(float(raw) if raw not in ("", None) else np.nan)
        return values

    return {
        "labels": column_float("label"),
        "predictions": column_float("prediction"),
        "query_times": column_float("query_time"),
        "device_ids": column_float("device_id"),
        "horizons": column_float("horizon_sec"),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot prediction CSVs with real query time and device facets.")
    parser.add_argument("--csv", nargs="+", required=True, help="一个或多个 *_predictions.csv 文件")
    parser.add_argument("--output_dir", default=None, help="输出目录；默认写到第一个 CSV 所在目录")
    parser.add_argument("--prefix", default="prediction_comparison", help="输出文件前缀")
    parser.add_argument("--title", default="Prediction Comparison", help="图标题")
    parser.add_argument("--max_line_points", type=int, default=200, help="每个 device 最多绘制多少个时间点")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    csv_paths = [Path(path) for path in args.csv]
    output_dir = Path(args.output_dir) if args.output_dir else csv_paths[0].parent

    for idx, csv_path in enumerate(csv_paths):
        data = _read_prediction_csv(csv_path)
        prefix = args.prefix if len(csv_paths) == 1 else f"{args.prefix}_{idx}_{csv_path.parent.name}"
        save_prediction_artifacts(
            predictions=data["predictions"],
            labels=data["labels"],
            output_dir=output_dir,
            prefix=prefix,
            title=f"{args.title}: {csv_path.parent.name}",
            max_line_points=args.max_line_points,
            query_times=data["query_times"],
            device_ids=data["device_ids"],
            horizons=data["horizons"],
        )


if __name__ == "__main__":
    main()
