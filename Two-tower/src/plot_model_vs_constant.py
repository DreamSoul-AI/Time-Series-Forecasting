"""Mentor-requested prediction curves: model vs train-mean constant vs ground truth.

For each selected device, pick a contiguous test window and plot:
  - ground truth (label)
  - model prediction
  - train-mean horizontal line (per-device training mean)

Usage (on server C):
  python src/plot_model_vs_constant.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(
    "/root/autodl-tmp/moved_from_system_20260706/Smart-Home-Assistant-pushu/Two-tower/output"
)
OUT = BASE / "exp_hh101_m2m_stage1_20260809" / "mentor_prediction_curves"
OUT.mkdir(parents=True, exist_ok=True)

RUNS = {
    "MAHV_baseline": BASE
    / "exp_hh101_m2m_mahv_score_transform_ablation_20260803"
    / "hh101_time_MAHV_uncapped_fp_mse_masked_zscore_seed2",
    "M1_late_fusion": BASE
    / "exp_hh101_m2m_stage1_20260809"
    / "M1_late_fusion_seed2",
    "M2_cross_attention": BASE
    / "exp_hh101_m2m_stage1_20260809"
    / "M2_cross_attention_seed2",
    "QT_mahv_upgraded": BASE
    / "exp_hh101_m2m_stage1_20260809"
    / "QT_mahv_upgraded_query_seed2",
}

# Prefer a few devices that mentor can eyeball; fall back if missing.
PREFERRED_DEVICES = ["LS001", "LS005", "LS010", "LS013", "LS016"]
WINDOW_POINTS = 180  # ~ contiguous stretch for readability
START_FRACTION = 0.35  # start somewhere mid-test, not the very beginning


def load_per_device_means(run_dir: Path) -> dict[str, float]:
    summary = json.loads((run_dir / "training_summary.json").read_text())
    stats = summary.get("normalization", {}).get("per_device_stats", {})
    return {name: float(v["mean"]) for name, v in stats.items()}


def pick_window(df: pd.DataFrame, device: str) -> pd.DataFrame | None:
    sub = df[df["device_name"] == device].sort_values("query_time").reset_index(drop=True)
    if len(sub) < WINDOW_POINTS:
        return None
    start = int(len(sub) * START_FRACTION)
    start = min(start, len(sub) - WINDOW_POINTS)
    return sub.iloc[start : start + WINDOW_POINTS].copy()


def plot_device_panel(
    device: str,
    windows: dict[str, pd.DataFrame],
    means: dict[str, float],
    out_path: Path,
) -> None:
    n = len(windows)
    fig, axes = plt.subplots(n, 1, figsize=(12, 2.6 * n), sharex=False)
    if n == 1:
        axes = [axes]

    for ax, (run_name, win) in zip(axes, windows.items()):
        t0 = float(win["query_time"].iloc[0])
        t_rel_min = (win["query_time"].to_numpy(dtype=np.float64) - t0) / 60.0
        y_true = win["label"].to_numpy(dtype=np.float64)
        y_pred = win["prediction"].to_numpy(dtype=np.float64)
        mean_line = means.get(device, float(np.mean(y_true)))

        ax.plot(t_rel_min, y_true, color="#1f4e79", linewidth=1.6, label="Ground truth")
        ax.plot(t_rel_min, y_pred, color="#c0392b", linewidth=1.4, alpha=0.9, label="Model")
        ax.axhline(
            mean_line,
            color="#7f8c8d",
            linestyle="--",
            linewidth=1.4,
            label=f"Train mean ({mean_line:.1f})",
        )
        rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
        mean_rmse = float(np.sqrt(np.mean((mean_line - y_true) ** 2)))
        ax.set_ylabel("Light level")
        ax.set_title(
            f"{run_name} | {device} | window RMSE: model={rmse:.2f}, train_mean={mean_rmse:.2f}"
        )
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right", fontsize=8)

    axes[-1].set_xlabel("Minutes from window start (test split)")
    fig.suptitle(
        f"Mentor check: model vs train-mean constant vs ground truth — {device}",
        fontsize=13,
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_horizon_flatness(
    run_name: str,
    df: pd.DataFrame,
    means: dict[str, float],
    device: str,
    out_path: Path,
) -> None:
    """Within short horizons, check whether the model collapses to a flat line."""
    sub = df[df["device_name"] == device].copy()
    sub = sub[(sub["horizon_sec"] >= 0) & (sub["horizon_sec"] <= 1800)]
    if len(sub) < 50:
        return
    # Bin by horizon for a clean curve
    bins = np.linspace(0, 1800, 19)
    sub["hbin"] = pd.cut(sub["horizon_sec"], bins=bins, include_lowest=True)
    grouped = sub.groupby("hbin", observed=True)
    centers = grouped["horizon_sec"].mean()
    true_m = grouped["label"].mean()
    pred_m = grouped["prediction"].mean()
    mean_line = means.get(device, float(sub["label"].mean()))

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(centers / 60.0, true_m, color="#1f4e79", marker="o", label="Ground truth (mean)")
    ax.plot(centers / 60.0, pred_m, color="#c0392b", marker="s", label="Model (mean)")
    ax.axhline(mean_line, color="#7f8c8d", linestyle="--", label=f"Train mean ({mean_line:.1f})")
    ax.set_xlabel("Horizon (minutes)")
    ax.set_ylabel("Light level")
    ax.set_title(f"{run_name} | {device}: prediction vs horizon (is it a flat line?)")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    loaded = {}
    means_by_run = {}
    for name, path in RUNS.items():
        csv_path = path / "best_model_test_predictions.csv"
        if not csv_path.exists():
            print(f"SKIP missing {csv_path}")
            continue
        df = pd.read_csv(csv_path)
        loaded[name] = df
        means_by_run[name] = load_per_device_means(path)
        print(f"loaded {name}: {len(df)} points, devices={sorted(df['device_name'].unique())}")

    # Use MAHV means as the canonical train-mean line (same training stats)
    canonical_means = means_by_run.get("MAHV_baseline") or next(iter(means_by_run.values()))

    available_devices = sorted(
        set.intersection(*(set(df["device_name"].unique()) for df in loaded.values()))
    )
    devices = [d for d in PREFERRED_DEVICES if d in available_devices]
    if not devices:
        devices = available_devices[:4]
    print("plotting devices:", devices)

    index_lines = [
        "# Mentor prediction curves",
        "",
        "Each figure overlays **ground truth**, **model prediction**, and the "
        "**per-device train-mean constant** on the same test window.",
        "",
        "## Time-window curves (model vs constant vs truth)",
        "",
    ]

    for device in devices:
        windows = {}
        for run_name, df in loaded.items():
            win = pick_window(df, device)
            if win is not None:
                windows[run_name] = win
        if len(windows) < 2:
            continue
        out_path = OUT / f"curve_{device}_test_window.png"
        plot_device_panel(device, windows, canonical_means, out_path)
        index_lines.append(f"- `{out_path.name}` — device {device}")
        print("wrote", out_path)

        # Flatness check for strongest and weakest model
        for run_name in ("MAHV_baseline", "M2_cross_attention"):
            if run_name not in loaded:
                continue
            flat_path = OUT / f"horizon_{run_name}_{device}.png"
            plot_horizon_flatness(
                run_name, loaded[run_name], canonical_means, device, flat_path
            )
            print("wrote", flat_path)

    index_lines += [
        "",
        "## Horizon flatness checks",
        "",
        "These average predictions by horizon bin. A pure constant predictor "
        "would be a perfectly flat red line at the train mean.",
        "",
    ]
    for p in sorted(OUT.glob("horizon_*.png")):
        index_lines.append(f"- `{p.name}`")

    (OUT / "README.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    print("index:", OUT / "README.md")


if __name__ == "__main__":
    main()
