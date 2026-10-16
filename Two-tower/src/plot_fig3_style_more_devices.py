"""Figure-3 style plots for more LS devices.

Same axes as fig.3:
  x = minutes from window start (real query event time)
  y = light level
  lines = ground truth / model / train-mean

Improvement vs the first fig.3:
  collapse duplicate query_time rows (same event asked from many anchors)
  so the curve is not an artifact of repeated timestamps.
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
OUT = BASE / "exp_hh101_m2m_stage1_20260809" / "mentor_prediction_curves_fig3_more"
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

DEVICES = [
    "LS001",
    "LS002",
    "LS003",
    "LS004",
    "LS005",
    "LS006",
    "LS008",
    "LS009",
    "LS010",
    "LS011",
    "LS012",
    "LS013",
    "LS014",
    "LS015",
    "LS016",
]
# How many unique event timestamps to show in one window
N_EVENTS = 40
START_FRACTION = 0.35


def load_means(run_dir: Path) -> dict[str, float]:
    summary = json.loads((run_dir / "training_summary.json").read_text())
    stats = summary.get("normalization", {}).get("per_device_stats", {})
    return {k: float(v["mean"]) for k, v in stats.items()}


def unique_event_series(df: pd.DataFrame, device: str) -> pd.DataFrame:
    """One row per query_time: true label + mean/std model prediction."""
    sub = df[df["device_name"] == device].copy()
    if sub.empty:
        return sub
    g = sub.groupby("query_time", as_index=False).agg(
        label=("label", "first"),
        pred_mean=("prediction", "mean"),
        pred_std=("prediction", "std"),
        n=("prediction", "size"),
    )
    g = g.sort_values("query_time").reset_index(drop=True)
    g["pred_std"] = g["pred_std"].fillna(0.0)
    return g


def pick_event_window(series: pd.DataFrame) -> pd.DataFrame | None:
    if len(series) < max(8, N_EVENTS // 2):
        return None
    n = min(N_EVENTS, len(series))
    start = int(len(series) * START_FRACTION)
    start = min(max(0, start), len(series) - n)
    win = series.iloc[start : start + n].copy()
    t0 = float(win["query_time"].iloc[0])
    win["t_min"] = (win["query_time"] - t0) / 60.0
    return win


def plot_device(device: str, windows: dict[str, pd.DataFrame], mean_line: float, out: Path) -> None:
    n = len(windows)
    fig, axes = plt.subplots(n, 1, figsize=(12, 2.5 * n), sharex=False)
    if n == 1:
        axes = [axes]

    for ax, (run_name, win) in zip(axes, windows.items()):
        t = win["t_min"].to_numpy()
        y_true = win["label"].to_numpy()
        y_pred = win["pred_mean"].to_numpy()
        y_std = win["pred_std"].to_numpy()

        ax.plot(t, y_true, color="#1f4e79", marker="o", markersize=3.5, linewidth=1.5, label="Ground truth")
        ax.plot(t, y_pred, color="#c0392b", marker="s", markersize=3.0, linewidth=1.3, label="Model (mean @ time)")
        if np.any(y_std > 0):
            ax.fill_between(t, y_pred - y_std, y_pred + y_std, color="#c0392b", alpha=0.15, label="Model ±1 std")
        ax.axhline(mean_line, color="#7f8c8d", linestyle="--", linewidth=1.3, label=f"Train mean ({mean_line:.1f})")

        rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
        mean_rmse = float(np.sqrt(np.mean((mean_line - y_true) ** 2)))
        span = float(t[-1] - t[0]) if len(t) > 1 else 0.0
        ax.set_ylabel("Light level")
        ax.set_title(
            f"{run_name} | {device} | {len(win)} unique event times over {span:.1f} min | "
            f"RMSE model={rmse:.2f}, train_mean={mean_rmse:.2f}"
        )
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=8)

    axes[-1].set_xlabel("Minutes from window start (real query event time)")
    fig.suptitle(
        f"Fig.3-style (deduped): model vs train-mean vs truth — {device}",
        fontsize=13,
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main() -> None:
    loaded = {}
    means = None
    for name, path in RUNS.items():
        csv = path / "best_model_test_predictions.csv"
        df = pd.read_csv(csv)
        loaded[name] = df
        if means is None:
            means = load_means(path)
        print(f"loaded {name}: {len(df)} rows")

    index = [
        "# Fig.3-style curves for more LS devices",
        "",
        "Axes match fig.3: x = minutes from window start (real event time), y = light level.",
        "Difference: each x position is one unique `query_time` (duplicates collapsed).",
        "",
    ]
    made = 0
    for device in DEVICES:
        windows = {}
        for run_name, df in loaded.items():
            series = unique_event_series(df, device)
            win = pick_event_window(series)
            if win is not None:
                windows[run_name] = win
        if len(windows) < 2:
            print("skip", device)
            continue
        out = OUT / f"fig3_{device}.png"
        plot_device(device, windows, means.get(device, float("nan")), out)
        index.append(
            f"- `{out.name}` — {device}, "
            f"{len(next(iter(windows.values())))} unique times, "
            f"span {float(next(iter(windows.values()))['t_min'].iloc[-1]):.1f} min"
        )
        print("wrote", out)
        made += 1

    (OUT / "README.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    print(f"done: {made} devices -> {OUT}")


if __name__ == "__main__":
    main()
