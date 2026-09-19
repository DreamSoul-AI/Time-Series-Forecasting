"""Multi-device KL-stratified evaluation.

For the multi-target task (predict LS019 / LS004 / LS007), compute per-sample
KL(Q||P) between the context device-distribution (recent n mixed events) and the
predict-window device-distribution (next K events of any device), then evaluate
the trained model's per-sample RMSE/MAE broken down by:
  - target device (per-device average + overall average), and
  - KL group: low-KL (<= global p-quantile) vs high-KL (> quantile).

This answers the advisor's request: sort by KL, pick a percentile, and report
per-target-device average plus the overall average. Read-only; no training.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from casas.single_device_dataset import (  # noqa: E402
    SingleDeviceForecastConfig,
    SingleDeviceForecastDataset,
)

# Context device pool (all 4); only the 3 lights are prediction targets.
DEVICE_POOL = ["LS019", "LS004", "LS007", "T105"]
TARGETS = ["LS019", "LS004", "LS007"]
HIST = 32
PRED = 4
FUTURE_K = 4
ALPHA = 0.5
SPLIT_QUANTILE = 0.80


def build_dataset(df: pd.DataFrame, target: str, n: int) -> SingleDeviceForecastDataset:
    aux = tuple(d for d in DEVICE_POOL if d != target)
    cfg = SingleDeviceForecastConfig(
        target_sensor=target,
        hist_events=HIST,
        pred_events=PRED,
        context_max_len=n,
        include_aux_context=True,
        aux_sensor_names=aux,
        aux_max_events=n,
        aux_sampling="recent",
        aux_placement="chronological",
        mask_aux_context=False,
        context_sampling_mode="recent_mixed",
    )
    return SingleDeviceForecastDataset(df, cfg, split="test")


def smooth(counts: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    p = counts.astype(np.float64) + alpha
    return p / p.sum()


def kl_div(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.sum(p * np.log(p / q)))


def js_div(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)
    return 0.5 * kl_div(p, m) + 0.5 * kl_div(q, m)


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return pearson(pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy())


def compute_device_kl(df: pd.DataFrame, target: str, n: int) -> pd.DataFrame:
    ds = build_dataset(df, target, n)
    ts = ds.timestamps
    names = ds.sensor_names
    target_rows = ds.target_rows
    allowed = set(DEVICE_POOL)
    dev_idx = {d: i for i, d in enumerate(DEVICE_POOL)}

    allowed_mask = np.array([nm in allowed for nm in names], dtype=bool)
    allowed_rows = np.flatnonzero(allowed_mask)
    allowed_ts = ts[allowed_rows]
    allowed_dev = np.array([dev_idx[names[r]] for r in allowed_rows], dtype=np.int64)

    records = []
    for i in range(len(ds)):
        anchor_time = float(ts[target_rows[i + HIST - 1]])
        r = int(np.searchsorted(allowed_ts, anchor_time, side="right"))
        ctx_dev = allowed_dev[max(0, r - n) : r]
        fut_dev = allowed_dev[r : r + FUTURE_K]
        if ctx_dev.size == 0 or fut_dev.size == 0:
            continue
        p = smooth(np.bincount(ctx_dev, minlength=len(DEVICE_POOL)).astype(np.float64))
        q = smooth(np.bincount(fut_dev, minlength=len(DEVICE_POOL)).astype(np.float64))
        records.append(
            {
                "target_device": target,
                "anchor_key": round(anchor_time, 3),
                "kl_q_p": kl_div(q, p),
                "js": js_div(p, q),
            }
        )
    return pd.DataFrame.from_records(records)


def per_sample_rmse(pred_csv: Path) -> pd.DataFrame:
    pred = pd.read_csv(pred_csv)
    pred["anchor_key"] = (pred["query_time"] - pred["horizon_sec"]).round(3)
    grouped = (
        pred.groupby(["device_name", "anchor_key"])
        .agg(
            rmse=("error", lambda e: float(np.sqrt(np.mean(np.square(e))))),
            mae=("abs_error", "mean"),
            n_horizon=("error", "size"),
        )
        .reset_index()
        .rename(columns={"device_name": "target_device"})
    )
    return grouped


def stratified_table(merged: pd.DataFrame, threshold: float) -> pd.DataFrame:
    rows = []
    for dev in TARGETS + ["__overall__"]:
        sub = merged if dev == "__overall__" else merged[merged["target_device"] == dev]
        if len(sub) == 0:
            continue
        low = sub[sub["kl_q_p"] <= threshold]
        high = sub[sub["kl_q_p"] > threshold]
        rows.append(
            {
                "target_device": "OVERALL" if dev == "__overall__" else dev,
                "n": len(sub),
                "rmse_all": float(sub["rmse"].mean()),
                "mae_all": float(sub["mae"].mean()),
                "n_low": len(low),
                "rmse_low": float(low["rmse"].mean()) if len(low) else float("nan"),
                "n_high": len(high),
                "rmse_high": float(high["rmse"].mean()) if len(high) else float("nan"),
            }
        )
    out = pd.DataFrame(rows)
    out["rmse_high_minus_low"] = out["rmse_high"] - out["rmse_low"]
    return out


def plot_per_device_buckets(merged: pd.DataFrame, out_path: Path, title: str, n_buckets: int = 10) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    for dev in TARGETS:
        sub = merged[merged["target_device"] == dev].copy()
        if len(sub) < n_buckets:
            continue
        sub["bucket"] = pd.qcut(sub["kl_q_p"].rank(method="first"), n_buckets, labels=False)
        curve = sub.groupby("bucket")["rmse"].mean()
        ax.plot(curve.index, curve.values, marker="o", label=dev)
    ax.set_xlabel("KL(Q||P) decile (low -> high)")
    ax.set_ylabel("mean per-sample RMSE")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_low_high_bars(table: pd.DataFrame, out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(table))
    w = 0.38
    ax.bar(x - w / 2, table["rmse_low"], width=w, label="low-KL", color="#54A24B")
    ax.bar(x + w / 2, table["rmse_high"], width=w, label="high-KL", color="#E45756")
    ax.set_xticks(x)
    ax.set_xticklabels(table["target_device"])
    ax.set_ylabel("mean per-sample RMSE")
    ax.set_title(title)
    ax.grid(alpha=0.3, axis="y")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def run_model_eval(name: str, pred_csv: Path, kl_df: pd.DataFrame, out_dir: Path, threshold: float) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rmse_df = per_sample_rmse(pred_csv)
    merged = kl_df.merge(rmse_df, on=["target_device", "anchor_key"], how="inner")

    table = stratified_table(merged, threshold)
    table.to_csv(out_dir / "stratified_metrics.csv", index=False)
    plot_per_device_buckets(merged, out_dir / "per_device_kl_buckets.png", f"{name}: RMSE by KL decile")
    plot_low_high_bars(table, out_dir / "low_high_kl_rmse.png", f"{name}: low vs high KL RMSE (split@p{int(SPLIT_QUANTILE*100)})")

    corr = {
        "kl_vs_rmse_spearman": spearman(merged["kl_q_p"].to_numpy(), merged["rmse"].to_numpy()),
        "kl_vs_rmse_pearson": pearson(merged["kl_q_p"].to_numpy(), merged["rmse"].to_numpy()),
    }
    summary = {
        "name": name,
        "pred_csv": str(pred_csv),
        "kl_split_quantile": SPLIT_QUANTILE,
        "kl_threshold": threshold,
        "num_matched": int(len(merged)),
        "corr": corr,
        "table": table.to_dict(orient="records"),
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def write_top_summary(summaries: list[dict], threshold: float, out_dir: Path) -> None:
    lines = ["# Multi-device KL-stratified evaluation", ""]
    lines.append(
        f"Targets: {', '.join(TARGETS)} (T105 in context pool only). KL split at global "
        f"p{int(SPLIT_QUANTILE*100)} = {threshold:.4f} over pooled samples."
    )
    for s in summaries:
        lines.append("")
        lines.append(f"## {s['name']}  (matched {s['num_matched']})")
        lines.append(
            f"KL-RMSE Spearman={s['corr']['kl_vs_rmse_spearman']:.4f}, "
            f"Pearson={s['corr']['kl_vs_rmse_pearson']:.4f}"
        )
        lines.append("")
        lines.append("| target | n | RMSE(all) | MAE(all) | RMSE(low-KL) | RMSE(high-KL) | high-low |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for r in s["table"]:
            lines.append(
                "| {td} | {n} | {ra:.4f} | {ma:.4f} | {rl:.4f} | {rh:.4f} | {d:+.4f} |".format(
                    td=r["target_device"], n=r["n"], ra=r["rmse_all"], ma=r["mae_all"],
                    rl=r["rmse_low"], rh=r["rmse_high"], d=r["rmse_high_minus_low"],
                )
            )
    with open(out_dir / "summary.md", "w") as f:
        f.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-dir", required=True)
    parser.add_argument("--test-csv", default="data/data_2015_LS019_kitchen_non_switch_test.csv")
    parser.add_argument("--n", type=int, default=95)
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    exp_dir = Path(args.exp_dir).resolve()
    test_csv = (repo / args.test_csv).resolve()
    out_root = exp_dir / "kl_stratified_eval"
    out_root.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(test_csv)
    kl_parts = [compute_device_kl(df, tgt, args.n) for tgt in TARGETS]
    kl_df = pd.concat(kl_parts, ignore_index=True)
    threshold = float(kl_df["kl_q_p"].quantile(SPLIT_QUANTILE))
    kl_df.to_csv(out_root / "per_sample_kl_all_targets.csv", index=False)
    print(f"pooled KL samples={len(kl_df)} p{int(SPLIT_QUANTILE*100)}={threshold:.4f}")

    runs = [
        ("MD_F0_n95", exp_dir / "MD_F0_n95_seed2" / "best_model_test_predictions.csv"),
        ("MD_SLOT_n95", exp_dir / "MD_SLOT_n95_seed2" / "best_model_test_predictions.csv"),
    ]
    summaries = []
    for name, pred_csv in runs:
        if not pred_csv.exists():
            print(f"[skip] {name}: missing {pred_csv}")
            continue
        summary = run_model_eval(name, pred_csv, kl_df, out_root / name, threshold)
        summaries.append(summary)
        overall = next(r for r in summary["table"] if r["target_device"] == "OVERALL")
        print(
            f"=== {name} === overall RMSE={overall['rmse_all']:.4f} "
            f"low={overall['rmse_low']:.4f} high={overall['rmse_high']:.4f}"
        )

    if summaries:
        write_top_summary(summaries, threshold, out_root)
    print(f"\nOutputs written to: {out_root}")


if __name__ == "__main__":
    main()
