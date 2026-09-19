"""Context-vs-Predict device-distribution KL/JS diagnostic.

Read-only analysis suggested by the advisor: fix the input length n, treat the
m modeled devices as a categorical distribution, and for every prediction sample
compute the divergence between the context device-distribution P (most recent n
mixed events) and the predict-window device-distribution Q (next K events of any
device). Each sample gets a KL / JS score that can be sorted, and we validate the
"small KL => easier to predict" hypothesis by correlating the score with the
trained model's per-sample RMSE.

This script does NOT train anything and does NOT modify the task.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from casas.single_device_dataset import (  # noqa: E402
    SingleDeviceForecastConfig,
    SingleDeviceForecastDataset,
)

# Locked design decisions (see plan).
DEVICES = ["LS019", "LS004", "LS007", "T105"]
TARGET = "LS019"
AUX = ["LS004", "LS007", "T105"]
HIST = 32
PRED = 4
FUTURE_K = 4
ALPHA = 0.5  # Laplace smoothing


def build_dataset(csv_path: Path, n: int) -> SingleDeviceForecastDataset:
    df = pd.read_csv(csv_path)
    cfg = SingleDeviceForecastConfig(
        target_sensor=TARGET,
        hist_events=HIST,
        pred_events=PRED,
        context_max_len=n,
        include_aux_context=True,
        aux_sensor_names=tuple(AUX),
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
    """KL(p || q) for smoothed (strictly positive) distributions."""
    return float(np.sum(p * np.log(p / q)))


def js_div(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)
    return 0.5 * kl_div(p, m) + 0.5 * kl_div(q, m)


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    return pearson(rx, ry)


def compute_sample_scores(ds: SingleDeviceForecastDataset, n: int) -> pd.DataFrame:
    ts = ds.timestamps
    names = ds.sensor_names
    target_rows = ds.target_rows
    allowed = set(AUX) | {TARGET}
    dev_idx = {d: i for i, d in enumerate(DEVICES)}

    allowed_mask = np.array([nm in allowed for nm in names], dtype=bool)
    allowed_rows = np.flatnonzero(allowed_mask)
    allowed_ts = ts[allowed_rows]
    allowed_names = names[allowed_rows]
    allowed_dev = np.array([dev_idx[nm] for nm in allowed_names], dtype=np.int64)

    n_samples = len(ds)
    records = []
    for i in range(n_samples):
        anchor_row = target_rows[i + HIST - 1]
        anchor_time = float(ts[anchor_row])

        # position in allowed stream: number of allowed events with ts <= anchor
        r = int(np.searchsorted(allowed_ts, anchor_time, side="right"))

        ctx_lo = max(0, r - n)
        ctx_dev = allowed_dev[ctx_lo:r]
        fut_dev = allowed_dev[r : r + FUTURE_K]

        if ctx_dev.size == 0 or fut_dev.size == 0:
            continue

        ctx_counts = np.bincount(ctx_dev, minlength=len(DEVICES)).astype(np.float64)
        fut_counts = np.bincount(fut_dev, minlength=len(DEVICES)).astype(np.float64)

        p = smooth(ctx_counts)  # context distribution
        q = smooth(fut_counts)  # predict-window distribution

        records.append(
            {
                "sample_id": i,
                "anchor_time": anchor_time,
                "n_ctx": int(ctx_dev.size),
                "n_fut": int(fut_dev.size),
                "kl_q_p": kl_div(q, p),  # surprise of future under context
                "kl_p_q": kl_div(p, q),
                "js": js_div(p, q),
                "ctx_target_share": float(ctx_counts[0] / ctx_counts.sum()),
                "fut_target_share": float(fut_counts[0] / fut_counts.sum()),
                **{f"P_{d}": float(p[j]) for j, d in enumerate(DEVICES)},
                **{f"Q_{d}": float(q[j]) for j, d in enumerate(DEVICES)},
            }
        )

    return pd.DataFrame.from_records(records)


def per_sample_rmse(pred_csv: Path) -> pd.DataFrame:
    pred = pd.read_csv(pred_csv)
    pred["anchor_time"] = pred["query_time"] - pred["horizon_sec"]
    pred["anchor_key"] = pred["anchor_time"].round(3)
    grouped = pred.groupby("anchor_key").agg(
        rmse=("error", lambda e: float(np.sqrt(np.mean(np.square(e))))),
        mae=("abs_error", "mean"),
        n_horizon=("error", "size"),
    )
    grouped = grouped.reset_index()
    return grouped


def plot_distribution(df: pd.DataFrame, out_path: Path, title: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes[0].hist(df["kl_q_p"], bins=40, color="#4C78A8")
    axes[0].set_title(f"KL(Q||P) histogram\n{title}")
    axes[0].set_xlabel("KL(Q||P)")
    axes[0].set_ylabel("count")

    axes[1].hist(df["js"], bins=40, color="#F58518")
    axes[1].set_title("JS divergence histogram")
    axes[1].set_xlabel("JS(P,Q)")

    sorted_kl = np.sort(df["kl_q_p"].to_numpy())
    axes[2].plot(np.arange(len(sorted_kl)), sorted_kl, color="#54A24B")
    axes[2].set_title("Sorted KL(Q||P) curve")
    axes[2].set_xlabel("sample rank")
    axes[2].set_ylabel("KL(Q||P)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_scatter(df: pd.DataFrame, out_path: Path, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].scatter(df["kl_q_p"], df["rmse"], s=8, alpha=0.3, color="#4C78A8")
    axes[0].set_xlabel("KL(Q||P)")
    axes[0].set_ylabel("per-sample RMSE")
    axes[0].set_title(f"KL vs RMSE\n{title}")

    axes[1].scatter(df["js"], df["rmse"], s=8, alpha=0.3, color="#F58518")
    axes[1].set_xlabel("JS(P,Q)")
    axes[1].set_ylabel("per-sample RMSE")
    axes[1].set_title("JS vs RMSE")

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_buckets(df: pd.DataFrame, out_path: Path, title: str, n_buckets: int = 10) -> pd.DataFrame:
    try:
        df = df.copy()
        df["kl_bucket"] = pd.qcut(df["kl_q_p"].rank(method="first"), n_buckets, labels=False)
    except ValueError:
        df["kl_bucket"] = 0
    bucket_stats = df.groupby("kl_bucket").agg(
        kl_mean=("kl_q_p", "mean"),
        rmse_mean=("rmse", "mean"),
        rmse_std=("rmse", "std"),
        count=("rmse", "size"),
    ).reset_index()

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(bucket_stats["kl_bucket"], bucket_stats["rmse_mean"], color="#72B7B2")
    ax.set_xlabel("KL(Q||P) decile (low -> high)")
    ax.set_ylabel("mean per-sample RMSE")
    ax.set_title(f"Mean RMSE by KL bucket\n{title}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return bucket_stats


def run_one(name: str, n: int, test_csv: Path, pred_csv: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = build_dataset(test_csv, n)
    scores = compute_sample_scores(ds, n)

    rmse_df = per_sample_rmse(pred_csv)
    scores["anchor_key"] = scores["anchor_time"].round(3)
    merged = scores.merge(rmse_df, on="anchor_key", how="left")

    matched = merged["rmse"].notna().sum()
    valid = merged.dropna(subset=["rmse"]).copy()

    title = f"{name} (n={n})"
    merged.to_csv(out_dir / f"per_sample_kl_{name}.csv", index=False)
    plot_distribution(scores, out_dir / "kl_js_distribution.png", title)

    summary = {
        "name": name,
        "n": n,
        "test_csv": str(test_csv),
        "pred_csv": str(pred_csv),
        "num_samples_scored": int(len(scores)),
        "num_pred_samples": int(len(rmse_df)),
        "num_matched": int(matched),
        "kl_q_p": {
            "mean": float(scores["kl_q_p"].mean()),
            "p50": float(scores["kl_q_p"].median()),
            "p90": float(scores["kl_q_p"].quantile(0.90)),
            "p95": float(scores["kl_q_p"].quantile(0.95)),
            "max": float(scores["kl_q_p"].max()),
        },
        "js": {
            "mean": float(scores["js"].mean()),
            "p50": float(scores["js"].median()),
            "p90": float(scores["js"].quantile(0.90)),
        },
        "ctx_target_share_mean": float(scores["ctx_target_share"].mean()),
        "fut_target_share_mean": float(scores["fut_target_share"].mean()),
    }

    if len(valid) >= 2:
        kl = valid["kl_q_p"].to_numpy()
        js = valid["js"].to_numpy()
        rmse = valid["rmse"].to_numpy()
        summary["corr"] = {
            "kl_vs_rmse_pearson": pearson(kl, rmse),
            "kl_vs_rmse_spearman": spearman(kl, rmse),
            "js_vs_rmse_pearson": pearson(js, rmse),
            "js_vs_rmse_spearman": spearman(js, rmse),
        }
        plot_scatter(valid, out_dir / "kl_vs_rmse_scatter.png", title)
        bucket_stats = plot_buckets(valid, out_dir / "kl_bucket_rmse.png", title)
        bucket_stats.to_csv(out_dir / "kl_bucket_rmse.csv", index=False)
        summary["bucket_rmse"] = {
            "lowest_kl_bucket_rmse": float(bucket_stats.iloc[0]["rmse_mean"]),
            "highest_kl_bucket_rmse": float(bucket_stats.iloc[-1]["rmse_mean"]),
        }

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    return summary


def write_top_summary(summaries: list[dict], out_dir: Path) -> None:
    lines = ["# Context vs Predict device-distribution KL diagnostic", ""]
    lines.append(
        "Per-sample KL/JS between the context device-distribution (most recent n mixed "
        f"events) and the predict-window device-distribution (next {FUTURE_K} events of any "
        f"device), over m={len(DEVICES)} devices: {', '.join(DEVICES)}."
    )
    lines.append("")
    lines.append(
        "| run | n | samples | matched | KL mean | KL p50 | KL p95 | ctx target% | fut target% | "
        "KL-RMSE Spearman | JS-RMSE Spearman | low-KL bucket RMSE | high-KL bucket RMSE |"
    )
    lines.append(
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    for s in summaries:
        corr = s.get("corr", {})
        bucket = s.get("bucket_rmse", {})
        lines.append(
            "| {name} | {n} | {ns} | {nm} | {klm:.4f} | {kl50:.4f} | {kl95:.4f} | "
            "{cts:.3f} | {fts:.3f} | {ksp} | {jsp} | {lb} | {hb} |".format(
                name=s["name"],
                n=s["n"],
                ns=s["num_samples_scored"],
                nm=s["num_matched"],
                klm=s["kl_q_p"]["mean"],
                kl50=s["kl_q_p"]["p50"],
                kl95=s["kl_q_p"]["p95"],
                cts=s["ctx_target_share_mean"],
                fts=s["fut_target_share_mean"],
                ksp=f"{corr.get('kl_vs_rmse_spearman', float('nan')):.4f}" if corr else "n/a",
                jsp=f"{corr.get('js_vs_rmse_spearman', float('nan')):.4f}" if corr else "n/a",
                lb=f"{bucket.get('lowest_kl_bucket_rmse', float('nan')):.4f}" if bucket else "n/a",
                hb=f"{bucket.get('highest_kl_bucket_rmse', float('nan')):.4f}" if bucket else "n/a",
            )
        )
    lines.append("")
    lines.append("## How to read")
    lines.append(
        "- KL(Q||P) high = the upcoming device mix is surprising relative to the context; "
        "low = context is representative of the near future."
    )
    lines.append(
        "- Positive KL-RMSE / JS-RMSE Spearman => the advisor's hypothesis (small KL = easier) "
        "holds and KL can be used to stratify difficulty. Near-zero => device-distribution shift "
        "is not the main error driver for this regression task."
    )
    lines.append(
        "- Compare low-KL vs high-KL bucket RMSE: a clear gap is the most direct evidence."
    )
    with open(out_dir / "summary.md", "w") as f:
        f.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--test-csv",
        default="data/data_2015_LS019_kitchen_non_switch_test.csv",
    )
    parser.add_argument("--output-root", default=None)
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]  # Two-tower/
    test_csv = (repo / args.test_csv).resolve()

    runs = [
        {
            "name": "n64_R64_F0",
            "n": 64,
            "pred_csv": repo
            / "output/exp_recent64_mixed_events_20260528_2112/R64_F0_recent_mixed_seed2/best_model_test_predictions.csv",
        },
        {
            "name": "n95_R95_F0",
            "n": 95,
            "pred_csv": repo
            / "output/exp_recent95_mixed_events_20260528_1910/R95_F0_recent_mixed_seed2/best_model_test_predictions.csv",
        },
    ]

    if args.output_root:
        out_root = Path(args.output_root)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M")
        out_root = repo / f"output/analysis_context_predict_kl_{stamp}"
    out_root.mkdir(parents=True, exist_ok=True)

    summaries = []
    for run in runs:
        print(f"=== {run['name']} (n={run['n']}) ===")
        summary = run_one(
            name=run["name"],
            n=run["n"],
            test_csv=test_csv,
            pred_csv=Path(run["pred_csv"]).resolve(),
            out_dir=out_root / run["name"],
        )
        summaries.append(summary)
        corr = summary.get("corr", {})
        print(
            f"  scored={summary['num_samples_scored']} matched={summary['num_matched']} "
            f"KLmean={summary['kl_q_p']['mean']:.4f} "
            f"KL-RMSE spearman={corr.get('kl_vs_rmse_spearman', float('nan')):.4f}"
        )

    write_top_summary(summaries, out_root)
    print(f"\nOutputs written to: {out_root}")


if __name__ == "__main__":
    main()
