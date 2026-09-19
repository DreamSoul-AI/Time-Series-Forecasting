"""LS data-health diagnostic (read-only).

Scans the mixed event stream of all LS continuous-value light sensors and, over a
sliding anchor, computes four families of per-sample health metrics:

  - time axis:      context_span_sec, predict_horizon_sec, max_inter_event_gap
  - device-dist:    kl (Q||P), js, ctx_entropy_norm, n_unique_dev_ctx
  - information:    n_context_events, target_count_in_ctx (per-device only)
  - value quality:  ctx_value_nan_ratio, ctx_value_stuck_ratio

It then proposes data-driven candidate thresholds (T_ctx / T_pred / tau) and
quantifies the count-window vs time-window mismatch (e.g. how often the most
recent 95 events actually span more than a day). This stage only diagnoses; it
does not filter data, change configs, or train anything.

KL is computed with the exact convention used for training-time filtering in
``casas/single_device_dataset.py`` (P = device distribution over the most recent
``context_max_len`` mixed events, Q = next ``predict_k`` events, Laplace
smoothing alpha=0.5, KL = sum(q * log(q / p))).
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ALPHA = 0.5  # Laplace smoothing, matches single_device_dataset / analyze_*_kl_eval
DAY_SEC = 86400.0
HOUR_SEC = 3600.0


# ----------------------------------------------------------------------------
# Shared distribution helpers (mirror analyze_multidevice_kl_eval / dataset)
# ----------------------------------------------------------------------------
def smooth(counts: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    p = counts.astype(np.float64) + alpha
    return p / p.sum()


def kl_div(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.sum(p * np.log(p / q)))


def js_div(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)
    return 0.5 * kl_div(p, m) + 0.5 * kl_div(q, m)


def normalized_entropy(counts: np.ndarray) -> float:
    """Entropy of the raw (unsmoothed) context device distribution, in [0, 1]."""
    total = counts.sum()
    if total <= 0:
        return float("nan")
    probs = counts.astype(np.float64) / total
    nz = probs[probs > 0]
    if nz.size <= 1:
        return 0.0
    ent = -np.sum(nz * np.log(nz))
    return float(ent / np.log(nz.size)) if nz.size > 1 else 0.0


# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------
def resolve_ls_devices(env_csv: Path, present: set[str]) -> list[str]:
    """All LS continuous-value light devices from env.csv, intersected with data."""
    env = pd.read_csv(env_csv)
    mask = (env["d_func"].astype(str) == "light") & (
        env["d_name"].astype(str).str.startswith("LS")
    )
    ls = [d for d in env.loc[mask, "d_name"].astype(str).tolist() if d in present]
    return sorted(ls)


def load_stream(data_csv: Path, allowed: set[str]):
    """Load events, sort by timestamp, keep only allowed devices.

    Returns ts_sec (float64, seconds from min), dev_names (object),
    dev_idx (int64 over a sorted vocab), values (float32 raw, may be NaN), vocab.
    """
    df = pd.read_csv(data_csv)
    required = {"ts", "d_name", "d_value"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"输入数据缺少必要列: {missing}")

    df = df[df["d_name"].astype(str).isin(allowed)].copy()
    if df.empty:
        raise ValueError("过滤后没有任何 LS 事件，请检查 --data-csv / --env-csv。")

    ts_dt = pd.to_datetime(df["ts"])
    base = ts_dt.min()
    ts_sec = (ts_dt - base).dt.total_seconds().to_numpy(np.float64)
    order = np.argsort(ts_sec, kind="mergesort")

    ts_sec = ts_sec[order]
    dev_names = df["d_name"].astype(str).to_numpy(dtype=object)[order]
    values = pd.to_numeric(df["d_value"], errors="coerce").to_numpy(np.float64)[order]

    vocab = {name: i for i, name in enumerate(sorted(set(dev_names.tolist())))}
    dev_idx = np.array([vocab[n] for n in dev_names], dtype=np.int64)
    return ts_sec, dev_names, dev_idx, values, vocab


# ----------------------------------------------------------------------------
# Per-anchor metric computation
# ----------------------------------------------------------------------------
def _value_quality(ctx_values: np.ndarray) -> tuple[float, float]:
    if ctx_values.size == 0:
        return float("nan"), float("nan")
    nan_ratio = float(np.mean(~np.isfinite(ctx_values)))
    if ctx_values.size < 2:
        return nan_ratio, 0.0
    finite = ctx_values[np.isfinite(ctx_values)]
    if finite.size < 2:
        return nan_ratio, float("nan")
    stuck_ratio = float(np.mean(np.diff(finite) == 0.0))
    return nan_ratio, stuck_ratio


def _anchor_record(
    anchor_time: float,
    ctx_ts: np.ndarray,
    ctx_dev: np.ndarray,
    ctx_values: np.ndarray,
    fut_dev: np.ndarray,
    predict_horizon_sec: float,
    m: int,
) -> dict:
    p = smooth(np.bincount(ctx_dev, minlength=m).astype(np.float64))
    q = smooth(np.bincount(fut_dev, minlength=m).astype(np.float64))
    nan_ratio, stuck_ratio = _value_quality(ctx_values)
    max_gap = float(np.max(np.diff(ctx_ts))) if ctx_ts.size > 1 else 0.0
    return {
        "anchor_time": round(float(anchor_time), 3),
        "context_span_sec": float(ctx_ts[-1] - ctx_ts[0]) if ctx_ts.size > 1 else 0.0,
        "predict_horizon_sec": float(predict_horizon_sec),
        "max_inter_event_gap_sec": max_gap,
        "kl": kl_div(q, p),
        "js": js_div(p, q),
        "ctx_entropy_norm": normalized_entropy(np.bincount(ctx_dev, minlength=m)),
        "n_unique_dev_ctx": int(np.unique(ctx_dev).size),
        "n_context_events": int(ctx_dev.size),
        "ctx_value_nan_ratio": nan_ratio,
        "ctx_value_stuck_ratio": stuck_ratio,
    }


def compute_global(
    ts_sec, dev_idx, values, m, context_max_len, predict_k, stride, min_ctx
) -> pd.DataFrame:
    """Global anchors: every (sub-sampled) event in the LS stream."""
    n = ts_sec.shape[0]
    records = []
    for a in range(1, n - predict_k, stride):
        r = a + 1  # position just after the anchor event
        lo = max(0, r - context_max_len)
        ctx_dev = dev_idx[lo:r]
        fut_dev = dev_idx[r : r + predict_k]
        if ctx_dev.size < min_ctx or fut_dev.size < predict_k:
            continue
        ctx_ts = ts_sec[lo:r]
        anchor_time = ts_sec[a]
        fut_ts = ts_sec[r : r + predict_k]
        predict_horizon = fut_ts[-1] - anchor_time
        records.append(
            _anchor_record(
                anchor_time, ctx_ts, ctx_dev, values[lo:r], fut_dev, predict_horizon, m
            )
        )
    return pd.DataFrame.from_records(records)


def compute_per_device(
    ts_sec, dev_idx, values, m, target_idx, context_max_len, predict_k, stride, min_ctx
) -> pd.DataFrame:
    """Per-device anchors: anchor on target events, horizon over the target's next k."""
    n = ts_sec.shape[0]
    target_rows = np.flatnonzero(dev_idx == target_idx)
    records = []
    last_j = target_rows.shape[0] - predict_k  # need predict_k future target events
    for j in range(0, last_j, stride):
        a = int(target_rows[j])
        r = a + 1
        lo = max(0, r - context_max_len)
        ctx_dev = dev_idx[lo:r]
        fut_dev = dev_idx[r : r + predict_k]  # mixed future, for KL (matches training)
        if ctx_dev.size < min_ctx or fut_dev.size < predict_k:
            continue
        ctx_ts = ts_sec[lo:r]
        anchor_time = ts_sec[a]
        tgt_future_rows = target_rows[j + 1 : j + 1 + predict_k]
        if tgt_future_rows.shape[0] < predict_k:
            continue
        predict_horizon = ts_sec[int(tgt_future_rows[-1])] - anchor_time
        rec = _anchor_record(
            anchor_time, ctx_ts, ctx_dev, values[lo:r], fut_dev, predict_horizon, m
        )
        rec["target_count_in_ctx"] = int(np.sum(ctx_dev == target_idx))
        records.append(rec)
    return pd.DataFrame.from_records(records)


# ----------------------------------------------------------------------------
# Thresholds, plots, summary
# ----------------------------------------------------------------------------
def suggest_thresholds(g: pd.DataFrame) -> dict:
    t_ctx = float(g["context_span_sec"].quantile(0.90))
    t_pred = float(g["predict_horizon_sec"].quantile(0.90))
    tau = float(g["kl"].quantile(0.80))
    healthy = (
        (g["context_span_sec"] <= t_ctx)
        & (g["predict_horizon_sec"] <= t_pred)
        & (g["kl"] <= tau)
    )
    return {
        "T_ctx_sec": t_ctx,
        "T_pred_sec": t_pred,
        "tau_kl": tau,
        "global_retention": float(healthy.mean()),
    }


def count_vs_time(g: pd.DataFrame) -> dict:
    span = g["context_span_sec"]
    hor = g["predict_horizon_sec"]
    return {
        "ctx_span_p50_h": float(span.quantile(0.50)) / HOUR_SEC,
        "ctx_span_p90_h": float(span.quantile(0.90)) / HOUR_SEC,
        "ctx_span_p99_h": float(span.quantile(0.99)) / HOUR_SEC,
        "ctx_span_gt_1d_pct": float((span > DAY_SEC).mean()) * 100.0,
        "ctx_span_gt_6h_pct": float((span > 6 * HOUR_SEC).mean()) * 100.0,
        "pred_horizon_p50_h": float(hor.quantile(0.50)) / HOUR_SEC,
        "pred_horizon_p90_h": float(hor.quantile(0.90)) / HOUR_SEC,
        "pred_horizon_gt_1d_pct": float((hor > DAY_SEC).mean()) * 100.0,
        "pred_horizon_gt_6h_pct": float((hor > 6 * HOUR_SEC).mean()) * 100.0,
    }


def device_summary_row(dev: str, d: pd.DataFrame, thr: dict) -> dict:
    healthy = (
        (d["context_span_sec"] <= thr["T_ctx_sec"])
        & (d["predict_horizon_sec"] <= thr["T_pred_sec"])
        & (d["kl"] <= thr["tau_kl"])
    )
    return {
        "device": dev,
        "n_anchors": int(len(d)),
        "ctx_span_p50_h": float(d["context_span_sec"].quantile(0.50)) / HOUR_SEC,
        "ctx_span_p90_h": float(d["context_span_sec"].quantile(0.90)) / HOUR_SEC,
        "pred_horizon_p50_h": float(d["predict_horizon_sec"].quantile(0.50)) / HOUR_SEC,
        "pred_horizon_p90_h": float(d["predict_horizon_sec"].quantile(0.90)) / HOUR_SEC,
        "kl_p50": float(d["kl"].quantile(0.50)),
        "kl_p80": float(d["kl"].quantile(0.80)),
        "kl_p95": float(d["kl"].quantile(0.95)),
        "ctx_entropy_p50": float(d["ctx_entropy_norm"].quantile(0.50)),
        "target_count_in_ctx_p50": (
            float(d["target_count_in_ctx"].quantile(0.50))
            if "target_count_in_ctx" in d
            else float("nan")
        ),
        "stuck_ratio_mean": float(d["ctx_value_stuck_ratio"].mean())
        if "ctx_value_stuck_ratio" in d
        else float("nan"),
        "nan_ratio_mean": float(d["ctx_value_nan_ratio"].mean())
        if "ctx_value_nan_ratio" in d
        else float("nan"),
        "pct_healthy_at_candidate": float(healthy.mean()) * 100.0,
    }


def plot_dist(values: np.ndarray, qlines: dict, title: str, xlabel: str, out_path: Path,
              log_x: bool = False) -> None:
    vals = values[np.isfinite(values)]
    fig, ax = plt.subplots(figsize=(9, 5))
    if vals.size == 0:
        ax.set_title(f"{title} (no data)")
        fig.savefig(out_path, dpi=120)
        plt.close(fig)
        return
    plot_vals = vals.copy()
    if log_x:
        plot_vals = np.log10(np.clip(plot_vals, 1.0, None))
        xlabel = f"log10({xlabel})"
    ax.hist(plot_vals, bins=60, color="#4C78A8", alpha=0.85)
    colors = ["#54A24B", "#E45756", "#F58518"]
    for (label, qv), c in zip(qlines.items(), colors):
        xv = np.log10(max(qv, 1.0)) if log_x else qv
        ax.axvline(xv, color=c, linestyle="--", label=f"{label}={qv:.4g}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_kl_vs_uniformity(g: pd.DataFrame, tau: float, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    sample = g.sample(min(len(g), 20000), random_state=0)
    ax.scatter(sample["ctx_entropy_norm"], sample["kl"], s=4, alpha=0.25, color="#4C78A8")
    ax.axhline(tau, color="#E45756", linestyle="--", label=f"tau(KL p80)={tau:.4f}")
    ax.set_xlabel("context normalized entropy H(P)/log(m)  (1 = uniform)")
    ax.set_ylabel("KL(Q||P)")
    ax.set_title("Device-distribution: KL vs context uniformity")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def write_summary(
    out_dir: Path, args, ls_devices, m, g, thr, cvt, dev_summary: pd.DataFrame
) -> None:
    lines = ["# LS data-health diagnostic", ""]
    lines.append(
        f"Data: `{args.data_csv}`  |  LS devices (m={m}): {', '.join(ls_devices)}"
    )
    lines.append(
        f"context_max_len={args.context_max_len}, predict_k={args.predict_k}, "
        f"stride={args.stride}, include_aux={args.include_aux}"
    )
    lines.append(f"Global anchors analyzed: {len(g)}")
    lines.append("")
    lines.append("## Candidate thresholds (data-driven)")
    lines.append("")
    lines.append("| threshold | value | meaning |")
    lines.append("|---|---:|---|")
    lines.append(
        f"| T_ctx | {thr['T_ctx_sec'] / HOUR_SEC:.2f} h | context span p90; drop windows spanning longer |"
    )
    lines.append(
        f"| T_pred | {thr['T_pred_sec'] / HOUR_SEC:.2f} h | predict horizon p90; drop far-future predictions |"
    )
    lines.append(
        f"| tau (KL) | {thr['tau_kl']:.4f} | KL p80; drop high device-distribution shift |"
    )
    lines.append("")
    lines.append(
        f"Global retention under all three thresholds combined: "
        f"{thr['global_retention'] * 100:.1f}%"
    )
    lines.append("")
    lines.append("## Count-window vs time-window (is `recent-95 -> 4` healthy?)")
    lines.append("")
    lines.append(
        f"With context_max_len={args.context_max_len}, the most-recent-N context window actually spans:"
    )
    lines.append("")
    lines.append("| metric | value |")
    lines.append("|---|---:|")
    lines.append(f"| context span p50 | {cvt['ctx_span_p50_h']:.2f} h |")
    lines.append(f"| context span p90 | {cvt['ctx_span_p90_h']:.2f} h |")
    lines.append(f"| context span p99 | {cvt['ctx_span_p99_h']:.2f} h |")
    lines.append(f"| context span > 6h | {cvt['ctx_span_gt_6h_pct']:.1f}% |")
    lines.append(f"| context span > 1day | {cvt['ctx_span_gt_1d_pct']:.1f}% |")
    lines.append(f"| predict horizon p50 (next {args.predict_k}) | {cvt['pred_horizon_p50_h']:.2f} h |")
    lines.append(f"| predict horizon p90 | {cvt['pred_horizon_p90_h']:.2f} h |")
    lines.append(f"| predict horizon > 6h | {cvt['pred_horizon_gt_6h_pct']:.1f}% |")
    lines.append(f"| predict horizon > 1day | {cvt['pred_horizon_gt_1d_pct']:.1f}% |")
    lines.append("")
    lines.append(
        "Interpretation: the *number* 95->4 is not the issue; what matters is the time these "
        "windows cover. A high `span > 1day` share means many 'recent 95' windows reach far into "
        "the past and should be cut by T_ctx; a high `predict horizon > 1day` share means many "
        "targets are too far in the future to be predictable and should be cut by T_pred."
    )
    lines.append("")
    lines.append("## Per-device health")
    lines.append("")
    cols = [
        "device", "n_anchors", "ctx_span_p90_h", "pred_horizon_p90_h",
        "kl_p50", "kl_p80", "kl_p95", "ctx_entropy_p50",
        "stuck_ratio_mean", "pct_healthy_at_candidate",
    ]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")
    for _, row in dev_summary.iterrows():
        lines.append(
            "| {device} | {n_anchors} | {ctx_span_p90_h:.2f} | {pred_horizon_p90_h:.2f} | "
            "{kl_p50:.4f} | {kl_p80:.4f} | {kl_p95:.4f} | {ctx_entropy_p50:.3f} | "
            "{stuck_ratio_mean:.3f} | {pct_healthy_at_candidate:.1f}% |".format(**row)
        )
    lines.append("")
    lines.append(
        "Notes: ctx_span/pred_horizon in hours. stuck_ratio = share of adjacent equal "
        "context values (sensor stuck). pct_healthy_at_candidate = share kept under the "
        "candidate T_ctx/T_pred/tau. KL magnitude depends on m; thresholds are valid only "
        "for this device set."
    )
    (out_dir / "summary.md").write_text("\n".join(lines))


# ----------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="LS data-health diagnostic (read-only).")
    repo = Path(__file__).resolve().parents[1]
    parser.add_argument("--data-csv", default="data/data_2015_18LS_full.csv")
    parser.add_argument("--env-csv", default=str((repo.parent / "env.csv")))
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--context-max-len", type=int, default=95)
    parser.add_argument("--predict-k", type=int, default=4)
    parser.add_argument("--stride", type=int, default=10, help="anchor sub-sampling step")
    parser.add_argument("--min-ctx", type=int, default=1, help="min context events per anchor")
    parser.add_argument(
        "--include-aux",
        action="store_true",
        help="also include non-LS aux devices (e.g. T105) in the device pool",
    )
    parser.add_argument(
        "--aux-devices",
        default="T105",
        help="comma-separated aux devices used when --include-aux is set",
    )
    args = parser.parse_args()

    data_csv = (repo / args.data_csv).resolve() if not Path(args.data_csv).is_absolute() else Path(args.data_csv)
    env_csv = Path(args.env_csv).resolve()

    if args.out_dir:
        out_dir = Path(args.out_dir).resolve()
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M")
        out_dir = (repo / "output" / f"analysis_ls_data_health_{ts}").resolve()
    (out_dir / "per_device").mkdir(parents=True, exist_ok=True)

    # --- resolve device pool ---
    raw = pd.read_csv(data_csv, usecols=["d_name"])
    present = set(raw["d_name"].astype(str).unique())
    ls_devices = resolve_ls_devices(env_csv, present)
    if not ls_devices:
        raise ValueError("env.csv 中没有与数据匹配的 LS 连续值设备。")
    allowed = set(ls_devices)
    if args.include_aux:
        allowed |= {d.strip() for d in args.aux_devices.split(",") if d.strip() in present}
    print(f"LS devices (m_targets={len(ls_devices)}): {ls_devices}")
    print(f"device pool (m={len(allowed)}): {sorted(allowed)}")

    ts_sec, dev_names, dev_idx, values, vocab = load_stream(data_csv, allowed)
    m = len(vocab)
    print(f"loaded {ts_sec.shape[0]} events; vocab size m={m}")

    # --- global diagnostic ---
    g = compute_global(
        ts_sec, dev_idx, values, m,
        args.context_max_len, args.predict_k, args.stride, args.min_ctx,
    )
    if g.empty:
        raise ValueError("没有产生任何 global anchor，请检查窗口/步长参数。")
    g.to_csv(out_dir / "per_anchor_global.csv", index=False)
    print(f"global anchors: {len(g)}")

    thr = suggest_thresholds(g)
    cvt = count_vs_time(g)

    # --- per-device diagnostic ---
    dev_rows = []
    for dev in ls_devices:
        d = compute_per_device(
            ts_sec, dev_idx, values, m, vocab[dev],
            args.context_max_len, args.predict_k, args.stride, args.min_ctx,
        )
        if d.empty:
            print(f"[skip] {dev}: no anchors")
            continue
        d.to_csv(out_dir / "per_device" / f"{dev}.csv", index=False)
        dev_rows.append(device_summary_row(dev, d, thr))
    dev_summary = pd.DataFrame(dev_rows)
    dev_summary.to_csv(out_dir / "per_device" / "device_health_summary.csv", index=False)

    # --- plots ---
    plot_dist(
        g["context_span_sec"].to_numpy(),
        {"T_ctx (p90)": thr["T_ctx_sec"]},
        "Context time span", "context_span_sec",
        out_dir / "dist_context_span.png", log_x=True,
    )
    plot_dist(
        g["predict_horizon_sec"].to_numpy(),
        {"T_pred (p90)": thr["T_pred_sec"]},
        "Predict horizon", "predict_horizon_sec",
        out_dir / "dist_predict_horizon.png", log_x=True,
    )
    plot_dist(
        g["kl"].to_numpy(),
        {"tau (p80)": thr["tau_kl"], "p95": float(g["kl"].quantile(0.95))},
        "Context vs predict KL", "kl",
        out_dir / "dist_kl.png", log_x=False,
    )
    plot_kl_vs_uniformity(g, thr["tau_kl"], out_dir / "kl_vs_uniformity.png")

    write_summary(out_dir, args, ls_devices, m, g, thr, cvt, dev_summary)

    print("\n=== candidate thresholds ===")
    print(f"T_ctx  = {thr['T_ctx_sec'] / HOUR_SEC:.2f} h")
    print(f"T_pred = {thr['T_pred_sec'] / HOUR_SEC:.2f} h")
    print(f"tau_KL = {thr['tau_kl']:.4f}")
    print(f"global retention = {thr['global_retention'] * 100:.1f}%")
    print(f"\nOutputs written to: {out_dir}")


if __name__ == "__main__":
    main()
