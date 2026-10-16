"""严格协议下的两条参照线：逐设备常数（目标房屋训练均值）与 last-value。

目的（2026-09-24 预登记）：任何 held-out 房屋的模型成绩都必须与这两条线同口径并列，
否则 nRMSE>1 之类的异常看不出来。两条线都不进正文主表，只做 sanity gate / 附录。

口径：
- 查询集合 = 给定模型预测 CSV 的每一行（query_time, device_name, horizon_sec, label），
  与模型逐位相同；输出的 CSV 经 `casas/evaluate.py` 评分，identity hash 必须一致。
- 常数：prediction = 该设备在 reference-train（目标房屋 N 天训练段）上的均值。
  这只在离线评分用，不进入任何模型。
- last-value：anchor = query_time - horizon_sec；prediction = 该设备在 test 事件流里
  anchor 之前、且距 anchor 不超过 history_window 的最后一条读数；窗口里没有则退回常数
  （计数为 fallback）。这与模型看到的 6h context 信息量一致。

用法：
  python src/strict_reference_baselines.py \
      --predictions .../best_model_test_predictions.csv \
      --test-csv .../single_hh103_d30_test.csv \
      --reference-train .../single_hh103_d30_train.csv \
      --out-dir .../reference_baselines
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from casas.evaluate import compute_train_device_stats, query_identity_hash, score_predictions  # noqa: E402


def calendar_relative_seconds(ts: pd.Series) -> np.ndarray:
    """与 casas/dataset.py::_prepare_events 的 E0.2 口径一致：原点 = 首事件所在周的周一 00:00。"""
    ts_dt = pd.to_datetime(ts, format="mixed")
    base = ts_dt.min()
    week_anchor = base.normalize() - pd.Timedelta(days=int(base.weekday()))
    return (ts_dt - week_anchor).dt.total_seconds().to_numpy(np.float64)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True, type=Path)
    ap.add_argument("--test-csv", required=True, type=Path)
    ap.add_argument("--reference-train", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--history-window-sec", type=float, default=21600.0)
    ap.add_argument("--label-tolerance", type=float, default=1e-3,
                    help="按 (device, query_time) 对齐 test 事件时允许的读数差，用于校验时间轴一致")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pred = pd.read_csv(args.predictions)
    for col in ("query_time", "device_name", "horizon_sec", "label"):
        if col not in pred.columns:
            raise SystemExit(f"predictions 缺少列 {col}")
    model_hash = query_identity_hash(pred)

    test = pd.read_csv(args.test_csv)
    test["_t"] = calendar_relative_seconds(test["ts"])
    test = test.sort_values(["_t"], kind="mergesort").reset_index(drop=True)
    stats = compute_train_device_stats(args.reference_train)

    # 逐设备事件流（时间、原始读数）
    streams = {
        name: (g["_t"].to_numpy(np.float64), g["d_value"].to_numpy(np.float64))
        for name, g in test.groupby("d_name", sort=False)
    }

    q_time = pred["query_time"].to_numpy(np.float64)
    horizon = pred["horizon_sec"].to_numpy(np.float64)
    anchor = q_time - horizon
    names = pred["device_name"].astype(str).to_numpy()
    labels = pred["label"].to_numpy(np.float64)

    const_pred = np.empty(len(pred), dtype=np.float64)
    last_pred = np.empty(len(pred), dtype=np.float64)
    last_fallback = np.zeros(len(pred), dtype=bool)
    label_mismatch = 0
    missing_dev = set()
    for i in range(len(pred)):
        name = names[i]
        train = stats.get(name)
        if train is None:
            missing_dev.add(name)
            const_pred[i] = np.nan
            last_pred[i] = np.nan
            continue
        mu = float(train["train_mean"])
        const_pred[i] = mu
        times, values = streams.get(name, (np.empty(0), np.empty(0)))
        # 校验：query_time 处应有该设备事件且读数 == label
        j = np.searchsorted(times, q_time[i], side="left")
        hit = False
        for k in (j - 1, j, j + 1):
            if 0 <= k < times.shape[0] and abs(times[k] - q_time[i]) < 1e-3:
                hit = True
                if abs(values[k] - labels[i]) > args.label_tolerance:
                    label_mismatch += 1
                break
        if not hit:
            label_mismatch += 1
        # 与模型 context 对齐：只要 time < anchor 的事件（anchor 本身不在 context 里）。
        # side='right' 会把 time==anchor 的锚点事件算进去，模型看不到它。
        k = np.searchsorted(times, anchor[i], side="left") - 1
        if k >= 0 and (anchor[i] - times[k]) <= args.history_window_sec and times[k] < anchor[i]:
            last_pred[i] = values[k]
        else:
            last_pred[i] = mu
            last_fallback[i] = True

    if missing_dev:
        raise SystemExit(f"reference-train 缺少设备统计: {sorted(missing_dev)}")
    if label_mismatch:
        raise SystemExit(
            f"{label_mismatch} 行的 (device, query_time) 在 test 事件流里对不上 label，时间轴口径可能不一致"
        )

    out = {}
    for tag, arr in (("constant_train_mean", const_pred), ("last_value_6h", last_pred)):
        frame = pred[["query_time", "device_name", "horizon_sec", "label"]].copy()
        frame["prediction"] = arr
        frame["error"] = frame["prediction"] - frame["label"]
        frame["abs_error"] = frame["error"].abs()
        csv_path = args.out_dir / f"{tag}_predictions.csv"
        frame.to_csv(csv_path, index=False)
        score = score_predictions(frame, stats)
        if model_hash is not None and score["query_identity_hash"] != model_hash:
            raise SystemExit(f"{tag}: query identity hash 与模型预测不一致")
        score["baseline"] = tag
        if tag == "last_value_6h":
            score["fallback_to_constant_rows"] = int(last_fallback.sum())
            score["fallback_to_constant_rate"] = float(last_fallback.mean())
        json_path = args.out_dir / f"{tag}_score.json"
        json_path.write_text(json.dumps(score, indent=2, ensure_ascii=False), encoding="utf-8")
        out[tag] = {
            "pooled_nrmse": score["normalized"]["pooled_nrmse"],
            "macro_nrmse": score["normalized"]["macro_nrmse"],
            "raw_mae": score["raw"]["mae"],
            "rows": score["num_prediction_rows"],
        }
        if tag == "last_value_6h":
            out[tag]["fallback_rate"] = score["fallback_to_constant_rate"]
    out["query_identity_hash"] = model_hash
    (args.out_dir / "summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
