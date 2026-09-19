"""Compare KL-split specialized models vs the full multi-device F0 baseline.

Plan A: for LS019 / LS007 we train separate low- and high-KL regime models; LS004
gets a single full model. This script evaluates each specialized model on its own
test subset and compares against the full multi-device baseline (MD_F0_n95) on the
SAME subset, using per-sample RMSE (aggregated over the 4 horizons).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# train-set p80 thresholds (computed once, fixed across splits).
THRESHOLDS = {"LS019": 0.3045, "LS007": 0.3041}


def per_sample_rmse(pred_csv: Path) -> pd.DataFrame:
    pred = pd.read_csv(pred_csv)
    pred["anchor_key"] = (pred["query_time"] - pred["horizon_sec"]).round(3)
    grouped = (
        pred.groupby(["device_name", "anchor_key"])
        .agg(rmse=("error", lambda e: float(np.sqrt(np.mean(np.square(e))))),
             mae=("abs_error", "mean"))
        .reset_index()
        .rename(columns={"device_name": "target_device"})
    )
    return grouped


def subset_mean(df: pd.DataFrame, device: str, anchors: set) -> tuple[float, float, int]:
    sub = df[(df["target_device"] == device) & (df["anchor_key"].isin(anchors))]
    if len(sub) == 0:
        return float("nan"), float("nan"), 0
    return float(sub["rmse"].mean()), float(sub["mae"].mean()), len(sub)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-dir", required=True)
    parser.add_argument(
        "--baseline-pred",
        default="output/exp_multidevice_3lights_recent95_20260602_2000/MD_F0_n95_seed2/best_model_test_predictions.csv",
    )
    parser.add_argument(
        "--kl-csv",
        default="output/exp_multidevice_3lights_recent95_20260602_2000/kl_stratified_eval/per_sample_kl_all_targets.csv",
    )
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    exp_dir = Path(args.exp_dir).resolve()
    baseline = per_sample_rmse((repo / args.baseline_pred).resolve())
    kl = pd.read_csv((repo / args.kl_csv).resolve())

    # Build subset anchor sets per device/regime using the train p80 thresholds.
    def anchors(device: str, regime: str) -> set:
        thr = THRESHOLDS[device]
        sub = kl[kl["target_device"] == device]
        if regime == "low":
            sub = sub[sub["kl_q_p"] <= thr]
        else:
            sub = sub[sub["kl_q_p"] > thr]
        return set(sub["anchor_key"].round(3))

    rows = []
    specs = [
        ("LS019", "low", "KLA_LS019_low_seed2"),
        ("LS019", "high", "KLA_LS019_high_seed2"),
        ("LS007", "low", "KLA_LS007_low_seed2"),
        ("LS007", "high", "KLA_LS007_high_seed2"),
        ("LS004", "all", "KLA_LS004_full_seed2"),
    ]
    for device, regime, run_name in specs:
        spec_csv = exp_dir / run_name / "best_model_test_predictions.csv"
        if not spec_csv.exists():
            print(f"[skip] missing {spec_csv}")
            continue
        spec = per_sample_rmse(spec_csv)
        if regime == "all":
            anchor_set = set(kl[kl["target_device"] == device]["anchor_key"].round(3))
        else:
            anchor_set = anchors(device, regime)

        spec_rmse, spec_mae, spec_n = subset_mean(spec, device, anchor_set)
        base_rmse, base_mae, base_n = subset_mean(baseline, device, anchor_set)
        rows.append({
            "device": device,
            "regime": regime,
            "n_subset": base_n,
            "n_specialized": spec_n,
            "baseline_rmse": base_rmse,
            "specialized_rmse": spec_rmse,
            "rmse_delta": spec_rmse - base_rmse,
            "rmse_improve_pct": (base_rmse - spec_rmse) / base_rmse * 100 if base_rmse == base_rmse else float("nan"),
            "baseline_mae": base_mae,
            "specialized_mae": spec_mae,
        })

    table = pd.DataFrame(rows)
    out_dir = exp_dir / "kl_split_compare"
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "compare.csv", index=False)

    lines = ["# KL-split (plan A) specialized vs full-baseline comparison", ""]
    lines.append("Specialized regime models (recent95, F0) vs full multi-device MD_F0_n95 on the SAME test subset.")
    lines.append("Negative rmse_delta / positive improve% = specialized model is better.")
    lines.append("")
    lines.append("| device | regime | n | baseline RMSE | specialized RMSE | delta | improve% |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for r in rows:
        lines.append(
            "| {d} | {rg} | {n} | {b:.4f} | {s:.4f} | {dl:+.4f} | {imp:+.2f}% |".format(
                d=r["device"], rg=r["regime"], n=r["n_subset"], b=r["baseline_rmse"],
                s=r["specialized_rmse"], dl=r["rmse_delta"], imp=r["rmse_improve_pct"],
            )
        )
    # weighted overall over the specialized subsets
    if rows:
        tot_n = sum(r["n_subset"] for r in rows)
        base_w = sum(r["baseline_rmse"] * r["n_subset"] for r in rows) / tot_n
        spec_w = sum(r["specialized_rmse"] * r["n_subset"] for r in rows) / tot_n
        lines.append("")
        lines.append(f"Sample-weighted over all subsets: baseline={base_w:.4f}, specialized={spec_w:.4f}, "
                     f"improve={(base_w-spec_w)/base_w*100:+.2f}%")
    (out_dir / "summary.md").write_text("\n".join(lines))
    with open(out_dir / "summary.json", "w") as f:
        json.dump(rows, f, indent=2)

    print(table.to_string(index=False))
    print(f"\nOutputs: {out_dir}")


if __name__ == "__main__":
    main()
