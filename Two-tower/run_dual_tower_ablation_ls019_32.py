#!/usr/bin/env python3
"""Run LS019 single-device ablation suites and collect metrics."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
TRAIN_SCRIPT = PROJECT_ROOT / "src" / "train.py"


def _fmt_delta(new_value: float | None, ref_value: float | None) -> str:
    if new_value is None or ref_value is None:
        return "N/A"
    return f"{new_value - ref_value:+.6f}"


SUITES = {
    "b": {
        "output_root": PROJECT_ROOT / "output" / "exp_ls019_dt_ablation32",
        "report_title": "# LS019 Dual-Tower Ablation Report",
        "baselines": [
            {
                "exp_group": "B0_TM_32_noaux_existing",
                "model": "TimeMixer",
                "variant": "existing",
                "seed": 2,
                "run_name": "E3_TM_32_noaux_seed2",
                "summary_path": PROJECT_ROOT
                / "output"
                / "exp_ls019_ctx_compare"
                / "E3_TM_32_noaux_seed2"
                / "training_summary.json",
            },
            {
                "exp_group": "B1_DT_32_legacy_existing",
                "model": "DualTower",
                "variant": "legacy_existing",
                "seed": 2,
                "run_name": "E4_DT_32_noaux_seed2",
                "summary_path": PROJECT_ROOT
                / "output"
                / "exp_ls019_ctx_compare"
                / "E4_DT_32_noaux_seed2"
                / "training_summary.json",
            },
        ],
        "experiments": [
            {
                "exp_group": "B2_DT_32_tmctx_full",
                "model": "DualTower",
                "variant": "tmctx_full",
                "seed": 2,
                "run_name": "B2_DT_32_tmctx_full_seed2",
                "config_path": PROJECT_ROOT / "config_dt_ls019_32_noaux_tmctx_full.yml",
            },
            {
                "exp_group": "B3_DT_32_tmctx_noRoleEmb",
                "model": "DualTower",
                "variant": "tmctx_no_role",
                "seed": 2,
                "run_name": "B3_DT_32_tmctx_noRoleEmb_seed2",
                "config_path": PROJECT_ROOT / "config_dt_ls019_32_noaux_tmctx_no_role.yml",
            },
            {
                "exp_group": "B4_DT_32_tmctx_identityQuery",
                "model": "DualTower",
                "variant": "tmctx_identity_query",
                "seed": 2,
                "run_name": "B4_DT_32_tmctx_identityQuery_seed2",
                "config_path": PROJECT_ROOT / "config_dt_ls019_32_noaux_tmctx_identity_query.yml",
            },
            {
                "exp_group": "B5_DT_32_tmctx_noCrossAttn",
                "model": "DualTower",
                "variant": "tmctx_no_cross_attention",
                "seed": 2,
                "run_name": "B5_DT_32_tmctx_noCrossAttn_seed2",
                "config_path": PROJECT_ROOT / "config_dt_ls019_32_noaux_tmctx_context_broadcast.yml",
            },
        ],
        "optional_experiments": [
            {
                "exp_group": "B6_DT_32_tmctx_headCheck",
                "model": "DualTower",
                "variant": "tmctx_mlp_head",
                "seed": 2,
                "run_name": "B6_DT_32_tmctx_headCheck_seed2",
                "config_path": PROJECT_ROOT / "config_dt_ls019_32_noaux_tmctx_mlp_head.yml",
            },
        ],
    },
    "c": {
        "output_root": PROJECT_ROOT / "output" / "exp_b2_vs_timemixer",
        "report_title": "# B2 vs TimeMixer Attribution Report",
        "baselines": [
            {
                "exp_group": "C0_TM_full_existing",
                "model": "TimeMixer",
                "variant": "existing",
                "seed": 2,
                "run_name": "E3_TM_32_noaux_seed2",
                "summary_path": PROJECT_ROOT
                / "output"
                / "exp_ls019_ctx_compare"
                / "E3_TM_32_noaux_seed2"
                / "training_summary.json",
            },
            {
                "exp_group": "B1_DT_32_legacy_existing",
                "model": "DualTower",
                "variant": "legacy_existing",
                "seed": 2,
                "run_name": "E4_DT_32_noaux_seed2",
                "summary_path": PROJECT_ROOT
                / "output"
                / "exp_ls019_ctx_compare"
                / "E4_DT_32_noaux_seed2"
                / "training_summary.json",
            },
            {
                "exp_group": "B2_DT_32_tmctx_full_existing",
                "model": "DualTower",
                "variant": "tmctx_full_existing",
                "seed": 2,
                "run_name": "B2_DT_32_tmctx_full_seed2_existing",
                "summary_path": PROJECT_ROOT
                / "output"
                / "exp_ls019_dt_ablation32"
                / "B2_DT_32_tmctx_full_seed2"
                / "training_summary.json",
            },
        ],
        "experiments": [
            {
                "exp_group": "C1_TM_in_dualtower_direct_decoder",
                "model": "DualTower",
                "variant": "timemixer_direct_decoder",
                "seed": 2,
                "run_name": "C1_TM_in_dualtower_direct_decoder_seed2",
                "config_path": PROJECT_ROOT / "config_dt_ls019_32_noaux_tmctx_direct_decoder.yml",
            },
            {
                "exp_group": "C2_TM_hidden_simple_head",
                "model": "DualTower",
                "variant": "timemixer_context_hidden_head",
                "seed": 2,
                "run_name": "C2_TM_hidden_simple_head_seed2",
                "config_path": PROJECT_ROOT / "config_dt_ls019_32_noaux_tmctx_hidden_head.yml",
            },
            {
                "exp_group": "C3_TMctx_horizon_query",
                "model": "DualTower",
                "variant": "timemixer_horizon_sensor_query",
                "seed": 2,
                "run_name": "C3_TMctx_horizon_query_seed2",
                "config_path": PROJECT_ROOT / "config_dt_ls019_32_noaux_tmctx_horizon_query.yml",
            },
            {
                "exp_group": "C4_TMctx_minimal_query",
                "model": "DualTower",
                "variant": "timemixer_horizon_only_query",
                "seed": 2,
                "run_name": "C4_TMctx_minimal_query_seed2",
                "config_path": PROJECT_ROOT / "config_dt_ls019_32_noaux_tmctx_minimal_query.yml",
            },
            {
                "exp_group": "C5_B2_no_early_stop",
                "model": "DualTower",
                "variant": "b2_no_early_stop",
                "seed": 2,
                "run_name": "C5_B2_no_early_stop_seed2",
                "config_path": PROJECT_ROOT / "config_dt_ls019_32_noaux_tmctx_full_no_early_stop.yml",
            },
        ],
        "optional_experiments": [],
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LS019 ablation suites.")
    parser.add_argument(
        "--suite",
        choices=sorted(SUITES.keys()),
        default="b",
        help="实验套件：b 为上一轮 Dual-Tower 消融，c 为 B2 vs TimeMixer 归因实验。",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable used to launch training.",
    )
    parser.add_argument(
        "--rerun",
        action="store_true",
        help="Rerun experiments even if training_summary.json already exists.",
    )
    parser.add_argument(
        "--include-head-check",
        action="store_true",
        help="Only meaningful for suite=b: also run the optional B6 head-check experiment.",
    )
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Optional exp_group filter.",
    )
    return parser.parse_args()


def ensure_output_layout(output_root: Path) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    configs_dir = output_root / "configs"
    configs_dir.mkdir(parents=True, exist_ok=True)
    return configs_dir


def selected_experiments(args: argparse.Namespace, suite_cfg: dict) -> list[dict]:
    experiments = list(suite_cfg["experiments"])
    if args.suite == "b" and args.include_head_check:
        experiments.extend(suite_cfg["optional_experiments"])
    if not args.only:
        return experiments
    requested = set(args.only)
    return [exp for exp in experiments if exp["exp_group"] in requested]


def snapshot_config(config_path: Path, run_name: str, configs_dir: Path) -> None:
    shutil.copy2(config_path, configs_dir / f"{run_name}.yml")


def run_experiment(
    exp: dict,
    python_executable: str,
    configs_dir: Path,
    rerun: bool,
    output_root: Path,
) -> Path:
    config_path = Path(exp["config_path"])
    output_dir = output_root / exp["run_name"]
    summary_path = output_dir / "training_summary.json"

    snapshot_config(config_path, exp["run_name"], configs_dir)

    if summary_path.exists() and not rerun:
        print(f"[skip] {exp['exp_group']} -> {summary_path}")
        return summary_path

    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        python_executable,
        str(TRAIN_SCRIPT),
        "--config",
        str(config_path),
        "--output_dir",
        str(output_dir),
    ]
    print(f"[run] {' '.join(command)}")
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing training summary: {summary_path}")
    return summary_path


def load_summary_metrics(entry: dict) -> dict:
    summary_path = Path(entry["summary_path"])
    with summary_path.open("r", encoding="utf-8") as f:
        summary = json.load(f)

    test_metrics = summary.get("test_prediction_metrics", {})
    return {
        "exp_group": entry["exp_group"],
        "model": entry["model"],
        "variant": entry["variant"],
        "seed": entry["seed"],
        "run_name": entry["run_name"],
        "status": summary.get("status"),
        "best_val_rmse_norm": summary.get("best_val_rmse"),
        "test_mae_raw": test_metrics.get("mae"),
        "test_rmse_raw": test_metrics.get("rmse"),
        "best_epoch": summary.get("best_epoch"),
        "total_time_sec": summary.get("total_time_sec"),
        "summary_path": str(summary_path),
    }


def write_metrics(rows: list[dict], output_root: Path) -> None:
    csv_path = output_root / "metrics_summary.csv"
    json_path = output_root / "metrics_summary.json"
    fieldnames = [
        "exp_group",
        "model",
        "variant",
        "seed",
        "run_name",
        "status",
        "best_val_rmse_norm",
        "test_mae_raw",
        "test_rmse_raw",
        "best_epoch",
        "total_time_sec",
        "summary_path",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)


def build_report_b(rows: list[dict], title: str) -> str:
    by_group = {row["exp_group"]: row for row in rows}
    b0 = by_group.get("B0_TM_32_noaux_existing")
    b1 = by_group.get("B1_DT_32_legacy_existing")
    b2 = by_group.get("B2_DT_32_tmctx_full")
    b3 = by_group.get("B3_DT_32_tmctx_noRoleEmb")
    b4 = by_group.get("B4_DT_32_tmctx_identityQuery")
    b5 = by_group.get("B5_DT_32_tmctx_noCrossAttn")
    b6 = by_group.get("B6_DT_32_tmctx_headCheck")

    lines = [
        title,
        "",
        "单 seed (`seed=2`) 定位性实验，不用于统计稳健性结论。",
        "",
        "## Metrics",
    ]

    ordered_groups = [
        "B0_TM_32_noaux_existing",
        "B1_DT_32_legacy_existing",
        "B2_DT_32_tmctx_full",
        "B3_DT_32_tmctx_noRoleEmb",
        "B4_DT_32_tmctx_identityQuery",
        "B5_DT_32_tmctx_noCrossAttn",
        "B6_DT_32_tmctx_headCheck",
    ]
    for group in ordered_groups:
        row = by_group.get(group)
        if row is None:
            continue
        lines.append(
            f"- `{group}`: val_rmse={row['best_val_rmse_norm']:.6f}, "
            f"test_mae={row['test_mae_raw']:.6f}, test_rmse={row['test_rmse_raw']:.6f}"
        )

    lines.extend(["", "## Interpretation"])
    if b1 and b2:
        lines.append(
            f"- `B2 - B1` 的验证 RMSE 变化为 `{_fmt_delta(b2['best_val_rmse_norm'], b1['best_val_rmse_norm'])}`。"
        )
        if b2["best_val_rmse_norm"] < b1["best_val_rmse_norm"]:
            lines.append("- 把 context backbone 从 `legacy` 换成 `timemixer_full` 后有改善，说明 `legacy` backbone 是主要可疑来源。")
        else:
            lines.append("- 对齐 `timemixer_full` 后没有改善，说明问题更可能在双塔新增结构而非 context backbone。")
    if b2 and b3:
        lines.append(
            f"- 去掉 role embedding 后，`B3 - B2` 的验证 RMSE 变化为 `{_fmt_delta(b3['best_val_rmse_norm'], b2['best_val_rmse_norm'])}`。"
        )
    if b2 and b4:
        lines.append(
            f"- 让 query 退化为 `device_emb + time_emb` 后，`B4 - B2` 的验证 RMSE 变化为 `{_fmt_delta(b4['best_val_rmse_norm'], b2['best_val_rmse_norm'])}`。"
        )
    if b2 and b5:
        lines.append(
            f"- 用 pooled context 广播替代 cross-attention 后，`B5 - B2` 的验证 RMSE 变化为 `{_fmt_delta(b5['best_val_rmse_norm'], b2['best_val_rmse_norm'])}`。"
        )
    if b2 and b6:
        lines.append(
            f"- 把线性头换成 MLP 头后，`B6 - B2` 的验证 RMSE 变化为 `{_fmt_delta(b6['best_val_rmse_norm'], b2['best_val_rmse_norm'])}`。"
        )

    candidate_groups = [
        "B2_DT_32_tmctx_full",
        "B3_DT_32_tmctx_noRoleEmb",
        "B4_DT_32_tmctx_identityQuery",
        "B5_DT_32_tmctx_noCrossAttn",
        "B6_DT_32_tmctx_headCheck",
    ]
    candidates = [by_group[group] for group in candidate_groups if group in by_group]
    if candidates:
        best_candidate = min(candidates, key=lambda row: row["best_val_rmse_norm"])
        lines.append(
            f"- 新跑变体里最好的单次结果是 `{best_candidate['exp_group']}`，其验证 RMSE 为 `{best_candidate['best_val_rmse_norm']:.6f}`。"
        )
        if b0 is not None:
            lines.append(
                f"- 相比现有 `TimeMixer` 基线，最佳新变体的验证 RMSE 差值为 `{_fmt_delta(best_candidate['best_val_rmse_norm'], b0['best_val_rmse_norm'])}`。"
            )

    return "\n".join(lines) + "\n"


def build_report_c(rows: list[dict], title: str) -> str:
    by_group = {row["exp_group"]: row for row in rows}
    c0 = by_group.get("C0_TM_full_existing")
    b1_existing = by_group.get("B1_DT_32_legacy_existing")
    b2_existing = by_group.get("B2_DT_32_tmctx_full_existing")
    c1 = by_group.get("C1_TM_in_dualtower_direct_decoder")
    c2 = by_group.get("C2_TM_hidden_simple_head")
    c3 = by_group.get("C3_TMctx_horizon_query")
    c4 = by_group.get("C4_TMctx_minimal_query")
    c5 = by_group.get("C5_B2_no_early_stop")

    lines = [
        title,
        "",
        "单 seed (`seed=2`) 定位性实验，不用于统计稳健性结论。",
        "",
        "## Metrics",
    ]
    ordered_groups = [
        "C0_TM_full_existing",
        "B1_DT_32_legacy_existing",
        "B2_DT_32_tmctx_full_existing",
        "C1_TM_in_dualtower_direct_decoder",
        "C2_TM_hidden_simple_head",
        "C3_TMctx_horizon_query",
        "C4_TMctx_minimal_query",
        "C5_B2_no_early_stop",
    ]
    for group in ordered_groups:
        row = by_group.get(group)
        if row is None:
            continue
        lines.append(
            f"- `{group}`: val_rmse={row['best_val_rmse_norm']:.6f}, "
            f"test_mae={row['test_mae_raw']:.6f}, test_rmse={row['test_rmse_raw']:.6f}"
        )

    lines.extend(["", "## Interpretation"])
    if b1_existing and b2_existing:
        lines.append(
            f"- `B2_existing - B1_legacy` 的验证 RMSE 变化为 `{_fmt_delta(b2_existing['best_val_rmse_norm'], b1_existing['best_val_rmse_norm'])}`。"
        )
    if c0 and c1:
        lines.append(
            f"- `C1 - C0` 的验证 RMSE 变化为 `{_fmt_delta(c1['best_val_rmse_norm'], c0['best_val_rmse_norm'])}`。"
        )
        if c1["best_val_rmse_norm"] <= c0["best_val_rmse_norm"] + 0.02:
            lines.append("- `TimeMixer` 原生 decoder 在 `Dual-Tower` 代码路径中仍能接近纯 `TimeMixer`，decoder 替换很可能是主要差距来源。")
        else:
            lines.append("- 即使直接复用 `TimeMixer` 原生 decoder，结果仍明显差于纯 `TimeMixer`，说明问题不只在 decoder 替换。")
    if c1 and c2:
        lines.append(
            f"- `C2 - C1` 的验证 RMSE 变化为 `{_fmt_delta(c2['best_val_rmse_norm'], c1['best_val_rmse_norm'])}`。"
        )
    if b2_existing and c3:
        lines.append(
            f"- `C3 - B2_existing` 的验证 RMSE 变化为 `{_fmt_delta(c3['best_val_rmse_norm'], b2_existing['best_val_rmse_norm'])}`。"
        )
    if b2_existing and c4:
        lines.append(
            f"- `C4 - B2_existing` 的验证 RMSE 变化为 `{_fmt_delta(c4['best_val_rmse_norm'], b2_existing['best_val_rmse_norm'])}`。"
        )
    if b2_existing and c5:
        lines.append(
            f"- `C5 - B2_existing` 的验证 RMSE 变化为 `{_fmt_delta(c5['best_val_rmse_norm'], b2_existing['best_val_rmse_norm'])}`。"
        )
        lines.append(
            f"- `B2_existing` 的最佳 epoch 是 `{b2_existing['best_epoch']}`，`C5` 的最佳 epoch 是 `{c5['best_epoch']}`。"
        )

    candidate_groups = [
        "C1_TM_in_dualtower_direct_decoder",
        "C2_TM_hidden_simple_head",
        "C3_TMctx_horizon_query",
        "C4_TMctx_minimal_query",
        "C5_B2_no_early_stop",
    ]
    candidates = [by_group[group] for group in candidate_groups if group in by_group]
    if candidates:
        best_candidate = min(candidates, key=lambda row: row["best_val_rmse_norm"])
        lines.append(
            f"- 新跑归因实验里最好的单次结果是 `{best_candidate['exp_group']}`，其验证 RMSE 为 `{best_candidate['best_val_rmse_norm']:.6f}`。"
        )
        if c0 is not None:
            lines.append(
                f"- 相比纯 `TimeMixer` 基线，最佳新变体的验证 RMSE 差值为 `{_fmt_delta(best_candidate['best_val_rmse_norm'], c0['best_val_rmse_norm'])}`。"
            )

    return "\n".join(lines) + "\n"


def write_report(rows: list[dict], output_root: Path, suite: str) -> None:
    report_path = output_root / "ablation_report.md"
    report_title = SUITES[suite]["report_title"]
    if suite == "c":
        report = build_report_c(rows, report_title)
    else:
        report = build_report_b(rows, report_title)
    report_path.write_text(report, encoding="utf-8")


def main() -> None:
    args = parse_args()
    suite_cfg = SUITES[args.suite]
    output_root = suite_cfg["output_root"]
    configs_dir = ensure_output_layout(output_root)
    experiments = selected_experiments(args, suite_cfg)
    if not experiments:
        raise ValueError("No experiments selected. Check --only filters.")

    for exp in experiments:
        summary_path = run_experiment(
            exp=exp,
            python_executable=args.python,
            configs_dir=configs_dir,
            rerun=args.rerun,
            output_root=output_root,
        )
        exp["summary_path"] = summary_path

    all_rows = [load_summary_metrics(entry) for entry in suite_cfg["baselines"]]
    all_rows.extend(load_summary_metrics(entry) for entry in experiments)
    write_metrics(all_rows, output_root)
    write_report(all_rows, output_root, args.suite)

    print(f"[done] metrics: {output_root / 'metrics_summary.csv'}")
    print(f"[done] report: {output_root / 'ablation_report.md'}")


if __name__ == "__main__":
    main()
