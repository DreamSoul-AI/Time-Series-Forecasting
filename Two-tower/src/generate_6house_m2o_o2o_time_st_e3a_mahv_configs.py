"""Generate the filtered six-house M2O/O2O time-order experiment configs.

This run intentionally excludes MAH and device-block ordering:
107 target sensors * 2 tasks * 3 models * 1 order = 642 runs.
"""

from __future__ import annotations

import csv
from pathlib import Path

import yaml

import generate_6house_m2o_o2o_cap4_order_configs as dual_gen
import generate_6house_st_m2o_o2o_cap4_order_configs as st_gen
from generate_6house_m2m_cap4_order_configs import (
    HOUSES,
    QUERY_PER_DEVICE_CAP,
    SEED,
    load_all_split_devices,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXP_NAME = "exp_6house_m2o_o2o_time_st_e3a_mahv_20120720_20130725"
EXP_DIR = PROJECT_ROOT / "output" / EXP_NAME
TASKS = ("m2o", "o2o")
MODELS = ("ST", "E3a", "MAHV")
ORDER_LABEL = "time"
ORDER_VALUE = "time"


def safe_name(value: str) -> str:
    return str(value).replace("/", "_").replace(":", "_")


def build_config(
    task_mode: str,
    house: str,
    prefix: str,
    devices: list[str],
    target_sensor: str,
    model_name: str,
) -> tuple[str, dict]:
    target_label = safe_name(target_sensor)
    if model_name == "ST":
        run_name = f"{house}_{ORDER_LABEL}_ST_{task_mode}_{target_label}_cap4_seed{SEED}"
        cfg = st_gen.build_config(
            task_mode=task_mode,
            house=house,
            prefix=prefix,
            devices=devices,
            target_sensor=target_sensor,
            order_label=ORDER_LABEL,
            order_value=ORDER_VALUE,
        )
    else:
        run_name = f"{house}_{ORDER_LABEL}_{model_name}_{task_mode}_{target_label}_cap4_seed{SEED}"
        cfg = dual_gen.build_config(
            task_mode=task_mode,
            house=house,
            prefix=prefix,
            devices=devices,
            target_sensor=target_sensor,
            model_name=model_name,
            order_label=ORDER_LABEL,
            order_value=ORDER_VALUE,
        )

    cfg["checkpoint"]["dir"] = f"output/{EXP_NAME}/{run_name}"
    cfg.setdefault("control", {})["subset"] = (
        f"{house}-20120720-20130725-{len(devices)}LS-"
        f"{task_mode}-{target_label}-qcap{QUERY_PER_DEVICE_CAP}-{ORDER_LABEL}-filtered"
    )
    cfg["experiment_note"] = (
        cfg.get("experiment_note", "")
        + " Filtered formal 2O run: time order only; models ST/E3a/MAHV."
    )
    return run_name, cfg


def write_run_script(runs: list[tuple[str, Path, str]]) -> Path:
    run_script = EXP_DIR / "run_batch_parallel.sh"
    lines = [
        "#!/usr/bin/env bash",
        "set -uo pipefail",
        "cd /root/Smart-Home-Assistant-pushu/Two-tower",
        f"EXP_DIR={EXP_DIR}",
        'MAX_PARALLEL="${MAX_PARALLEL:-3}"',
        'mkdir -p "$EXP_DIR/logs" "$EXP_DIR/status"',
        'DRIVER_LOG="$EXP_DIR/logs/batch_driver.log"',
        'echo "=== batch start $(date), MAX_PARALLEL=$MAX_PARALLEL ===" | tee -a "$DRIVER_LOG"',
        "",
        "run_one() {",
        '  local run_name="$1"',
        '  local cfg_path="$2"',
        '  local model_name="$3"',
        '  local log_path="$EXP_DIR/logs/${run_name}.log"',
        '  local status_path="$EXP_DIR/status/${run_name}.status"',
        '  local output_dir="$EXP_DIR/$run_name"',
        '  local summary_path="$output_dir/training_summary.json"',
        '  if [[ -f "$summary_path" ]]; then',
        '    echo "SKIPPED_EXISTING $(date)" > "$status_path"',
        '    echo "=== $run_name skipped existing $(date) ===" | tee -a "$DRIVER_LOG"',
        "    return 0",
        "  fi",
        '  echo "RUNNING $(date)" > "$status_path"',
        '  echo "=== $run_name start $(date) ===" | tee -a "$DRIVER_LOG"',
        '  if [[ "$model_name" == "ST" ]]; then',
        '    python3 src/train_timemixer.py --config "$cfg_path" --output_dir "$output_dir" >> "$log_path" 2>&1',
        "  else",
        '    python3 src/train.py --config "$cfg_path" --output_dir "$output_dir" >> "$log_path" 2>&1',
        "  fi",
        "  local rc=$?",
        "  if [[ $rc -eq 0 ]]; then",
        '    echo "DONE $(date)" > "$status_path"',
        '    echo "=== $run_name done $(date) ===" | tee -a "$DRIVER_LOG"',
        "  else",
        '    echo "FAILED rc=$rc $(date)" > "$status_path"',
        '    echo "=== $run_name failed rc=$rc $(date) ===" | tee -a "$DRIVER_LOG"',
        "  fi",
        "  return $rc",
        "}",
        "",
    ]
    for run_name, cfg_path, model_name in runs:
        lines.extend(
            [
                f"run_one {run_name!r} {str(cfg_path)!r} {model_name!r} &",
                'while [[ "$(jobs -pr | wc -l)" -ge "$MAX_PARALLEL" ]]; do',
                "  wait -n || true",
                "done",
                "",
            ]
        )
    lines.extend(
        [
            'while [[ "$(jobs -pr | wc -l)" -gt 0 ]]; do',
            "  wait -n || true",
            "done",
            'echo "=== batch finish $(date) ===" | tee -a "$DRIVER_LOG"',
        ]
    )
    run_script.write_text("\n".join(lines) + "\n", encoding="utf-8")
    run_script.chmod(0o755)
    return run_script


def main() -> None:
    devices_by_house = load_all_split_devices()
    config_dir = EXP_DIR / "configs"
    for path in (config_dir, EXP_DIR / "logs", EXP_DIR / "status", EXP_DIR / "summary"):
        path.mkdir(parents=True, exist_ok=True)

    manifest_path = EXP_DIR / "manifest.csv"
    runs: list[tuple[str, Path, str]] = []
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "run_name",
                "config",
                "task",
                "house",
                "target_sensor",
                "order_label",
                "order_value",
                "model",
                "selected_devices",
                "query_max_len",
            ]
        )
        for task_mode in TASKS:
            for house, prefix in HOUSES.items():
                devices = devices_by_house[house]
                for target_sensor in devices:
                    for model_name in MODELS:
                        run_name, cfg = build_config(
                            task_mode=task_mode,
                            house=house,
                            prefix=prefix,
                            devices=devices,
                            target_sensor=target_sensor,
                            model_name=model_name,
                        )
                        cfg_path = config_dir / f"{run_name}.yml"
                        with cfg_path.open("w", encoding="utf-8") as cfg_fh:
                            yaml.safe_dump(cfg, cfg_fh, sort_keys=False, allow_unicode=True)
                        runs.append((run_name, cfg_path, model_name))
                        writer.writerow(
                            [
                                run_name,
                                cfg_path,
                                task_mode,
                                house,
                                target_sensor,
                                ORDER_LABEL,
                                ORDER_VALUE,
                                model_name,
                                len(devices),
                                QUERY_PER_DEVICE_CAP,
                            ]
                        )

    run_script = write_run_script(runs)
    print(f"Wrote {len(runs)} configs to {config_dir}")
    print(f"Manifest: {manifest_path}")
    print(f"Run script: {run_script}")
    for house, devices in devices_by_house.items():
        print(f"{house}: {len(devices)} target devices, {len(devices) * len(TASKS) * len(MODELS)} configs")


if __name__ == "__main__":
    main()
