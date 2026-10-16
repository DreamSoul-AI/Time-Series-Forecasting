"""Generate isolated hh101 O2O ST configs for the left-padding rerun."""

from __future__ import annotations

import csv
from copy import deepcopy
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_CONFIG_DIR = (
    PROJECT_ROOT
    / "output"
    / "exp_6house_o2o_uncapped_full_precision_20120720_20130725"
    / "configs"
)
EXP_NAME = "exp_hh101_o2o_uncapped_fp_leftpad_st_seed2_20260714"
EXP_DIR = Path("/root/autodl-tmp/experiments") / EXP_NAME


def source_configs() -> list[Path]:
    paths = sorted(
        SOURCE_CONFIG_DIR.glob("hh101_time_ST_o2o_LS*_nocap_fp_seed2.yml")
    )
    if len(paths) != 15:
        raise RuntimeError(f"Expected 15 hh101 ST source configs, found {len(paths)}")
    return paths


def build_config(source: dict) -> tuple[str, dict]:
    cfg = deepcopy(source)
    target_sensor = str(cfg["task"]["target_sensor"])
    run_name = f"hh101_time_ST_o2o_{target_sensor}_nocap_fp_leftpad_seed2"
    cfg["checkpoint"]["dir"] = str(EXP_DIR / run_name)
    cfg["control"]["subset"] = (
        f"hh101-20120720-20130725-15LS-o2o-{target_sensor}-"
        "uncapped-full-precision-time-leftpad"
    )
    cfg["experiment_note"] = (
        "hh101 O2O ST left-padding rerun. Source settings are unchanged: 6h "
        "context, 30min query, uncapped events, full-precision timestamps, "
        "global time order, per-device train normalization, batch64, MAE, and "
        "seed2. Context is left padded; timestamp precision is retained through "
        "time-feature construction; ST uses its standard all-scale direct decoder."
    )
    return run_name, cfg


def write_launcher(runs: list[tuple[str, Path]]) -> Path:
    path = EXP_DIR / "run_all.sh"
    lines = [
        "#!/usr/bin/env bash",
        "set -uo pipefail",
        f"cd {PROJECT_ROOT}",
        f"EXP_DIR={EXP_DIR}",
        'PARALLEL_FILE="$EXP_DIR/parallelism"',
        'MIN_FREE_GB="${MIN_FREE_GB:-3}"',
        "export OMP_NUM_THREADS=8",
        "export MKL_NUM_THREADS=8",
        "export PYTHONUNBUFFERED=1",
        'mkdir -p "$EXP_DIR/logs" "$EXP_DIR/status"',
        '[[ -f "$PARALLEL_FILE" ]] || printf "2\\n" > "$PARALLEL_FILE"',
        'DRIVER_LOG="$EXP_DIR/logs/run_all.log"',
        'echo "=== batch start $(date), parallelism=$(cat "$PARALLEL_FILE") ===" | tee -a "$DRIVER_LOG"',
        "",
        "run_one() {",
        '  local run_name="$1" cfg_path="$2"',
        '  local output_dir="$EXP_DIR/$run_name"',
        '  local log_path="$EXP_DIR/logs/${run_name}.log"',
        '  local status_path="$EXP_DIR/status/${run_name}.status"',
        '  if [[ -f "$output_dir/training_summary.json" ]]; then',
        '    echo "SKIPPED_EXISTING $(date)" > "$status_path"',
        "    return 0",
        "  fi",
        '  local free_kb=$(df --output=avail "$EXP_DIR" | tail -n 1)',
        '  if (( free_kb < MIN_FREE_GB * 1024 * 1024 )); then',
        '    echo "BLOCKED_LOW_DISK $(date)" > "$status_path"',
        "    return 75",
        "  fi",
        '  echo "RUNNING $(date)" > "$status_path"',
        '  echo "=== $run_name start $(date) ===" | tee -a "$DRIVER_LOG"',
        '  python3 src/train_timemixer.py --config "$cfg_path" --output_dir "$output_dir" >> "$log_path" 2>&1',
        "  local rc=$?",
        '  if [[ $rc -eq 0 && -f "$output_dir/training_summary.json" ]]; then',
        '    echo "DONE $(date)" > "$status_path"',
        '    echo "=== $run_name done $(date) ===" | tee -a "$DRIVER_LOG"',
        "  else",
        '    echo "FAILED rc=$rc $(date)" > "$status_path"',
        '    echo "=== $run_name failed rc=$rc $(date) ===" | tee -a "$DRIVER_LOG"',
        "  fi",
        "  return $rc",
        "}",
        "",
        "wait_for_slot() {",
        "  while true; do",
        "    local running limit",
        '    running=$(jobs -pr | wc -l)',
        '    limit=$(cat "$PARALLEL_FILE")',
        '    [[ "$limit" =~ ^[1-9][0-9]*$ ]] || exit 2',
        "    (( running < limit )) && return 0",
        "    sleep 5",
        "  done",
        "}",
        "",
    ]
    for run_name, cfg_path in runs:
        lines.extend(
            [
                "wait_for_slot",
                f"run_one {run_name!r} {str(cfg_path)!r} &",
                "",
            ]
        )
    lines.extend(
        [
            'while [[ "$(jobs -pr | wc -l)" -gt 0 ]]; do sleep 5; done',
            'echo "=== batch finish $(date) ===" | tee -a "$DRIVER_LOG"',
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def main() -> None:
    for path in (EXP_DIR / "configs", EXP_DIR / "logs", EXP_DIR / "status"):
        path.mkdir(parents=True, exist_ok=True)

    runs = []
    rows = []
    for source_path in source_configs():
        with source_path.open(encoding="utf-8") as fh:
            source = yaml.safe_load(fh)
        run_name, cfg = build_config(source)
        cfg_path = EXP_DIR / "configs" / f"{run_name}.yml"
        with cfg_path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=True)
        runs.append((run_name, cfg_path))
        rows.append(
            {
                "run_name": run_name,
                "config": cfg_path,
                "target_sensor": cfg["task"]["target_sensor"],
                "context_max_len": cfg["query_config"]["context_max_len"],
                "query_max_len": cfg["query_config"]["query_max_len"],
                "batch_size": cfg["dataset"]["batch_size"],
                "seed": cfg["control"]["seed"],
            }
        )

    manifest_path = EXP_DIR / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    launcher = write_launcher(runs)
    print(f"Experiment: {EXP_DIR}")
    print(f"Configs: {len(runs)}")
    print(f"Manifest: {manifest_path}")
    print(f"Launcher: {launcher}")


if __name__ == "__main__":
    main()
