"""Prepare paired MAE/MSE runs for uncapped HH101 M2M device-block order."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_EXP = PROJECT_ROOT / "output/exp_hh101_m2m_mahv_uncapped_loss_ablation_20260718"
EXP_DIR = (
    PROJECT_ROOT
    / "output/exp_hh101_m2m_mahv_uncapped_device_block_loss_ablation_20260723"
)
LOSSES = ("mae", "mse")


def build_config(loss_type: str) -> tuple[str, dict]:
    source_name = f"hh101_time_MAHV_uncapped_fp_{loss_type}_seed2"
    source_path = SOURCE_EXP / "configs" / f"{source_name}.yml"
    with source_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    run_name = f"hh101_block_MAHV_uncapped_fp_{loss_type}_seed2"
    config = deepcopy(config)
    config["checkpoint"]["dir"] = str(EXP_DIR / run_name)
    config["checkpoint"]["resume"] = False
    config["control"]["subset"] = (
        "hh101-20120720-20130725-15LS-m2m-uncapped-full-precision-"
        f"device-block-loss-{loss_type}"
    )
    config["query_config"]["per_device_event_order"] = "device_block"
    config["experiment_note"] = (
        "HH101 single-house M2M MAHV device-block order comparison. The validated "
        "6h history, 30min query, uncapped full-precision data, context left padding, "
        "per-device train normalization, batch64, and seed2 setup is unchanged from "
        f"the time-order loss ablation; only event order differs. Loss={loss_type}."
    )
    return run_name, config


def write_launcher(runs: list[tuple[str, Path]]) -> Path:
    launcher = EXP_DIR / "run_all.sh"
    lines = [
        "#!/usr/bin/env bash",
        "set -uo pipefail",
        f"cd {PROJECT_ROOT}",
        f"EXP_DIR={EXP_DIR}",
        'mkdir -p "$EXP_DIR/logs" "$EXP_DIR/status"',
        "export OMP_NUM_THREADS=8",
        "export MKL_NUM_THREADS=8",
        "export PYTHONUNBUFFERED=1",
        'DRIVER_LOG="$EXP_DIR/launcher.log"',
        'if ! python3 -c \'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)\'; then',
        '  echo "CUDA unavailable" | tee -a "$DRIVER_LOG"',
        "  exit 2",
        "fi",
        'echo "START $(date)" | tee -a "$DRIVER_LOG"',
        "",
        "run_one() {",
        '  local run_name="$1"',
        '  local config_path="$2"',
        '  local output_dir="$EXP_DIR/$run_name"',
        '  local log_path="$EXP_DIR/logs/${run_name}.log"',
        '  local status_path="$EXP_DIR/status/${run_name}.status"',
        '  if [[ -f "$output_dir/training_summary.json" ]]; then',
        '    echo "SKIPPED_EXISTING $(date)" > "$status_path"',
        "    return 0",
        "  fi",
        '  echo "RUNNING $(date)" > "$status_path"',
        '  echo "RUN $run_name $(date)" | tee -a "$DRIVER_LOG"',
        '  python3 src/train.py --config "$config_path" --output_dir "$output_dir" >> "$log_path" 2>&1',
        "  local rc=$?",
        "  if [[ $rc -eq 0 ]]; then",
        '    echo "DONE $(date)" > "$status_path"',
        "  else",
        '    echo "FAILED rc=$rc $(date)" > "$status_path"',
        "  fi",
        '  echo "FINISH $run_name rc=$rc $(date)" | tee -a "$DRIVER_LOG"',
        "  return $rc",
        "}",
        "",
    ]
    for run_name, config_path in runs:
        lines.append(f"run_one {run_name!r} {str(config_path)!r} &")
    lines.extend(
        [
            "wait",
            'echo "ALL_FINISHED $(date)" | tee -a "$DRIVER_LOG"',
        ]
    )
    launcher.write_text("\n".join(lines) + "\n", encoding="utf-8")
    launcher.chmod(0o755)
    return launcher


def main() -> None:
    config_dir = EXP_DIR / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    (EXP_DIR / "logs").mkdir(exist_ok=True)
    (EXP_DIR / "status").mkdir(exist_ok=True)

    runs = []
    for loss_type in LOSSES:
        run_name, config = build_config(loss_type)
        config_path = config_dir / f"{run_name}.yml"
        with config_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(config, handle, sort_keys=False)
        runs.append((run_name, config_path))

    launcher = write_launcher(runs)
    print(f"Prepared {len(runs)} runs in {EXP_DIR}")
    print(f"Launcher: {launcher}")


if __name__ == "__main__":
    main()
