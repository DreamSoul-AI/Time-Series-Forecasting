"""Prepare global time/device embedding ablations for HH101 M2M MAHV."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_CONFIG = (
    PROJECT_ROOT
    / "output/exp_hh101_m2m_mahv_uncapped_loss_ablation_20260718/configs/"
    "hh101_time_MAHV_uncapped_fp_mse_seed2.yml"
)
EXP_DIR = PROJECT_ROOT / "output/exp_hh101_m2m_mahv_embedding_ablation_20260801"
ABLATIONS = {
    "no_time_embedding": {
        "use_device_embedding": True,
        "use_time_embedding": False,
    },
    "no_device_embedding": {
        "use_device_embedding": False,
        "use_time_embedding": True,
    },
    "no_device_time_embedding": {
        "use_device_embedding": False,
        "use_time_embedding": False,
    },
}


def build_config(ablation_name: str, embedding_flags: dict[str, bool]) -> tuple[str, dict]:
    with SOURCE_CONFIG.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    run_name = f"hh101_time_MAHV_uncapped_fp_mse_{ablation_name}_seed2"
    config = deepcopy(config)
    config["checkpoint"]["dir"] = str(EXP_DIR / run_name)
    config["checkpoint"]["resume"] = False
    config["control"]["subset"] = (
        "hh101-20120720-20130725-15LS-m2m-uncapped-full-precision-"
        f"time-order-mse-{ablation_name.replace('_', '-')}"
    )
    config["model"].update(embedding_flags)
    config["query_config"]["per_device_event_order"] = "time"
    config["loss"]["regression_type"] = "mse"
    disabled = [
        name
        for name, enabled in (
            ("device", embedding_flags["use_device_embedding"]),
            ("time", embedding_flags["use_time_embedding"]),
        )
        if not enabled
    ]
    disabled_label = " and ".join(disabled)
    embedding_noun = "embeddings are" if len(disabled) > 1 else "embedding is"
    config["experiment_note"] = (
        f"HH101 M2M MAHV global {disabled_label}-embedding ablation. The "
        f"{disabled_label} {embedding_noun} disabled in the TimeMixer context backbone, MAHV metadata "
        "keys, and query tower. Window construction, time ordering, per-device "
        "normalization, target routing, masks, uncapped full-precision data, "
        "left padding, MSE loss, batch64, and seed2 are unchanged from the full "
        "time-order baseline."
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
    for ablation_name, embedding_flags in ABLATIONS.items():
        run_name, config = build_config(ablation_name, embedding_flags)
        config_path = config_dir / f"{run_name}.yml"
        with config_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(config, handle, sort_keys=False)
        runs.append((run_name, config_path))

    launcher = write_launcher(runs)
    print(f"Prepared {len(runs)} runs in {EXP_DIR}")
    print(f"Launcher: {launcher}")


if __name__ == "__main__":
    main()
