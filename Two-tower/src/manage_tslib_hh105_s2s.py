"""Generate and summarize hh105 TSLib S2S tuning runs."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXP_ROOT = PROJECT_ROOT / "output" / "exp_tslib_hh105_s2s_20120720_20130725"
DATA_DIR = "/root/autodl-tmp/casas_hh_ls_20120720_20130725/splits"
MODELS = ("DLinear", "TSMixer", "PatchTST", "TimesNet", "TimeMixer")
TUNE_SENSORS = {
    "low": "LS008",
    "medium": "LS006",
    "high": "LS019",
}
LEARNING_RATES = (1e-4, 1e-3)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate-tune", "summarize-tune"))
    parser.add_argument("--exp-root", type=Path, default=DEFAULT_EXP_ROOT)
    return parser.parse_args()


def lr_slug(lr: float) -> str:
    return f"{lr:.0e}".replace("+", "").replace("-0", "-")


def run_name(model_name: str, sensor: str, lr: float) -> str:
    return f"tslib_{model_name.lower()}_{sensor}_lr{lr_slug(lr)}_seed2"


def config_for(model_name: str, sensor: str, lr: float, exp_root: Path) -> dict:
    name = run_name(model_name, sensor, lr)
    output_dir = exp_root / "tune" / name
    return {
        "control": {
            "data_name": "SmartHome",
            "model_name": f"tslib_{model_name.lower()}",
            "subset": f"hh105-20120720-20130725-{sensor}-s2s-next4-TSLib-{model_name}",
            "batch_size": 64,
            "num_workers": 4,
            "seed": 2,
            "run_lock": True,
        },
        "dataset": {
            "data_dir": DATA_DIR,
            "train_csv": "hh105_20120720_20130725_18LS_train.csv",
            "val_csv": "hh105_20120720_20130725_18LS_val.csv",
            "test_csv": "hh105_20120720_20130725_18LS_test.csv",
            "batch_size": 64,
            "num_workers": 4,
            "pin_memory": True,
            "dataset_mode": "single_device_forecast",
            "normalize_values": True,
            "value_normalization": "per_device",
        },
        "single_device_task": {
            "target_sensor": sensor,
            "hist_events": 32,
            "pred_events": 4,
            "context_max_len": 32,
            "include_aux_context": False,
        },
        "model": {
            "family": "tslib",
            "tslib_model": model_name,
            "tslib_root": "external/Time-Series-Library",
            "seq_len": 32,
            "context_max_len": 32,
            "pred_len": 4,
            "enc_in": 1,
            "d_model": 64,
            "d_ff": 128,
            "e_layers": 2,
            "n_heads": 4,
            "dropout": 0.1,
            "moving_avg": 25,
            "top_k": 3,
            "num_kernels": 6,
            "down_sampling_layers": 3,
            "down_sampling_window": 2,
            "down_sampling_method": "avg",
            "patch_len": 8,
            "patch_stride": 4,
        },
        "loss": {
            "binary_weight": 0.0,
            "count_weight": 0.0,
            "tte_weight": 0.0,
            "reg_weight": 1.0,
            "use_uncertainty": False,
        },
        "optimizer": {
            "name": "Adam",
            "lr": float(lr),
            "weight_decay": 0.0,
        },
        "scheduler": {"name": "none"},
        "train": {
            "epochs": 20,
            "grad_clip": 1.0,
            "device": "cuda",
            "early_stop": True,
            "patience": 5,
        },
        "checkpoint": {
            "dir": str(output_dir),
            "resume": False,
            "save_best": True,
        },
        "experiment_note": (
            "TSLib hh105 per-device next-event baseline; target history only; "
            "32 events -> next 4 events; model-global LR tuning on predeclared "
            "low/medium/high-frequency sensors; seed2."
        ),
    }


def launcher_text(entries: list[tuple[str, Path, Path]], exp_root: Path) -> str:
    lines = [
        "#!/usr/bin/env bash",
        "set -uo pipefail",
        f"cd {PROJECT_ROOT}",
        f"EXP_ROOT={exp_root}",
        'MAX_PARALLEL="${MAX_PARALLEL:-3}"',
        'mkdir -p "$EXP_ROOT/logs/tune" "$EXP_ROOT/status/tune"',
        'DRIVER_LOG="$EXP_ROOT/logs/tune_driver.log"',
        'echo "=== tune start $(date), MAX_PARALLEL=$MAX_PARALLEL ===" | tee -a "$DRIVER_LOG"',
        "",
        "run_one() {",
        '  local name="$1"',
        '  local config="$2"',
        '  local output="$3"',
        '  local log="$EXP_ROOT/logs/tune/${name}.log"',
        '  local status="$EXP_ROOT/status/tune/${name}.status"',
        '  if [[ -f "$output/training_summary.json" ]]; then',
        '    echo "SKIPPED_EXISTING $(date)" > "$status"',
        "    return 0",
        "  fi",
        '  echo "RUNNING $(date)" > "$status"',
        '  echo "=== $name start $(date) ===" | tee -a "$DRIVER_LOG"',
        '  python3 src/train.py --config "$config" --output_dir "$output" > "$log" 2>&1',
        "  local rc=$?",
        "  if [[ $rc -eq 0 ]]; then",
        '    echo "DONE $(date)" > "$status"',
        '    echo "=== $name done $(date) ===" | tee -a "$DRIVER_LOG"',
        "  else",
        '    echo "FAILED rc=$rc $(date)" > "$status"',
        '    echo "=== $name failed rc=$rc $(date) ===" | tee -a "$DRIVER_LOG"',
        "  fi",
        "  return $rc",
        "}",
        "",
    ]
    for name, config_path, output_path in entries:
        lines.extend(
            [
                f"run_one '{name}' '{config_path}' '{output_path}' &",
                'while [[ "$(jobs -pr | wc -l)" -ge "$MAX_PARALLEL" ]]; do',
                "  wait -n || true",
                "done",
                "",
            ]
        )
    lines.extend(["wait", 'echo "=== tune finished $(date) ===" | tee -a "$DRIVER_LOG"', ""])
    return "\n".join(lines)


def generate_tune(exp_root: Path):
    config_dir = exp_root / "configs" / "tune"
    config_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for model_name in MODELS:
        for lr in LEARNING_RATES:
            for sensor in TUNE_SENSORS.values():
                name = run_name(model_name, sensor, lr)
                config_path = config_dir / f"{name}.yml"
                config = config_for(model_name, sensor, lr, exp_root)
                config_path.write_text(
                    yaml.safe_dump(config, sort_keys=False, allow_unicode=False),
                    encoding="utf-8",
                )
                entries.append((name, config_path, Path(config["checkpoint"]["dir"])))

    launcher = exp_root / "run_tune.sh"
    launcher.write_text(launcher_text(entries, exp_root), encoding="utf-8")
    os.chmod(launcher, 0o755)
    manifest = {
        "models": list(MODELS),
        "sensors": TUNE_SENSORS,
        "learning_rates": list(LEARNING_RATES),
        "num_runs": len(entries),
        "selection_metric": "mean best_val_rmse across the three predeclared sensors",
        "launcher": str(launcher),
    }
    (exp_root / "tune_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


def summarize_tune(exp_root: Path):
    rows = []
    grouped = defaultdict(list)
    for model_name in MODELS:
        for lr in LEARNING_RATES:
            for sensor in TUNE_SENSORS.values():
                name = run_name(model_name, sensor, lr)
                summary_path = exp_root / "tune" / name / "training_summary.json"
                if not summary_path.exists():
                    rows.append({
                        "model": model_name,
                        "lr": lr,
                        "sensor": sensor,
                        "status": "missing",
                    })
                    continue
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                row = {
                    "model": model_name,
                    "lr": lr,
                    "sensor": sensor,
                    "status": summary.get("status"),
                    "best_val_rmse": summary.get("best_val_rmse"),
                    "best_epoch": summary.get("best_epoch"),
                    "actual_epochs": summary.get("actual_epochs"),
                    "total_time_sec": summary.get("total_time_sec"),
                    "test_norm_rmse": summary.get("test_normalized_metrics", {}).get("rmse"),
                }
                rows.append(row)
                if row["best_val_rmse"] is not None:
                    grouped[(model_name, lr)].append(float(row["best_val_rmse"]))

    results_path = exp_root / "tuning_results.csv"
    fields = [
        "model", "lr", "sensor", "status", "best_val_rmse", "best_epoch",
        "actual_epochs", "total_time_sec", "test_norm_rmse",
    ]
    with results_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    selected = {}
    aggregates = []
    required = len(TUNE_SENSORS)
    for model_name in MODELS:
        candidates = []
        for lr in LEARNING_RATES:
            values = grouped.get((model_name, lr), [])
            mean_rmse = sum(values) / len(values) if values else None
            aggregates.append({
                "model": model_name,
                "lr": lr,
                "completed_sensors": len(values),
                "mean_best_val_rmse": mean_rmse,
            })
            if len(values) == required:
                candidates.append((mean_rmse, lr))
        if candidates:
            mean_rmse, lr = min(candidates)
            selected[model_name] = {"lr": lr, "mean_best_val_rmse": mean_rmse}

    payload = {
        "required_sensors": TUNE_SENSORS,
        "selection_metric": "mean best_val_rmse",
        "aggregates": aggregates,
        "selected": selected,
        "complete": len(selected) == len(MODELS),
    }
    selected_path = exp_root / "selected_hyperparameters.json"
    selected_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"Per-run CSV: {results_path}")
    print(f"Selected hyperparameters: {selected_path}")


def main():
    args = parse_args()
    exp_root = args.exp_root.resolve()
    if args.action == "generate-tune":
        generate_tune(exp_root)
    else:
        summarize_tune(exp_root)


if __name__ == "__main__":
    main()
