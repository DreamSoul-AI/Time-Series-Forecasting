"""Generate hh105 full-precision uncapped O2O baseline runs."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/root/autodl-tmp/casas_hh_ls_20120720_20130725_full_precision")
DATA_DIR = DATA_ROOT / "splits"
LENGTH_STATS = DATA_ROOT / "metadata" / "o2o_length_stats.csv"
DEFAULT_EXP_ROOT = (
    PROJECT_ROOT / "output" /
    "exp_tslib_hh105_o2o_uncapped_full_precision_20120720_20130725"
)

SENSORS = (
    "LS001", "LS002", "LS003", "LS004", "LS005",
    "LS006", "LS007", "LS008", "LS010", "LS012",
    "LS014", "LS015", "LS017", "LS018", "LS019",
)
TSLIB_MODELS = ("DLinear", "TSMixer", "PatchTST", "TimesNet", "TimeMixer")
CURRENT_TIMEMIXER = "TimeMixer-CT"
TRANSFERRED_LRS = {
    "DLinear": 1e-4,
    "TSMixer": 1e-3,
    "PatchTST": 1e-4,
    "TimesNet": 1e-4,
    "TimeMixer": 1e-3,
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate",))
    parser.add_argument("--exp-root", type=Path, default=DEFAULT_EXP_ROOT)
    return parser.parse_args()


def load_hh105_lengths() -> dict[str, dict[str, int | float]]:
    rows = {}
    with LENGTH_STATS.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["house"] != "hh105":
                continue
            sensor = row["target_sensor"]
            rows[sensor] = {
                "context_max_len": int(row["context_max_len"]),
                "query_max_len": int(row["query_max_len"]),
                "padded_pair_tokens": int(row["padded_pair_tokens"]),
                "train_samples": int(row["train_anchors"]),
                "val_samples": int(row["val_anchors"]),
                "test_samples": int(row["test_anchors"]),
                "train_context_mean": float(row["train_context_mean"]),
                "train_query_mean": float(row["train_query_mean"]),
            }
    missing = set(SENSORS).difference(rows)
    extra = set(rows).difference(SENSORS)
    if missing or extra:
        raise ValueError(f"Unexpected hh105 length rows: missing={sorted(missing)}, extra={sorted(extra)}")
    return rows


def common_config(sensor: str, lengths: dict[str, int | float]) -> dict:
    context_len = int(lengths["context_max_len"])
    query_len = int(lengths["query_max_len"])
    return {
        "task": {
            "mode": "o2o",
            "target_sensor": sensor,
            "selected_sensors": list(SENSORS),
        },
        "control": {
            "data_name": "SmartHome",
            "batch_size": 64,
            "num_workers": 4,
            "seed": 2,
            "run_lock": True,
        },
        "dataset": {
            "data_dir": str(DATA_DIR),
            "train_csv": "hh105_20120720_20130725_18LS_train.csv",
            "val_csv": "hh105_20120720_20130725_18LS_val.csv",
            "test_csv": "hh105_20120720_20130725_18LS_test.csv",
            "batch_size": 64,
            "num_workers": 4,
            "pin_memory": True,
            "dataset_mode": "event_query",
            "normalize_values": True,
            "value_normalization": "per_device",
            "pad_context_to_max": True,
        },
        "query_config": {
            "history_window_sec": 21600,
            "context_max_len": context_len,
            "query_max_len": query_len,
            "query_mode": "first",
            "count_delta": 300,
            "query_span_sec": 1800,
            "min_queries": 1,
            "context_per_device_cap": None,
            "query_per_device_cap": None,
            "per_device_event_order": "time",
        },
        "loss": {
            "binary_weight": 0.0,
            "count_weight": 0.0,
            "tte_weight": 0.0,
            "reg_weight": 1.0,
            "use_uncertainty": False,
        },
        "train": {
            "epochs": 20,
            "grad_clip": 1.0,
            "device": "cuda",
            "early_stop": True,
            "patience": 10,
        },
    }


def run_name(model_name: str, sensor: str) -> str:
    if model_name == CURRENT_TIMEMIXER:
        return f"current_timemixer_ct_hh105_o2o_{sensor}_seed2"
    return f"tslib_{model_name.lower()}_hh105_o2o_{sensor}_seed2"


def tslib_config(
    model_name: str,
    sensor: str,
    lengths: dict[str, int | float],
    exp_root: Path,
) -> dict:
    config = common_config(sensor, lengths)
    context_len = int(lengths["context_max_len"])
    query_len = int(lengths["query_max_len"])
    name = run_name(model_name, sensor)
    config["control"].update({
        "model_name": f"tslib_{model_name.lower()}",
        "subset": f"hh105-20120720-20130725-{sensor}-o2o-uncapped-fp-TSLib-{model_name}",
    })
    config["model"] = {
        "family": "tslib",
        "tslib_model": model_name,
        "tslib_root": "external/Time-Series-Library",
        "seq_len": context_len,
        "context_max_len": context_len,
        "pred_len": query_len,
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
        "context_padding_mode": "left_zero",
    }
    config["optimizer"] = {
        "name": "Adam",
        "lr": TRANSFERRED_LRS[model_name],
        "weight_decay": 0.0,
    }
    config["scheduler"] = {"name": "StepLR", "step_size": 10, "gamma": 0.1}
    config["checkpoint"] = {
        "dir": str(exp_root / "full" / name),
        "resume": False,
        "save_best": True,
    }
    config["experiment_note"] = (
        "hh105 full-precision O2O uncapped baseline: previous 6h target-device events "
        "to all target-device events in the next 30min; global time order; padded context "
        "is compacted and left-zero-padded; decoder values are zero; seed2. Learning rate "
        "is transferred from the prior hh105 32-to-4 validation selection, not tuned on O2O test."
    )
    return config


def current_timemixer_config(
    sensor: str,
    lengths: dict[str, int | float],
    exp_root: Path,
) -> dict:
    config = common_config(sensor, lengths)
    context_len = int(lengths["context_max_len"])
    query_len = int(lengths["query_max_len"])
    name = run_name(CURRENT_TIMEMIXER, sensor)
    config["control"].update({
        "model_name": "current_timemixer_ct",
        "subset": f"hh105-20120720-20130725-{sensor}-o2o-uncapped-fp-current-TimeMixer-CT",
    })
    config["model"] = {
        "d_model": 64,
        "num_sensors": 18,
        "pred_len": query_len,
        "dropout": 0.25,
        "attention_heads": 4,
        "context_layers": 2,
        "context_max_len": context_len,
        "down_sampling_window": 2,
        "down_sampling_layers": 3,
        "moving_avg": 25,
        "channel_independence": True,
        "rff_dim": 16,
        "rff_scale": 0.01,
        "context_backbone": "timemixer_full",
        "timemixer_pred_len": query_len,
        "prediction_mode": "timemixer_direct",
        "query_input_mode": "explicit_future",
        "query_tower_mode": "mlp",
        "interaction_mode": "cross_attention",
        "head_mode": "linear",
        "use_role_embedding": True,
    }
    config["optimizer"] = {"name": "Adam", "lr": 8e-6, "weight_decay": 0.05}
    config["scheduler"] = {"name": "StepLR", "step_size": 10, "gamma": 0.1}
    config["checkpoint"] = {
        "dir": str(exp_root / "full" / name),
        "resume": False,
        "save_best": True,
    }
    config["experiment_note"] = (
        "Current continuous-time TimeMixer direct control on the same hh105 full-precision "
        "O2O uncapped 6h-to-30min task; seed2."
    )
    return config


def launcher_text(entries: list[tuple[str, Path, Path]], exp_root: Path) -> str:
    lines = [
        "#!/usr/bin/env bash",
        "set -uo pipefail",
        f"cd {PROJECT_ROOT}",
        f"EXP_ROOT={exp_root}",
        'MAX_PARALLEL="${MAX_PARALLEL:-2}"',
        'MIN_FREE_GB="${MIN_FREE_GB:-4}"',
        'mkdir -p "$EXP_ROOT/logs/full" "$EXP_ROOT/status/full"',
        'DRIVER_LOG="$EXP_ROOT/logs/full_driver.log"',
        'echo "=== full O2O start $(date), MAX_PARALLEL=$MAX_PARALLEL ===" | tee -a "$DRIVER_LOG"',
        "",
        "run_one() {",
        '  local name="$1"',
        '  local config="$2"',
        '  local output="$3"',
        '  local log="$EXP_ROOT/logs/full/${name}.log"',
        '  local status="$EXP_ROOT/status/full/${name}.status"',
        '  if [[ -f "$output/training_summary.json" ]]; then',
        '    echo "SKIPPED_EXISTING $(date)" > "$status"',
        "    return 0",
        "  fi",
        '  local free_kb',
        '  free_kb=$(df --output=avail "$EXP_ROOT" | tail -n 1)',
        '  if (( free_kb < MIN_FREE_GB * 1024 * 1024 )); then',
        '    echo "BLOCKED_LOW_DISK $(date)" > "$status"',
        '    echo "=== $name blocked: less than ${MIN_FREE_GB}GB free ===" | tee -a "$DRIVER_LOG"',
        "    return 75",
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
        lines.extend([
            f"run_one '{name}' '{config_path}' '{output_path}' &",
            'while [[ "$(jobs -pr | wc -l)" -ge "$MAX_PARALLEL" ]]; do',
            "  wait -n || true",
            "done",
            "",
        ])
    lines.extend([
        "wait",
        'echo "=== full O2O finished $(date) ===" | tee -a "$DRIVER_LOG"',
        "",
    ])
    return "\n".join(lines)


def generate(exp_root: Path):
    lengths_by_sensor = load_hh105_lengths()
    config_dir = exp_root / "configs" / "full"
    config_dir.mkdir(parents=True, exist_ok=True)

    # Run one short-context sensor first for end-to-end validation, then use
    # longest-processing-time-first ordering to reduce the final queue tail.
    remaining = [sensor for sensor in SENSORS if sensor != "LS008"]
    sensor_order = ["LS008", *sorted(
        remaining,
        key=lambda sensor: int(lengths_by_sensor[sensor]["padded_pair_tokens"]),
        reverse=True,
    )]

    entries = []
    manifest_rows = []
    for sensor in sensor_order:
        lengths = lengths_by_sensor[sensor]
        for model_name in TSLIB_MODELS:
            config = tslib_config(model_name, sensor, lengths, exp_root)
            name = run_name(model_name, sensor)
            config_path = config_dir / f"{name}.yml"
            config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
            output_path = Path(config["checkpoint"]["dir"])
            entries.append((name, config_path, output_path))
            manifest_rows.append((name, model_name, sensor, lengths, config["optimizer"]["lr"]))

        config = current_timemixer_config(sensor, lengths, exp_root)
        name = run_name(CURRENT_TIMEMIXER, sensor)
        config_path = config_dir / f"{name}.yml"
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        output_path = Path(config["checkpoint"]["dir"])
        entries.append((name, config_path, output_path))
        manifest_rows.append((name, CURRENT_TIMEMIXER, sensor, lengths, config["optimizer"]["lr"]))

    launcher = exp_root / "run_full_seed2.sh"
    launcher.write_text(launcher_text(entries, exp_root), encoding="utf-8")
    os.chmod(launcher, 0o755)

    csv_path = exp_root / "full_manifest.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "run_name", "model", "sensor", "context_max_len", "query_max_len",
            "padded_pair_tokens", "train_samples", "val_samples", "test_samples", "lr",
        ])
        for name, model_name, sensor, lengths, lr in manifest_rows:
            writer.writerow([
                name, model_name, sensor, lengths["context_max_len"], lengths["query_max_len"],
                lengths["padded_pair_tokens"], lengths["train_samples"],
                lengths["val_samples"], lengths["test_samples"], lr,
            ])

    manifest = {
        "task": "hh105 O2O uncapped full-precision: previous 6h -> next 30min",
        "models": [*TSLIB_MODELS, CURRENT_TIMEMIXER],
        "sensors": list(SENSORS),
        "sensor_order": sensor_order,
        "num_runs": len(entries),
        "tslib_learning_rates": TRANSFERRED_LRS,
        "learning_rate_source": "transferred from hh105 32-to-4 validation selection",
        "current_timemixer_lr": 8e-6,
        "data_dir": str(DATA_DIR),
        "length_stats": str(LENGTH_STATS),
        "launcher": str(launcher),
        "manifest_csv": str(csv_path),
    }
    (exp_root / "full_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


def main():
    args = parse_args()
    generate(args.exp_root.resolve())


if __name__ == "__main__":
    main()
