"""Generate six-house M2O/O2O single-target configs for cap4/order ablation."""

from __future__ import annotations

import csv
from pathlib import Path

import yaml

from generate_6house_m2m_cap4_order_configs import (
    CONTEXT_MAX_LEN,
    CONTEXT_PER_DEVICE_CAP,
    DATA_DIR,
    HOUSES,
    MODELS,
    ORDERS,
    QUERY_PER_DEVICE_CAP,
    SEED,
    load_all_split_devices,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXP_NAME = "exp_6house_m2o_o2o_cap4_order_ablation_20120720_20130725"
EXP_DIR = PROJECT_ROOT / "output" / EXP_NAME
TASKS = ("m2o", "o2o")


def safe_name(value: str) -> str:
    return str(value).replace("/", "_").replace(":", "_")


def build_config(
    task_mode: str,
    house: str,
    prefix: str,
    devices: list[str],
    target_sensor: str,
    model_name: str,
    order_label: str,
    order_value: str,
) -> dict:
    query_len = QUERY_PER_DEVICE_CAP
    model_spec = MODELS[model_name]
    target_label = safe_name(target_sensor)
    run_name = f"{house}_{order_label}_{model_name}_{task_mode}_{target_label}_cap4_seed{SEED}"

    model = {
        "attention_heads": 4,
        "channel_independence": True,
        "context_backbone": "timemixer_full",
        "context_layers": 2,
        "context_max_len": CONTEXT_MAX_LEN,
        "d_model": 64,
        "down_sampling_layers": 3,
        "down_sampling_window": 2,
        "dropout": 0.25,
        "head_mode": "linear",
        "interaction_mode": "cross_attention",
        "moving_avg": 25,
        "num_sensors": 1,
        "pred_len": query_len,
        "prediction_mode": "query_decoder",
        "query_decoder_delta_scale": 1.0,
        "query_input_mode": "explicit_future",
        "query_mlp_hidden": 64,
        "query_mlp_layers": 2,
        "query_tower_mode": "mlp",
        "rff_dim": 16,
        "rff_scale": 0.01,
        "timemixer_decoder_scales": [0],
        "timemixer_pred_len": query_len,
        "use_role_embedding": True,
    }
    model.update(model_spec["model_overrides"])

    task_label = "many-to-one" if task_mode == "m2o" else "one-to-one"
    return {
        "task": {
            "mode": task_mode,
            "target_sensor": target_sensor,
            "selected_sensors": devices,
        },
        "checkpoint": {
            "dir": f"output/{EXP_NAME}/{run_name}",
            "resume": False,
            "save_best": True,
        },
        "control": {
            "batch_size": 64,
            "data_name": "SmartHome",
            "model_name": "dual_tower",
            "num_workers": 4,
            "run_lock": True,
            "seed": SEED,
            "subset": (
                f"{house}-20120720-20130725-{len(devices)}LS-"
                f"{task_mode}-{target_label}-qcap{QUERY_PER_DEVICE_CAP}-{order_label}"
            ),
        },
        "dataset": {
            "batch_size": 64,
            "data_dir": str(DATA_DIR),
            "dataset_mode": "event_query",
            "normalize_values": True,
            "num_workers": 4,
            "pad_context_to_max": True,
            "pin_memory": True,
            "test_csv": f"{prefix}_test.csv",
            "train_csv": f"{prefix}_train.csv",
            "val_csv": f"{prefix}_val.csv",
            "value_normalization": "per_device",
        },
        "experiment_note": (
            f"6-house single-house {task_label} cap4 order ablation: "
            f"{model_spec['experiment_note']} Data={house}; target={target_sensor}; "
            f"LS devices require train/val/test events; context cap{CONTEXT_PER_DEVICE_CAP}; "
            f"query_per_device_cap={QUERY_PER_DEVICE_CAP}; event_order={order_value}; seed{SEED}."
        ),
        "loss": {
            "binary_weight": 0.0,
            "count_weight": 0.0,
            "reg_weight": 1.0,
            "tte_weight": 0.0,
            "use_uncertainty": False,
        },
        "model": model,
        "optimizer": {
            "lr": 8.0e-6,
            "name": "Adam",
            "weight_decay": 0.05,
        },
        "query_config": {
            "context_max_len": CONTEXT_MAX_LEN,
            "context_per_device_cap": CONTEXT_PER_DEVICE_CAP,
            "count_delta": 300,
            "history_window_sec": 21600,
            "min_queries": 1,
            "per_device_event_order": order_value,
            "query_max_len": query_len,
            "query_mode": "first",
            "query_per_device_cap": QUERY_PER_DEVICE_CAP,
            "query_span_sec": 1800,
        },
        "scheduler": {
            "gamma": 0.1,
            "name": "StepLR",
            "step_size": 10,
        },
        "train": {
            "device": "cuda",
            "early_stop": True,
            "epochs": 20,
            "grad_clip": 1.0,
            "log_interval": 10,
            "patience": 10,
            "tensorboard": False,
            "val_interval": 100,
        },
    }


def write_run_script(runs: list[tuple[str, Path]]) -> Path:
    run_script = EXP_DIR / "run_batch_parallel.sh"
    lines = [
        "#!/usr/bin/env bash",
        "set -uo pipefail",
        "cd /root/Smart-Home-Assistant-pushu/Two-tower",
        f"EXP_DIR={EXP_DIR}",
        'MAX_PARALLEL="${MAX_PARALLEL:-2}"',
        'mkdir -p "$EXP_DIR/logs" "$EXP_DIR/status"',
        'DRIVER_LOG="$EXP_DIR/logs/batch_driver.log"',
        'echo "=== batch start $(date), MAX_PARALLEL=$MAX_PARALLEL ===" | tee -a "$DRIVER_LOG"',
        "",
        "run_one() {",
        '  local run_name="$1"',
        '  local cfg_path="$2"',
        '  local log_path="$EXP_DIR/logs/${run_name}.log"',
        '  local status_path="$EXP_DIR/status/${run_name}.status"',
        '  local summary_path="$EXP_DIR/${run_name}/training_summary.json"',
        '  if [[ -f "$summary_path" ]]; then',
        '    echo "SKIPPED_EXISTING $(date)" > "$status_path"',
        '    echo "=== $run_name skipped existing $(date) ===" | tee -a "$DRIVER_LOG"',
        "    return 0",
        "  fi",
        '  echo "RUNNING $(date)" > "$status_path"',
        '  echo "=== $run_name start $(date) ===" | tee -a "$DRIVER_LOG"',
        '  python3 src/train.py --config "$cfg_path" >> "$log_path" 2>&1',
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
    for run_name, cfg_path in runs:
        lines.extend(
            [
                f"run_one {run_name!r} {str(cfg_path)!r} &",
                'while [[ "$(jobs -pr | wc -l)" -ge "$MAX_PARALLEL" ]]; do',
                "  wait -n || true",
                "done",
                "",
            ]
        )
    lines.extend(
        [
            "while [[ \"$(jobs -pr | wc -l)\" -gt 0 ]]; do",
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
    log_dir = EXP_DIR / "logs"
    summary_dir = EXP_DIR / "summary"
    status_dir = EXP_DIR / "status"
    for path in (config_dir, log_dir, summary_dir, status_dir):
        path.mkdir(parents=True, exist_ok=True)

    runs: list[tuple[str, Path]] = []
    manifest_path = EXP_DIR / "manifest.csv"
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
                    for order_label, order_value in ORDERS.items():
                        for model_name in ("E3a", "MAH", "MAHV"):
                            cfg = build_config(
                                task_mode,
                                house,
                                prefix,
                                devices,
                                target_sensor,
                                model_name,
                                order_label,
                                order_value,
                            )
                            target_label = safe_name(target_sensor)
                            run_name = (
                                f"{house}_{order_label}_{model_name}_{task_mode}_"
                                f"{target_label}_cap4_seed{SEED}"
                            )
                            cfg_path = config_dir / f"{run_name}.yml"
                            with cfg_path.open("w", encoding="utf-8") as cfg_fh:
                                yaml.safe_dump(cfg, cfg_fh, sort_keys=False, allow_unicode=True)
                            runs.append((run_name, cfg_path))
                            writer.writerow(
                                [
                                    run_name,
                                    cfg_path,
                                    task_mode,
                                    house,
                                    target_sensor,
                                    order_label,
                                    order_value,
                                    model_name,
                                    len(devices),
                                    QUERY_PER_DEVICE_CAP,
                                ]
                            )

    run_script = write_run_script(runs)
    print(f"Wrote {len(runs)} configs to {config_dir}")
    print(f"Manifest: {manifest_path}")
    print(f"Run script: {run_script}")
    print("Selected devices:")
    for house, devices in devices_by_house.items():
        print(
            f"  {house}: {len(devices)} target devices, "
            f"{len(devices) * len(TASKS) * len(ORDERS) * len(MODELS)} configs"
        )


if __name__ == "__main__":
    main()
