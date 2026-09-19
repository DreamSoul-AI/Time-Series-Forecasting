"""Generate six-house single-house M2M configs for cap4/order ablation."""

from __future__ import annotations

import csv
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path("/root/autodl-tmp/casas_hh_ls_20120720_20130725/splits")
AUDIT_CSV = PROJECT_ROOT / "output/dataset_stats/hh_20120720_20130725/device_audit.csv"
EXP_NAME = "exp_6house_m2m_cap4_order_ablation_20120720_20130725"
EXP_DIR = PROJECT_ROOT / "output" / EXP_NAME

SEED = 2
QUERY_PER_DEVICE_CAP = 4
CONTEXT_PER_DEVICE_CAP = 32
CONTEXT_MAX_LEN = 864

HOUSES = {
    "hh101": "hh101_20120720_20130725_15LS",
    "hh102": "hh102_20120720_20130725_24LS",
    "hh103": "hh103_20120720_20130725_9LS",
    "hh104": "hh104_20120720_20130725_27LS",
    "hh105": "hh105_20120720_20130725_18LS",
    "hh106": "hh106_20120720_20130725_23LS",
}

ORDERS = {
    "time": "time",
    "block": "device_block",
}

MODELS = {
    "E3a": {
        "experiment_note": "E3a query_temporal_weights_only.",
        "model_overrides": {
            "query_decoder_mode": "query_temporal_weights_only",
        },
    },
    "MAH": {
        "experiment_note": "MAH direct-score metadata attention hypernetwork.",
        "model_overrides": {
            "query_decoder_mode": "metadata_attention_hypernetwork",
            "metadata_attn_use_value": False,
            "metadata_attn_concat_query": False,
            "metadata_attn_direct_score": True,
        },
    },
    "MAHV": {
        "experiment_note": "MAHV direct-score metadata attention hypernetwork with value in key.",
        "model_overrides": {
            "query_decoder_mode": "metadata_attention_hypernetwork",
            "metadata_attn_use_value": True,
            "metadata_attn_concat_query": False,
            "metadata_attn_direct_score": True,
        },
    },
}


def load_all_split_devices() -> dict[str, list[str]]:
    devices_by_house: dict[str, list[str]] = {house: [] for house in HOUSES}
    with AUDIT_CSV.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            house = row["house"]
            if house in devices_by_house and row["all_splits_present"] == "1":
                devices_by_house[house].append(row["device"])

    for house, devices in devices_by_house.items():
        if not devices:
            raise RuntimeError(f"No all_splits_present LS devices found for {house}")
        devices.sort()
    return devices_by_house


def build_config(
    house: str,
    prefix: str,
    devices: list[str],
    model_name: str,
    order_label: str,
    order_value: str,
) -> dict:
    query_len = len(devices) * QUERY_PER_DEVICE_CAP
    model_spec = MODELS[model_name]
    run_name = f"{house}_{order_label}_{model_name}_cap4_seed{SEED}"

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

    return {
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
                f"m2m-qcap{QUERY_PER_DEVICE_CAP}-{order_label}"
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
            f"6-house single-house M2M cap4 order ablation: {model_spec['experiment_note']} "
            f"Data={house}; LS devices require train/val/test events; "
            f"context cap{CONTEXT_PER_DEVICE_CAP}; query_per_device_cap={QUERY_PER_DEVICE_CAP}; "
            f"event_order={order_value}; seed{SEED}."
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
            "context_sensors": devices,
            "count_delta": 300,
            "history_window_sec": 21600,
            "min_queries": 1,
            "per_device_event_order": order_value,
            "query_max_len": query_len,
            "query_mode": "first",
            "query_per_device_cap": QUERY_PER_DEVICE_CAP,
            "query_sensors": devices,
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
                "house",
                "order_label",
                "order_value",
                "model",
                "devices",
                "query_max_len",
            ]
        )
        for house, prefix in HOUSES.items():
            devices = devices_by_house[house]
            for order_label, order_value in ORDERS.items():
                for model_name in ("E3a", "MAH", "MAHV"):
                    cfg = build_config(house, prefix, devices, model_name, order_label, order_value)
                    run_name = f"{house}_{order_label}_{model_name}_cap4_seed{SEED}"
                    cfg_path = config_dir / f"{run_name}.yml"
                    with cfg_path.open("w", encoding="utf-8") as cfg_fh:
                        yaml.safe_dump(cfg, cfg_fh, sort_keys=False, allow_unicode=True)
                    runs.append((run_name, cfg_path))
                    writer.writerow(
                        [
                            run_name,
                            cfg_path,
                            house,
                            order_label,
                            order_value,
                            model_name,
                            len(devices),
                            len(devices) * QUERY_PER_DEVICE_CAP,
                        ]
                    )

    run_script = write_run_script(runs)
    print(f"Wrote {len(runs)} configs to {config_dir}")
    print(f"Manifest: {manifest_path}")
    print(f"Run script: {run_script}")
    print("Selected devices:")
    for house, devices in devices_by_house.items():
        print(f"  {house}: {len(devices)} devices, query_max_len={len(devices) * QUERY_PER_DEVICE_CAP}")


if __name__ == "__main__":
    main()
