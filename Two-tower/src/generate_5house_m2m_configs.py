"""Generate first-round five-house M2M configs for E3a vs MAH.

This is a small experiment manifest generator. It does not train models.
"""

from __future__ import annotations

import csv
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path("/root/autodl-tmp/casas_hh_ls_20120720_20130725/splits")
AUDIT_CSV = PROJECT_ROOT / "output/dataset_stats/hh_20120720_20130725/device_audit.csv"
EXP_NAME = "exp_5house_m2m_e3a_mah_allsplits_20120720_20130725"
EXP_DIR = PROJECT_ROOT / "output" / EXP_NAME
DEVICE_SELECTION_COLUMN = "all_splits_present"
DEVICE_SELECTION_NOTE = "LS devices with train/val/test events only"

HOUSES = {
    "hh101": "hh101_20120720_20130725_15LS",
    "hh102": "hh102_20120720_20130725_24LS",
    "hh104": "hh104_20120720_20130725_27LS",
    "hh105": "hh105_20120720_20130725_18LS",
    "hh106": "hh106_20120720_20130725_23LS",
}

MODELS = {
    "E3a": {
        "experiment_note": "First-round 5-house M2M sanity: E3a query_temporal_weights_only.",
        "model_overrides": {
            "query_decoder_mode": "query_temporal_weights_only",
        },
    },
    "MAH": {
        "experiment_note": "First-round 5-house M2M sanity: MAH direct-score metadata attention hypernetwork.",
        "model_overrides": {
            "query_decoder_mode": "metadata_attention_hypernetwork",
            "metadata_attn_use_value": False,
            "metadata_attn_concat_query": False,
            "metadata_attn_direct_score": True,
        },
    },
}


def load_selected_devices() -> dict[str, list[str]]:
    selected: dict[str, list[str]] = {house: [] for house in HOUSES}
    with AUDIT_CSV.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            house = row["house"]
            if house in selected and row[DEVICE_SELECTION_COLUMN] == "1":
                selected[house].append(row["device"])
    for house, devices in selected.items():
        if not devices:
            raise RuntimeError(f"No {DEVICE_SELECTION_COLUMN} devices found for {house}")
        devices.sort()
    return selected


def build_config(house: str, prefix: str, devices: list[str], model_name: str, seed: int = 2) -> dict:
    query_len = len(devices)
    model_spec = MODELS[model_name]
    run_name = f"{house}_{model_name}_seed{seed}"

    model = {
        "attention_heads": 4,
        "channel_independence": True,
        "context_backbone": "timemixer_full",
        "context_layers": 2,
        "context_max_len": 864,
        "d_model": 64,
        "down_sampling_layers": 3,
        "down_sampling_window": 2,
        "dropout": 0.25,
        "head_mode": "linear",
        "interaction_mode": "cross_attention",
        "moving_avg": 25,
        # train.py overwrites this from sensor_vocab after setup().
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
            "seed": seed,
            "subset": f"{house}-20120720-20130725-{query_len}LS-all-splits-m2m-cap1",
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
            f"{model_spec['experiment_note']} Data={house}, {DEVICE_SELECTION_NOTE}; "
            "6h history -> 30m future; context cap32; query_per_device_cap=1; seed2."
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
            "context_max_len": 864,
            "context_per_device_cap": 32,
            "context_sensors": devices,
            "count_delta": 300,
            "history_window_sec": 21600,
            "min_queries": 1,
            "per_device_event_order": "device_block",
            "query_max_len": query_len,
            "query_mode": "first",
            "query_per_device_cap": 1,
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


def main() -> None:
    devices_by_house = load_selected_devices()
    config_dir = EXP_DIR / "configs"
    log_dir = EXP_DIR / "logs"
    summary_dir = EXP_DIR / "summary"
    for path in (config_dir, log_dir, summary_dir):
        path.mkdir(parents=True, exist_ok=True)

    runs: list[tuple[str, Path]] = []
    for house, prefix in HOUSES.items():
        devices = devices_by_house[house]
        for model_name in ("E3a", "MAH"):
            cfg = build_config(house, prefix, devices, model_name)
            run_name = f"{house}_{model_name}_seed2"
            cfg_path = config_dir / f"{run_name}.yml"
            with cfg_path.open("w", encoding="utf-8") as fh:
                yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=True)
            runs.append((run_name, cfg_path))

    manifest_path = EXP_DIR / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["run_name", "config", "house", "model", "query_devices"])
        for run_name, cfg_path in runs:
            house, model_name, _ = run_name.split("_")
            writer.writerow([run_name, cfg_path, house, model_name, len(devices_by_house[house])])

    smoke_script = EXP_DIR / "smoke_configs.py"
    smoke_script.write_text(
        """#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

import torch
import yaml

ROOT = Path('/root/Smart-Home-Assistant-pushu/Two-tower')
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import train as train_mod

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('smoke_device=', device, flush=True)

for cfg_path in sorted((Path(__file__).resolve().parent / 'configs').glob('*.yml')):
    cfg = train_mod.prepare_runtime_paths(train_mod.load_config(str(cfg_path)))
    dm = train_mod.create_data_module(cfg)
    dm.setup()
    batch = next(iter(dm.train_dataloader()))
    cfg.setdefault('model', {})['num_sensors'] = len(dm.sensor_vocab or {})
    model = train_mod.create_model(cfg, device)
    batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
    with torch.no_grad():
        out = model(batch)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    pred = out.get('prediction', out.get('reg'))
    print(
        cfg_path.name,
        'train/val/test=', len(dm.train_dataset), len(dm.val_dataset), len(dm.test_dataset),
        'context=', tuple(batch['context_sensor'].shape),
        'query=', tuple(batch['query_sensor'].shape),
        'valid_query=', int((~batch['query_mask']).sum().item()),
        'pred=', tuple(pred.shape),
        flush=True,
    )
""",
        encoding="utf-8",
    )
    smoke_script.chmod(0o755)

    run_script = EXP_DIR / "run_batch.sh"
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "cd /root/Smart-Home-Assistant-pushu/Two-tower",
        f"EXP_DIR={EXP_DIR}",
        "mkdir -p \"$EXP_DIR/logs\"",
        "",
    ]
    for run_name, cfg_path in runs:
        lines.extend(
            [
                f"echo '=== {run_name} start '$(date) '==='",
                (
                    f"python3 src/train.py --config {cfg_path} "
                    f"> \"$EXP_DIR/logs/{run_name}.log\" 2>&1"
                ),
                f"echo '=== {run_name} done '$(date) '==='",
                "",
            ]
        )
    run_script.write_text("\n".join(lines), encoding="utf-8")
    run_script.chmod(0o755)

    print(f"Wrote {len(runs)} configs to {config_dir}")
    print(f"Manifest: {manifest_path}")
    print(f"Smoke: {smoke_script}")
    print(f"Run script: {run_script}")


if __name__ == "__main__":
    main()
