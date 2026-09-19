"""Generate a bounded hh105 multi-type Protocol v2 M2M smoke config.

This smoke run validates the new device/value protocol, MSE regression loss,
and per-device slot collation.  It intentionally samples one future event per
query device and a 32-event context slot per context device; it is not a
replacement for the uncapped evaluation protocol.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


PROJECT_ROOT = Path("/root/Smart-Home-Assistant-pushu/Two-tower")
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "casas_multitype_v2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--house", default="hh105")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_DATA_DIR / "protocol_v2_manifest.json")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "config_hh105_multitype_v2_m2m_mse_smoke.yml")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--context-per-device-cap", type=int, default=32)
    parser.add_argument("--query-per-device-cap", type=int, default=1)
    parser.add_argument("--max-train-batches", type=int, default=10)
    parser.add_argument("--max-val-batches", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    house = manifest["houses"][args.house]
    context_devices = house["context_devices"]
    query_devices = house["query_devices"]
    context_max_len = len(context_devices) * args.context_per_device_cap
    query_max_len = len(query_devices) * args.query_per_device_cap
    prefix = f"{args.house}_multitype_v2"

    config = {
        "checkpoint": {
            "dir": f"output/{args.house}_multitype_v2_m2m_mse_smoke",
            "resume": False,
            "save_best": True,
        },
        "control": {
            "batch_size": args.batch_size,
            "data_name": "SmartHome",
            "model_name": "dual_tower",
            "num_workers": 2,
            "run_lock": True,
            "seed": 2,
            "subset": f"{args.house}-multitype-v2-m2m-mse-smoke",
        },
        "dataset": {
            "batch_size": args.batch_size,
            "data_dir": str(args.data_dir),
            "train_csv": f"{prefix}_train.csv",
            "val_csv": f"{prefix}_val.csv",
            "test_csv": f"{prefix}_test.csv",
            "dataset_mode": "event_query",
            "normalize_values": True,
            "value_normalization": "per_device",
            "num_workers": 2,
            "pad_context_to_max": True,
            "pin_memory": True,
        },
        "experiment_note": (
            "Protocol v2 multi-type M2M smoke test: Light/Temperature targets; "
            "Light/Temperature/Motion/MotionArea/Door/Lamp context; discrete values "
            "are 0/1 regression inputs. Uses fixed per-device slots only to bound "
            "runtime and verify the data/model path; not an uncapped result."
        ),
        "loss": {
            "binary_weight": 0.0,
            "count_weight": 0.0,
            "tte_weight": 0.0,
            "reg_weight": 1.0,
            "regression_loss": "mse",
            "use_uncertainty": False,
        },
        "model": {
            "attention_heads": 4,
            "channel_independence": True,
            "context_backbone": "timemixer_full",
            "context_layers": 2,
            "context_max_len": context_max_len,
            "d_model": 64,
            "down_sampling_layers": 3,
            "down_sampling_window": 2,
            "dropout": 0.25,
            "head_mode": "linear",
            "interaction_mode": "cross_attention",
            "moving_avg": 25,
            "num_sensors": 1,
            "pred_len": query_max_len,
            "prediction_mode": "query_decoder",
            "query_decoder_delta_scale": 1.0,
            "query_decoder_mode": "metadata_attention_hypernetwork",
            "metadata_attn_use_value": True,
            "metadata_attn_concat_query": False,
            "metadata_attn_direct_score": True,
            "query_input_mode": "explicit_future",
            "query_mlp_hidden": 64,
            "query_mlp_layers": 2,
            "query_tower_mode": "mlp",
            "rff_dim": 16,
            "rff_scale": 0.01,
            "timemixer_decoder_scales": [0],
            "timemixer_pred_len": query_max_len,
            "use_role_embedding": True,
        },
        "optimizer": {"name": "Adam", "lr": 8.0e-6, "weight_decay": 0.05},
        "query_config": {
            "context_max_len": context_max_len,
            "context_per_device_cap": args.context_per_device_cap,
            "context_sensors": context_devices,
            "count_delta": 300,
            "history_window_sec": 21600,
            "min_queries": 1,
            "per_device_event_order": "time",
            "query_max_len": query_max_len,
            "query_mode": "first",
            "query_per_device_cap": args.query_per_device_cap,
            "query_sensors": query_devices,
            "query_span_sec": 1800,
        },
        "scheduler": {"name": "StepLR", "step_size": 10, "gamma": 0.1},
        "train": {
            "device": "cuda",
            "epochs": 1,
            "early_stop": False,
            "grad_clip": 1.0,
            "log_interval": 1,
            "max_train_batches": args.max_train_batches,
            "max_val_batches": args.max_val_batches,
            "max_artifact_batches": args.max_val_batches,
            "patience": 1,
            "tensorboard": False,
            "val_interval": 1,
        },
    }
    args.out.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(
        f"Wrote {args.out} (context slots={context_max_len}, query slots={query_max_len}, "
        f"train batches={args.max_train_batches})"
    )


if __name__ == "__main__":
    main()
