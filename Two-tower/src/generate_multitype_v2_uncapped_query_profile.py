"""Generate a bounded resource-profile run for Protocol v2 M2M uncapped query.

Context is computationally bounded by the agreed per-device cap, while every
eligible query event in the 30-minute window is retained.  Lengths are read
from analyze_multitype_v2_lengths.py output so TimeMixer's fixed dimensions
cover all splits.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


PROJECT_ROOT = Path("/root/Smart-Home-Assistant-pushu/Two-tower")
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "casas_multitype_v2"


def split_max(stats: dict, field: str) -> int:
    return max(int(split[field]["max"]) for split in stats["splits"].values())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--house", default="hh105")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_DATA_DIR / "protocol_v2_manifest.json")
    parser.add_argument("--length-stats", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--model-variant",
        choices=("mahv", "ct"),
        default="mahv",
        help="MAHV is the proposed decoder; CT is the TimeMixer context-tower baseline.",
    )
    parser.add_argument("--context-per-device-cap", type=int, default=32)
    parser.add_argument(
        "--anchor-interval-sec",
        type=int,
        default=300,
        help="Retain one eligible anchor per this many seconds; use 0 to disable.",
    )
    parser.add_argument("--max-train-batches", type=int, default=1)
    parser.add_argument("--max-val-batches", type=int, default=1)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Generate the 20-epoch training configuration without batch limits.",
    )
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats_path = args.length_stats or args.data_dir / f"{args.house}_multitype_v2_length_stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    house = manifest["houses"][args.house]
    context_devices = house["context_devices"]
    query_devices = house["query_devices"]

    stats_cap = stats["splits"]["train"]["context_length_with_per_device_cap"]["cap"]
    if stats_cap != args.context_per_device_cap:
        raise ValueError(
            f"Length stats were produced with context cap {stats_cap}, "
            f"but requested cap is {args.context_per_device_cap}. Re-run length analysis first."
        )
    context_max_len = split_max(stats, "context_length_with_per_device_cap")
    query_max_len = split_max(stats, "uncapped_query_length")
    prefix = f"{args.house}_multitype_v2"
    run_kind = "full" if args.full else "profile"
    run_name = f"{args.model_variant}_{run_kind}"
    output_path = args.out or PROJECT_ROOT / (
        f"config_{args.house}_multitype_v2_m2m_uncapped_query_{run_name}.yml"
    )
    epoch_count = 20 if args.full else 1
    max_train_batches = None if args.full else args.max_train_batches
    max_val_batches = None if args.full else args.max_val_batches

    config = {
        "checkpoint": {
            "dir": f"output/{args.house}_multitype_v2_m2m_uncapped_query_{run_name}",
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
            "subset": f"{args.house}-multitype-v2-m2m-uncapped-query-{run_name}",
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
            f"Protocol v2 M2M {args.model_variant.upper()} {run_kind} run. Context uses its computationally "
            "motivated 32-events-per-device cap; query is uncapped within the full "
            "30-minute horizon. "
            + (
                "A time-uniform 5-minute anchor interval makes all device rates "
                "contribute evenly while preserving full-window targets."
                if args.full
                else "The one-batch limits are only for memory/shape validation."
            )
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
            "query_decoder_mode": (
                "metadata_attention_hypernetwork"
                if args.model_variant == "mahv"
                else "bias"
            ),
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
            "anchor_interval_sec": (
                args.anchor_interval_sec if args.anchor_interval_sec > 0 else None
            ),
            "count_delta": 300,
            "history_window_sec": 21600,
            "min_queries": 1,
            "per_device_event_order": "time",
            "query_max_len": query_max_len,
            "query_mode": "first",
            "query_per_device_cap": None,
            "query_sensors": query_devices,
            "query_span_sec": 1800,
        },
        "scheduler": {"name": "StepLR", "step_size": 10, "gamma": 0.1},
        "train": {
            "device": "cuda",
            "epochs": epoch_count,
            "early_stop": bool(args.full),
            "grad_clip": 1.0,
            "log_interval": 1,
            "max_train_batches": max_train_batches,
            "max_val_batches": max_val_batches,
            "max_artifact_batches": max_val_batches,
            "patience": 10 if args.full else 1,
            "tensorboard": False,
            "val_interval": 1,
        },
    }
    if args.model_variant == "mahv":
        config["model"].update(
            {
                "metadata_attn_use_value": True,
                "metadata_attn_concat_query": False,
                "metadata_attn_direct_score": True,
            }
        )
    output_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    print(
        f"Wrote {output_path}: context_max_len={context_max_len}, "
        f"uncapped query_max_len={query_max_len}, run_kind={run_kind}"
    )


if __name__ == "__main__":
    main()
