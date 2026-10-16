#!/usr/bin/env python3
"""Finish prediction exports and summary for an already trained run."""

from __future__ import annotations

import argparse
import datetime
import json
import time
from pathlib import Path

import torch

from train import (
    PROJECT_ROOT,
    acquire_run_lock,
    create_data_module,
    create_model,
    load_config,
    prepare_runtime_paths,
    resolve_project_path,
    resolve_training_device,
    save_best_model_split_artifacts,
    set_random_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export val/test predictions and reconstruct training_summary.json"
    )
    parser.add_argument("--config", required=True, help="Original training YAML")
    parser.add_argument("--run-dir", required=True, help="Existing trained run directory")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Optional inference-only batch-size override",
    )
    return parser.parse_args()


def _artifact_metrics(artifact: dict) -> dict:
    metrics = {
        "mae": artifact["mae"],
        "rmse": artifact["rmse"],
        "num_points": artifact["num_points"],
    }
    if "per_target_metrics" in artifact:
        metrics["per_target"] = artifact["per_target_metrics"]
    return metrics


def _load_checkpoint_state(model, state_dict: dict) -> None:
    """Load an older checkpoint while allowing one known shared-module alias."""
    incompatible = model.load_state_dict(state_dict, strict=False)
    allowed_missing = {
        "context_tower.timemixer_backbone.device_embedding.embedding.weight"
    }
    missing = set(incompatible.missing_keys)
    unexpected = set(incompatible.unexpected_keys)
    unsafe_missing = missing - allowed_missing
    if unsafe_missing or unexpected:
        raise RuntimeError(
            "Checkpoint is incompatible with the current model: "
            f"missing={sorted(unsafe_missing)}, unexpected={sorted(unexpected)}"
        )
    if missing:
        canonical_key = "device_embedding.embedding.weight"
        if canonical_key not in state_dict:
            raise RuntimeError(
                "The shared TimeMixer device-embedding alias is missing, but its "
                f"canonical parameter {canonical_key!r} is also absent"
            )
        print(f"Accepted legacy shared-module aliases: {sorted(missing)}")


def _build_summary(
    *,
    cfg: dict,
    data_module,
    history: dict,
    checkpoint: dict,
    run_dir: Path,
    val_artifact: dict,
    test_artifact: dict,
    finalization_time_sec: float,
) -> dict:
    epochs = history.get("epochs", [])
    if not epochs:
        raise ValueError("training_history.json contains no completed epochs")

    train_cfg = cfg.get("train", {})
    model_cfg = cfg.get("model", {})
    loss_cfg = cfg.get("loss", {})
    configured_epochs = int(train_cfg.get("epochs", len(epochs)))
    actual_epochs = len(epochs)
    best_loss_row = min(epochs, key=lambda row: float(row["val_loss"]))
    best_rmse_row = min(epochs, key=lambda row: float(row["val_rmse"]))
    checkpoint_epoch = int(checkpoint.get("epoch", -1))
    if checkpoint_epoch != int(best_rmse_row["epoch"]):
        raise ValueError(
            "best checkpoint epoch does not match the minimum validation RMSE: "
            f"checkpoint={checkpoint_epoch}, history={best_rmse_row['epoch']}"
        )

    early_stop_enabled = bool(train_cfg.get("early_stop", False))
    early_stopped = early_stop_enabled and actual_epochs < configured_epochs
    training_time_sec = float(epochs[-1].get("total_time_sec", 0.0))
    history_path = run_dir / "training_history.json"
    history_csv_path = run_dir / "training_history.csv"
    model_config_path = run_dir / "model_config.json"

    summary = {
        "model": "dual_tower",
        "seed": int(cfg.get("control", {}).get("seed", 0)),
        "status": "early_stopped" if early_stopped else "completed",
        "early_stop": early_stop_enabled,
        "patience": int(train_cfg.get("patience", 5)) if early_stop_enabled else None,
        "end_time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_epochs": configured_epochs,
        "actual_epochs": actual_epochs,
        "best_val_loss": float(best_loss_row["val_loss"]),
        "best_val_rmse": float(best_rmse_row["val_rmse"]),
        "final_train_loss": float(epochs[-1]["train_loss"]),
        "final_train_rmse": float(epochs[-1]["train_rmse"]),
        "final_val_loss": float(epochs[-1]["val_loss"]),
        "final_val_rmse": float(epochs[-1]["val_rmse"]),
        "total_time_sec": round(training_time_sec + finalization_time_sec, 2),
        "training_time_sec": round(training_time_sec, 2),
        "finalization_time_sec": round(finalization_time_sec, 2),
        "best_epoch": int(best_rmse_row["epoch"]),
        "best_val_loss_epoch": int(best_loss_row["epoch"]),
        "validation_metric": "RMSE",
        "regression_loss": str(loss_cfg.get("regression_type", "mae")),
        "recovered_after_postprocess_failure": True,
        "model_settings": {
            "context_backbone": model_cfg.get("context_backbone", "legacy"),
            "timemixer_pred_len": model_cfg.get("timemixer_pred_len", 0),
            "use_device_embedding": bool(model_cfg.get("use_device_embedding", True)),
            "device_embedding_mode": model_cfg.get("device_embedding_mode", "learned"),
            "semantic_device_embedding_path": model_cfg.get(
                "semantic_device_embedding_path", ""
            ),
            "use_time_embedding": bool(model_cfg.get("use_time_embedding", True)),
            "prediction_mode": model_cfg.get("prediction_mode", "interaction_head"),
            "query_input_mode": model_cfg.get("query_input_mode", "explicit_future"),
            "interaction_mode": model_cfg.get("interaction_mode", "cross_attention"),
            "head_mode": model_cfg.get("head_mode", "linear"),
            "query_decoder_mode": model_cfg.get("query_decoder_mode", "bias"),
            "query_decoder_delta_scale": float(
                model_cfg.get("query_decoder_delta_scale", 1.0)
            ),
            "metadata_attn_score_transform": model_cfg.get(
                "metadata_attn_score_transform", "softmax"
            ),
            "query_decoder_head_mode": model_cfg.get(
                "query_decoder_head_mode", "linear"
            ),
        },
        "normalization": {
            "enabled": data_module.cfg.normalize_values,
            "mode": data_module.cfg.value_normalization,
            "value_mean": data_module.value_mean,
            "value_std": data_module.value_std,
            "per_device_stats": {
                name: {"mean": mean, "std": std}
                for name, (mean, std) in sorted(
                    data_module.value_stats_by_sensor.items()
                )
            },
        },
        "val_prediction_metrics": _artifact_metrics(val_artifact),
        "test_prediction_metrics": _artifact_metrics(test_artifact),
        "output_files": {
            "history_csv": str(history_csv_path),
            "history_json": str(history_path),
            "model_config": str(model_config_path),
            "checkpoints": str(run_dir / "checkpoints"),
            "val_predictions_csv": val_artifact["csv"],
            "test_predictions_csv": test_artifact["csv"],
        },
    }
    return summary


def main() -> None:
    args = parse_args()
    config_path = Path(resolve_project_path(args.config))
    run_dir = Path(resolve_project_path(args.run_dir))
    summary_path = run_dir / "training_summary.json"
    if summary_path.exists():
        print(f"Already finalized: {summary_path}")
        return

    cfg = prepare_runtime_paths(load_config(str(config_path)))
    if args.batch_size is not None:
        if args.batch_size <= 0:
            raise ValueError("--batch-size must be positive")
        cfg.setdefault("dataset", {})["batch_size"] = args.batch_size

    lock_path, should_run = acquire_run_lock(run_dir, str(config_path))
    if not should_run:
        return

    try:
        device = resolve_training_device(cfg.get("train", {}))
        seed = int(cfg.get("control", {}).get("seed", 0))
        set_random_seed(seed)
        print(f"Finalizing run on {device}: {run_dir}")

        history_path = run_dir / "training_history.json"
        checkpoint_path = run_dir / "checkpoints" / "best_model.pt"
        if not history_path.exists():
            raise FileNotFoundError(history_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(checkpoint_path)
        with history_path.open(encoding="utf-8") as handle:
            history = json.load(handle)

        data_module = create_data_module(cfg)
        data_module.setup()
        if data_module.sensor_vocab is not None:
            cfg.setdefault("model", {})["num_sensors"] = len(data_module.sensor_vocab)
            cfg["model"]["semantic_device_names"] = [
                name
                for name, _ in sorted(
                    data_module.sensor_vocab.items(), key=lambda item: item[1]
                )
            ]

        model = create_model(cfg, device)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        _load_checkpoint_state(model, checkpoint["model_state_dict"])
        model.eval()

        start_time = time.time()
        print("Exporting validation predictions...")
        val_artifact = save_best_model_split_artifacts(
            model=model,
            dataloader=data_module.val_dataloader(),
            device=device,
            checkpoint_path=checkpoint_path,
            output_dir=run_dir,
            data_module=data_module,
            prefix="best_model_val",
            title="Dual-Tower Best Model on Validation",
            reload_checkpoint=False,
        )
        if val_artifact is None:
            raise RuntimeError("validation prediction export returned no data")

        if device.type == "cuda":
            torch.cuda.empty_cache()
        print("Exporting test predictions...")
        test_artifact = save_best_model_split_artifacts(
            model=model,
            dataloader=data_module.test_dataloader(),
            device=device,
            checkpoint_path=checkpoint_path,
            output_dir=run_dir,
            data_module=data_module,
            prefix="best_model_test",
            title="Dual-Tower Best Model on Test",
            reload_checkpoint=False,
        )
        if test_artifact is None:
            raise RuntimeError("test prediction export returned no data")

        finalization_time_sec = time.time() - start_time
        summary = _build_summary(
            cfg=cfg,
            data_module=data_module,
            history=history,
            checkpoint=checkpoint,
            run_dir=run_dir,
            val_artifact=val_artifact,
            test_artifact=test_artifact,
            finalization_time_sec=finalization_time_sec,
        )
        temporary_summary = summary_path.with_suffix(".json.tmp")
        with temporary_summary.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        temporary_summary.replace(summary_path)
        print(
            "Finalized: "
            f"val RMSE={val_artifact['rmse']:.6f}, "
            f"test RMSE={test_artifact['rmse']:.6f}, "
            f"summary={summary_path}"
        )
    finally:
        if lock_path is not None:
            try:
                lock_path.unlink()
            except FileNotFoundError:
                pass


if __name__ == "__main__":
    main()
