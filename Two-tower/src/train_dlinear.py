#!/usr/bin/env python3
"""Train the TSLib-style DLinear baseline on the local event-query datasets."""

from __future__ import annotations

import argparse
import json
import sys
import time
from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.optim as optim


TWO_TOWER_ROOT = Path(__file__).resolve().parents[1]
CURRENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CURRENT_DIR))

from casas.dlinear import DLinearForecastAdapter
from train_timemixer import (
    load_config,
    prepare_data as prepare_st_data,
    resolve_two_tower_path,
    save_best_model_split_artifacts,
    save_training_history,
    set_random_seed,
    setup_device,
    train_epoch,
    validate,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DLinear training")
    parser.add_argument(
        "--config",
        type=str,
        default=str(TWO_TOWER_ROOT / "config_dlinear.yml"),
        help="Configuration path. Existing ST configs are also accepted.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory; defaults to checkpoint.dir.",
    )
    return parser.parse_args()


def resolve_dlinear_config(config: dict) -> dict:
    """Resolve DLinear settings, falling back to lengths in an ST config."""
    st_cfg = config.get("timemixer", {})
    explicit = config.get("dlinear", {})
    resolved = {
        "seq_len": explicit.get("seq_len", st_cfg.get("seq_len")),
        "pred_len": explicit.get("pred_len", st_cfg.get("pred_len")),
        "channels": explicit.get("channels", st_cfg.get("target_size", 1)),
        "moving_avg": explicit.get("moving_avg", st_cfg.get("moving_avg", 25)),
        "individual": explicit.get("individual", False),
        "loss_type": str(
            explicit.get("loss_type", st_cfg.get("loss_type", "mae"))
        ).lower(),
    }
    if resolved["seq_len"] is None or resolved["pred_len"] is None:
        raise ValueError(
            "DLinear requires seq_len and pred_len in either 'dlinear' or "
            "'timemixer' config"
        )
    if int(resolved["channels"]) != 1:
        raise ValueError(
            "The current event-query adapter carries one value channel; "
            "DLinear channels must be 1"
        )
    return resolved


def prepare_data(config: dict, device: torch.device):
    """Use exactly the same DataModule and task construction as ST."""
    compatibility_config = deepcopy(config)
    compatibility_config["timemixer"] = resolve_dlinear_config(config)
    return prepare_st_data(compatibility_config, device)


def create_model(config: dict, device: torch.device) -> DLinearForecastAdapter:
    dlinear_cfg = resolve_dlinear_config(config)
    model = DLinearForecastAdapter(**dlinear_cfg).to(device)
    total_params = sum(parameter.numel() for parameter in model.parameters())
    trainable_params = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    print("\nDLinear model created:")
    print(f"   parameters: {total_params:,} (trainable: {trainable_params:,})")
    print(
        f"   sequence: {model.seq_len} -> {model.pred_len}, "
        f"moving_avg={dlinear_cfg['moving_avg']}, "
        f"individual={dlinear_cfg['individual']}"
    )
    print(f"   regression loss: {model.loss_type.upper()}")
    return model


def plot_loss_curves(history: dict, output_dir: Path) -> None:
    epochs = history["epochs"]
    if not epochs:
        return
    epoch_ids = [row["epoch"] for row in epochs]
    loss_type = str(history["loss_type"]).upper()

    figure, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].plot(epoch_ids, [row["train_loss"] for row in epochs], label="Train")
    axes[0].plot(epoch_ids, [row["val_loss"] for row in epochs], label="Validation")
    axes[0].set(xlabel="Epoch", ylabel=loss_type, title="DLinear loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epoch_ids, [row["train_rmse"] for row in epochs], label="Train")
    axes[1].plot(epoch_ids, [row["val_rmse"] for row in epochs], label="Validation")
    axes[1].set(xlabel="Epoch", ylabel="RMSE", title="DLinear RMSE")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    figure.tight_layout()
    path = output_dir / "loss_curves.png"
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    print(f"Loss curves saved: {path}")


def main() -> dict:
    args = parse_args()
    config = load_config(resolve_two_tower_path(args.config))
    seed = int(config.get("control", {}).get("seed", 0))
    set_random_seed(seed)
    print(f"Random seed: {seed}")

    output_dir_value = args.output_dir or config.get("checkpoint", {}).get("dir")
    if output_dir_value is None:
        output_dir_value = TWO_TOWER_ROOT / "output" / "exp" / "dlinear"
    output_dir = Path(resolve_two_tower_path(output_dir_value))
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")

    device = setup_device(config)
    data_module, _ = prepare_data(config, device)
    model = create_model(config, device)

    optimizer_cfg = config.get("optimizer", {})
    optimizer = optim.Adam(
        model.parameters(),
        lr=float(optimizer_cfg.get("lr", 8e-6)),
        weight_decay=float(optimizer_cfg.get("weight_decay", 0.01)),
    )
    scheduler_cfg = config.get("scheduler", {})
    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=int(scheduler_cfg.get("step_size", 10)),
        gamma=float(scheduler_cfg.get("gamma", 0.1)),
    )

    train_cfg = config.get("train", {})
    epochs = int(train_cfg.get("epochs", 20))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    early_stop = bool(train_cfg.get("early_stop", True))
    patience = int(train_cfg.get("patience", 5))

    history = {
        "epochs": [],
        "config": config,
        "model": "DLinear",
        "model_config": resolve_dlinear_config(config),
        "loss_type": model.loss_type,
        "normalize_values": data_module.cfg.normalize_values,
        "value_normalization": data_module.cfg.value_normalization,
        "value_mean": data_module.value_mean,
        "value_std": data_module.value_std,
        "best_val_loss": float("inf"),
        "best_val_rmse": float("inf"),
        "validation_metric": "RMSE",
        "training_status": "completed",
    }
    best_val_loss = float("inf")
    best_val_rmse = float("inf")
    patience_counter = 0
    total_start = time.time()

    print("\nStarting DLinear training")
    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        train_metrics = train_epoch(
            model,
            data_module.train_dataloader(),
            optimizer,
            device,
            grad_clip,
        )
        val_metrics = validate(model, data_module.val_dataloader(), device)
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        epoch_info = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_rmse": train_metrics["rmse"],
            "val_loss": val_metrics["loss"],
            "val_rmse": val_metrics["rmse"],
            "lr": current_lr,
            "epoch_time_sec": time.time() - epoch_start,
            "total_time_sec": time.time() - total_start,
        }
        history["epochs"].append(epoch_info)

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            history["best_val_loss"] = best_val_loss

        if val_metrics["rmse"] < best_val_rmse:
            best_val_rmse = val_metrics["rmse"]
            history["best_val_rmse"] = best_val_rmse
            patience_counter = 0
            checkpoint_dir = output_dir / "checkpoints"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_metrics["loss"],
                    "val_rmse": val_metrics["rmse"],
                    "train_loss": train_metrics["loss"],
                    "train_rmse": train_metrics["rmse"],
                },
                checkpoint_dir / "best_model.pt",
            )
            print(f"Epoch {epoch}: saved best model (val RMSE {best_val_rmse:.6f})")
        else:
            patience_counter += 1

        print(
            f"Epoch {epoch:2d}/{epochs} | train {model.loss_type.upper()} "
            f"{train_metrics['loss']:.6f} | train RMSE {train_metrics['rmse']:.6f} | "
            f"val {model.loss_type.upper()} {val_metrics['loss']:.6f} | "
            f"val RMSE {val_metrics['rmse']:.6f} | lr {current_lr:.1e} | "
            f"time {epoch_info['epoch_time_sec']:.1f}s"
        )

        if early_stop and patience_counter >= patience:
            history["training_status"] = "early_stopped"
            print(f"Early stopping after {patience} epochs without RMSE improvement")
            break

    save_training_history(history, output_dir)
    plot_loss_curves(history, output_dir)

    checkpoint_path = output_dir / "checkpoints" / "best_model.pt"
    val_artifacts = save_best_model_split_artifacts(
        model=model,
        dataloader=data_module.val_dataloader(),
        device=device,
        checkpoint_path=checkpoint_path,
        output_dir=output_dir,
        data_module=data_module,
        prefix="best_model_val",
        title="DLinear Best Model on Validation",
    )
    test_artifacts = save_best_model_split_artifacts(
        model=model,
        dataloader=data_module.test_dataloader(),
        device=device,
        checkpoint_path=checkpoint_path,
        output_dir=output_dir,
        data_module=data_module,
        prefix="best_model_test",
        title="DLinear Best Model on Test",
    )

    best_epoch = min(history["epochs"], key=lambda row: row["val_rmse"])["epoch"]
    final_epoch = history["epochs"][-1]
    summary = {
        "model": "DLinear",
        "seed": seed,
        "status": history["training_status"],
        "total_epochs": len(history["epochs"]),
        "loss_type": model.loss_type,
        "best_val_loss": best_val_loss,
        "best_val_rmse": best_val_rmse,
        "best_epoch": best_epoch,
        "validation_metric": "RMSE",
        "normalization": {
            "enabled": data_module.cfg.normalize_values,
            "type": data_module.cfg.value_normalization,
            "value_mean": data_module.value_mean,
            "value_std": data_module.value_std,
            "per_device_count": len(data_module.value_stats_by_sensor),
        },
        "dlinear": resolve_dlinear_config(config),
        "final_train_loss": final_epoch["train_loss"],
        "final_train_rmse": final_epoch["train_rmse"],
        "final_val_loss": final_epoch["val_loss"],
        "final_val_rmse": final_epoch["val_rmse"],
        "total_time_sec": final_epoch["total_time_sec"],
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "output_dir": str(output_dir),
    }
    for split, artifacts in (("val", val_artifacts), ("test", test_artifacts)):
        if artifacts is not None:
            summary[f"{split}_prediction_metrics"] = {
                "mae": artifacts["mae"],
                "rmse": artifacts["rmse"],
                "num_points": artifacts["num_points"],
            }
            summary[f"{split}_prediction_plot"] = artifacts["plot"]
            summary[f"{split}_predictions_csv"] = artifacts["csv"]

    with (output_dir / "model_config.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "model": "DLinear",
                "parameters": summary["parameters"],
                "config": config,
                "resolved_dlinear": summary["dlinear"],
                "best_val_loss": best_val_loss,
                "best_val_rmse": best_val_rmse,
                "training_status": history["training_status"],
            },
            handle,
            indent=2,
        )
    with (output_dir / "training_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print("\nDLinear training complete")
    print(f"   best validation RMSE: {best_val_rmse:.6f} (epoch {best_epoch})")
    print(f"   output: {output_dir}")
    return summary


if __name__ == "__main__":
    main()

