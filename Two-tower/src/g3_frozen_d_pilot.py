"""Frozen-D G3 pilot runner.

This entry point is intentionally self-contained around the existing MSE
predictor and the standalone conditional discriminator.  It does not modify
train.py, the data module, or the discriminator implementation.

Protocol:
  1. Load a strict source-only YAML and an existing MSE checkpoint.
  2. Train D with the same source-train window as real/fake, differing only in
     the future candidate values.
  3. Freeze D and update only the projection layer that is actually used by the
     metadata_attention_hypernetwork path.
  4. Run a same-step pure-MSE continuation control from the same checkpoint and
     with the same materialized batch schedule.
  5. Select continuation/G3 checkpoints using source validation only, then
     report target test once at the end.

The script deliberately refuses CUDA fallback, strict-protocol violations,
missing metadata vocabulary, and observed context/query truncation unless an
explicit override is supplied.  It does not start work on import.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, Mapping, MutableMapping, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml


SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from train import (  # noqa: E402
    create_data_module,
    create_model,
    load_config,
    prepare_runtime_paths,
    set_random_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="G3 pilot: frozen conditional D followed by frozen-D G tuning"
    )
    parser.add_argument("--config", required=True, help="strict source-only YAML")
    parser.add_argument("--checkpoint", required=True, help="existing MSE checkpoint")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="data-disk output directory (default: checkpoint parent/g3_frozen_d_pilot)",
    )
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument(
        "--device",
        default=None,
        help="cuda[:N], cpu, or auto; config train.device is used when omitted",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=64,
        help="batch size used only for source-val/target-test evaluation",
    )
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--d-steps", type=int, default=500)
    parser.add_argument("--g-steps", type=int, default=200)
    parser.add_argument("--lambda-adv", type=float, default=0.01)
    parser.add_argument("--g-lr", type=float, default=4e-6)
    parser.add_argument("--d-lr", type=float, default=2e-4)
    parser.add_argument(
        "--d-history-cap",
        type=int,
        default=None,
        help="explicit D-only recent-history cap; default keeps every valid history token",
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=50,
        help="source-val checkpoint-selection interval in G steps",
    )
    parser.add_argument(
        "--length-audit-limit",
        type=int,
        default=256,
        help="number of evenly spaced anchors per split to audit; <=0 audits all",
    )
    parser.add_argument(
        "--allow-context-truncation",
        action="store_true",
        help="explicitly allow dataset context/query truncation after the length audit",
    )
    parser.add_argument(
        "--target-reference-csv",
        default=None,
        help="held-out-house train CSV used only for final offline nRMSE denominators",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
        help="gradient clipping for the single trainable projection layer",
    )
    return parser.parse_args()


def _resolve_device(requested: Optional[str], cfg: Mapping[str, Any]) -> torch.device:
    value = requested
    if value is None:
        value = str(cfg.get("train", {}).get("device", "auto"))
    value = str(value).strip().lower()
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if value.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"requested {value!r}, but CUDA is unavailable; refusing CPU fallback"
        )
    return torch.device(value)


def _resolve_path(value: str | Path, base: Path = PROJECT_ROOT) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base / path).resolve()


def _call_with_oom_guard(label: str, function, *args, **kwargs):
    """Fail loudly on OOM; never silently shrink batches or token lengths."""
    try:
        return function(*args, **kwargs)
    except RuntimeError as exc:
        message = str(exc).lower()
        is_oom = "out of memory" in message
        if hasattr(torch.cuda, "OutOfMemoryError"):
            is_oom = is_oom or isinstance(exc, torch.cuda.OutOfMemoryError)
        if not is_oom:
            raise
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise RuntimeError(
            f"{label} hit CUDA OOM with the configured full token lengths; "
            "no automatic truncation or CPU fallback was applied. "
            "Retry explicitly with --batch-size 1 and/or a smaller "
            "--eval-batch-size."
        ) from exc


def _strict_protocol_guard(cfg: Mapping[str, Any]) -> None:
    dataset = cfg.get("dataset", {})
    model = cfg.get("model", {})
    query = cfg.get("query_config", {})
    if dataset.get("strict_source_stats") is not True:
        raise ValueError("G3 requires dataset.strict_source_stats: true")
    if dataset.get("normalize_values") is not True:
        raise ValueError("G3 requires source-only value normalization")
    if str(dataset.get("value_normalization", "")).lower() != "global":
        raise ValueError("G3 requires dataset.value_normalization: global")
    if dataset.get("vocab_stats_csv") not in (None, "", []):
        raise ValueError(
            "G3 metadata-only vocab guard failed: vocab_stats_csv must be null"
        )
    names = dataset.get("sensor_vocab_names")
    if not isinstance(names, (list, tuple)) or not names:
        raise ValueError(
            "G3 metadata-only vocab guard failed: sensor_vocab_names is empty"
        )
    names = [str(name) for name in names]
    if len(set(names)) != len(names):
        raise ValueError("sensor_vocab_names contains duplicates")
    if int(query.get("context_max_len", 0)) <= 0:
        raise ValueError("query_config.context_max_len must be positive")
    if int(query.get("query_max_len", 0)) <= 0:
        raise ValueError("query_config.query_max_len must be positive")
    if int(model.get("context_max_len", 0)) != int(query.get("context_max_len", 0)):
        raise ValueError(
            "model.context_max_len and query_config.context_max_len must agree; "
            "otherwise token lengths could be silently changed"
        )
    if str(model.get("query_decoder_mode", "")) != "metadata_attention_hypernetwork":
        raise ValueError(
            "G3 frozen-output protocol expects query_decoder_mode="
            "metadata_attention_hypernetwork"
        )
    if str(model.get("context_backbone", "")) != "timemixer_full":
        raise ValueError("G3 frozen-output protocol expects context_backbone=timemixer_full")


def _to_device(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device, non_blocking=True)
        if isinstance(value, torch.Tensor)
        else value
        for key, value in batch.items()
    }


def _prediction(model: torch.nn.Module, batch: Mapping[str, Any]) -> torch.Tensor:
    output = model(batch)
    if not isinstance(output, Mapping) or "prediction" not in output:
        raise KeyError("predictor forward must return a mapping with 'prediction'")
    prediction = output["prediction"]
    if prediction.ndim == 2:
        prediction = prediction.unsqueeze(-1)
    if prediction.ndim != 3 or prediction.shape[-1] != 1:
        raise ValueError(
            f"predictor prediction must have shape [B,F,1], got {tuple(prediction.shape)}"
        )
    return prediction


def _valid_mask(batch: Mapping[str, Any], target: torch.Tensor) -> torch.Tensor:
    mask = batch.get("mask_reg")
    if mask is None:
        return torch.ones(target.shape[:2], dtype=torch.bool, device=target.device)
    mask = mask.bool()
    if mask.shape != target.shape[:2]:
        raise ValueError(
            f"mask_reg shape {tuple(mask.shape)} does not match target {tuple(target.shape)}"
        )
    return mask


def _masked_mse(
    prediction: torch.Tensor, target: torch.Tensor, valid: torch.Tensor
) -> torch.Tensor:
    mask = valid.unsqueeze(-1).expand_as(prediction)
    values = (prediction - target).masked_select(mask)
    if values.numel() == 0:
        return prediction.sum() * 0.0
    return values.square().mean()


def _sequence_logits(
    discriminator: torch.nn.Module,
    batch: Mapping[str, Any],
    candidate_values: torch.Tensor,
) -> torch.Tensor:
    logits = discriminator(batch, candidate_values)
    if isinstance(logits, Mapping):
        for key in ("logits", "logit", "score"):
            if key in logits:
                logits = logits[key]
                break
        else:
            raise KeyError("D mapping output must contain logits/logit/score")
    if not isinstance(logits, torch.Tensor):
        logits = torch.as_tensor(logits, device=candidate_values.device)
    logits = logits.reshape(-1)
    if logits.shape[0] != candidate_values.shape[0]:
        raise ValueError(
            f"D must return one logit per window: got {tuple(logits.shape)} for "
            f"batch {candidate_values.shape[0]}"
        )
    return logits


def _cpu_state_dict(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}


def _load_predictor_checkpoint(
    model: torch.nn.Module, checkpoint_path: Path, device: torch.device
) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, Mapping) else checkpoint
    if not isinstance(state, Mapping):
        raise TypeError("checkpoint does not contain a model_state_dict mapping")
    # Strict means an architecture mismatch is an error, never a partial load.
    model.load_state_dict(state, strict=True)
    return dict(checkpoint) if isinstance(checkpoint, Mapping) else {}


def _light_checkpoint_metadata(info: Mapping[str, Any]) -> dict[str, Any]:
    """Keep only small epoch/validation fields from the source checkpoint."""
    allowed = {
        "epoch",
        "step",
        "global_step",
        "best_epoch",
        "val_loss",
        "val_mse",
        "val_reg_mse",
        "val_rmse",
        "val_nrmse",
        "best_val_loss",
        "best_val_mse",
        "best_val_nrmse",
        "metrics",
        "val_metrics",
    }
    metadata: dict[str, Any] = {}
    for key in allowed:
        if key not in info:
            continue
        value = info[key]
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, (str, int, float, bool)) or value is None:
            metadata[key] = value
        elif key in {"metrics", "val_metrics"} and isinstance(value, Mapping):
            small = {}
            for subkey, subvalue in value.items():
                if isinstance(subvalue, np.generic):
                    subvalue = subvalue.item()
                if isinstance(subvalue, (str, int, float, bool)) or subvalue is None:
                    small[str(subkey)] = subvalue
            if small:
                metadata[key] = small
    return metadata


def _projection_layer(model: torch.nn.Module) -> torch.nn.Module:
    path = "context_tower.timemixer_backbone.timemixer.projection_layer"
    cursor: Any = model
    for name in path.split("."):
        if not hasattr(cursor, name):
            raise AttributeError(
                f"required active G output path is missing: {path}; failed at {name!r}"
            )
        cursor = getattr(cursor, name)
    if not isinstance(cursor, torch.nn.Module):
        raise TypeError(f"{path} is not an nn.Module")
    if not any(isinstance(p, torch.nn.Parameter) for p in cursor.parameters()):
        raise ValueError(f"{path} has no trainable parameters")
    return cursor


def _freeze_for_g(model: torch.nn.Module) -> tuple[torch.nn.Module, list[str]]:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    layer = _projection_layer(model)
    for parameter in layer.parameters():
        parameter.requires_grad_(True)
    trainable = [
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    ]
    if not trainable:
        raise RuntimeError("G freeze guard left no trainable parameters")
    if any(not name.startswith(
        "context_tower.timemixer_backbone.timemixer.projection_layer."
    ) for name in trainable):
        raise RuntimeError(f"unexpected trainable G parameters: {trainable}")
    return layer, trainable


def _freeze_d(discriminator: torch.nn.Module) -> list[str]:
    for parameter in discriminator.parameters():
        parameter.requires_grad_(False)
    return [
        name
        for name, parameter in discriminator.named_parameters() if parameter.requires_grad
    ]


def _semantic_table(cfg: Mapping[str, Any], sensor_vocab: Mapping[str, int]) -> torch.Tensor:
    model_cfg = cfg.get("model", {})
    raw_path = model_cfg.get("semantic_device_embedding_path")
    if not raw_path:
        raise ValueError("G3 requires model.semantic_device_embedding_path")
    path = _resolve_path(raw_path)
    if not path.exists():
        raise FileNotFoundError(f"semantic embedding asset not found: {path}")
    with np.load(path, allow_pickle=True) as asset:
        if "sensor_names" not in asset or "embeddings" not in asset:
            raise KeyError(
                f"{path} must contain sensor_names and embeddings for metadata-only D"
            )
        names = []
        for value in asset["sensor_names"].reshape(-1).tolist():
            if isinstance(value, bytes):
                value = value.decode("utf-8")
            names.append(str(value))
        embeddings = np.asarray(asset["embeddings"])
    if embeddings.ndim != 2 or len(names) != embeddings.shape[0]:
        raise ValueError(
            f"invalid semantic asset shape: names={len(names)}, embeddings={embeddings.shape}"
        )
    by_name = {name: index for index, name in enumerate(names)}
    ordered = sorted(sensor_vocab.items(), key=lambda item: item[1])
    missing = [name for name, _ in ordered if name not in by_name]
    if missing:
        raise ValueError(
            "semantic metadata is missing vocabulary devices: "
            + ", ".join(missing[:10])
        )
    rows = np.stack([embeddings[by_name[name]] for name, _ in ordered], axis=0)
    table = torch.as_tensor(rows, dtype=torch.float32)
    if not torch.isfinite(table).all():
        raise ValueError("semantic embedding table contains non-finite values")
    return table


def _raw_context_query_lengths(dataset: Any, anchor_index: int) -> tuple[int, int]:
    anchor_idx = int(dataset.anchor_indices[anchor_index])
    anchor_time = float(dataset.timestamps[anchor_idx])
    cfg = dataset.cfg
    left_bound = anchor_time - cfg.history_window_sec
    left_idx = np.searchsorted(dataset.timestamps, left_bound, side="left")
    context_indices = np.arange(left_idx, anchor_idx, dtype=np.int64)
    context_indices = dataset._filter_same_group(context_indices, anchor_idx)
    if dataset.context_member is not None and context_indices.size:
        context_indices = context_indices[dataset.context_member[context_indices]]
    cap = getattr(cfg, "context_per_device_cap", None)
    if cap is not None and int(cap) > 0 and context_indices.size:
        sensors = dataset.sensor_indices[context_indices]
        reverse = sensors[::-1]
        order = np.argsort(reverse, kind="stable")
        _, counts = np.unique(reverse[order], return_counts=True)
        ranks_sorted = (
            np.concatenate([np.arange(count) for count in counts])
            if counts.size
            else np.empty(0, dtype=np.int64)
        )
        ranks = np.empty(reverse.shape[0], dtype=np.int64)
        ranks[order] = ranks_sorted
        context_indices = context_indices[(ranks < int(cap))[::-1]]
    query_indices = dataset._build_queries(anchor_idx)
    if isinstance(query_indices, tuple):
        query_indices = query_indices[2]
        query_indices = query_indices[query_indices >= 0]
    return int(context_indices.size), int(np.asarray(query_indices).size)


def _audit_lengths(
    data_module: Any, limit: int, allow_truncation: bool
) -> dict[str, Any]:
    query_cfg = data_module.query_cfg
    if query_cfg is None:
        raise RuntimeError("G3 requires event_query QueryConfig")
    context_limit = int(query_cfg.context_max_len)
    query_limit = int(query_cfg.query_max_len)
    report: dict[str, Any] = {
        "context_limit": context_limit,
        "query_limit": query_limit,
        "allow_truncation": bool(allow_truncation),
        "splits": {},
    }
    for split_name, dataset in (
        ("train", data_module.train_dataset),
        ("val", data_module.val_dataset),
        ("test", data_module.test_dataset),
    ):
        if dataset is None:
            raise RuntimeError(f"{split_name} dataset is missing")
        size = len(dataset)
        if size == 0:
            raise RuntimeError(f"{split_name} dataset has no anchors")
        if limit <= 0 or limit >= size:
            indices = np.arange(size, dtype=np.int64)
            scope = "all"
        else:
            indices = np.unique(np.linspace(0, size - 1, limit, dtype=np.int64))
            scope = f"evenly_spaced_{len(indices)}"
        context_lengths: list[int] = []
        query_lengths: list[int] = []
        for index in indices.tolist():
            context_len, query_len = _raw_context_query_lengths(dataset, int(index))
            context_lengths.append(context_len)
            query_lengths.append(query_len)
        max_context = int(max(context_lengths))
        max_query = int(max(query_lengths))
        context_over = int(sum(length > context_limit for length in context_lengths))
        query_over = int(sum(length > query_limit for length in query_lengths))
        split_report = {
            "anchors": int(size),
            "audit_scope": scope,
            "audited_anchors": int(len(indices)),
            "max_raw_context_tokens": max_context,
            "max_raw_query_tokens": max_query,
            "num_context_over_limit": context_over,
            "num_query_over_limit": query_over,
        }
        report["splits"][split_name] = split_report
        if (context_over or query_over) and not allow_truncation:
            raise RuntimeError(
                f"{split_name} has raw context/query tokens above the configured "
                f"limits ({context_limit}, {query_limit}); refusing silent truncation. "
                "Use an explicit cap in the YAML or --allow-context-truncation."
            )
    return report


def _build_batch_stream(
    data_module: Any, steps: int, seed: int, device: torch.device
) -> Iterator[dict[str, Any]]:
    if steps <= 0:
        return
    epoch = 0
    yielded = 0
    while yielded < steps:
        set_random_seed(seed + epoch)
        loader = data_module.train_dataloader()
        for batch in loader:
            yield _to_device(batch, device)
            yielded += 1
            if yielded >= steps:
                break
        epoch += 1


def _materialize_schedule(
    data_module: Any, steps: int, seed: int
) -> list[dict[str, Any]]:
    if steps <= 0:
        return []
    schedule: list[dict[str, Any]] = []
    epoch = 0
    while len(schedule) < steps:
        set_random_seed(seed + epoch)
        loader = data_module.train_dataloader()
        for batch in loader:
            schedule.append(batch)
            if len(schedule) >= steps:
                break
        epoch += 1
    return schedule


def _train_discriminator(
    discriminator: torch.nn.Module,
    model: torch.nn.Module,
    data_module: Any,
    device: torch.device,
    steps: int,
    lr: float,
    seed: int,
) -> dict[str, Any]:
    if steps <= 0:
        raise ValueError("d_steps must be positive")
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    discriminator.train()
    optimizer = torch.optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))
    losses: list[float] = []
    accuracies: list[float] = []
    start = time.time()
    for step, batch in enumerate(
        _build_batch_stream(data_module, steps, seed, device), start=1
    ):
        target = batch.get("target_reg")
        if target is None:
            raise KeyError("batch is missing target_reg")
        valid = _valid_mask(batch, target)
        if not valid.any(dim=1).all():
            raise ValueError("every D window must have at least one valid future event")
        with torch.no_grad():
            fake = _prediction(model, batch)
        real_logits = _sequence_logits(discriminator, batch, target)
        fake_logits = _sequence_logits(discriminator, batch, fake.detach())
        real_loss = F.binary_cross_entropy_with_logits(
            real_logits, torch.ones_like(real_logits)
        )
        fake_loss = F.binary_cross_entropy_with_logits(
            fake_logits, torch.zeros_like(fake_logits)
        )
        loss = real_loss + fake_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            accuracy = 0.5 * (
                (real_logits > 0).float().mean() + (fake_logits < 0).float().mean()
            )
        losses.append(float(loss.detach().cpu()))
        accuracies.append(float(accuracy.detach().cpu()))
        if step == 1 or step % max(1, min(100, steps // 5)) == 0 or step == steps:
            print(
                f"[D] step {step}/{steps} loss={np.mean(losses[-20:]):.5f} "
                f"acc={np.mean(accuracies[-20:]):.3f}",
                flush=True,
            )
    return {
        "seed": int(seed),
        "steps": int(steps),
        "loss_mean_last20": float(np.mean(losses[-20:])),
        "accuracy_mean_last20": float(np.mean(accuracies[-20:])),
        "elapsed_sec": float(time.time() - start),
    }


@torch.no_grad()
def _last_values(
    batch: Mapping[str, Any], query_shape: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    context_sensor = batch["context_sensor"].long()
    context_value = batch["context_value"]
    if context_value.ndim == 3:
        context_value = context_value.squeeze(-1)
    context_time = batch["context_time"]
    context_mask = batch["context_mask"].bool()
    query_sensor = batch["query_sensor"].long()
    query_time = batch["query_time"]
    batch_size, future_len = query_shape
    valid_context = ~context_mask
    same = (
        context_sensor.unsqueeze(1) == query_sensor.unsqueeze(2)
    ) & valid_context.unsqueeze(1)
    context_time = context_time.masked_fill(context_mask, float("-inf"))
    context_time = context_time.unsqueeze(1).expand(batch_size, future_len, -1)
    latest = context_time.masked_fill(~same, float("-inf")).argmax(dim=-1)
    has_last = same.any(dim=-1)
    last = context_value.unsqueeze(1).expand(batch_size, future_len, -1).gather(
        2, latest.unsqueeze(-1)
    ).squeeze(-1)
    return last.masked_fill(~has_last, 0.0), has_last


def _collect_predictions(
    model: torch.nn.Module,
    loader: Iterable[Mapping[str, Any]],
    data_module: Any,
    device: torch.device,
) -> dict[str, np.ndarray]:
    model.eval()
    fields: dict[str, list[np.ndarray]] = {
        "prediction": [],
        "target": [],
        "device_id": [],
        "query_time": [],
        "anchor_time": [],
        "horizon": [],
        "last_value": [],
        "has_last": [],
        "window_id": [],
    }
    window_offset = 0
    with torch.no_grad():
        for batch in loader:
            gpu_batch = _to_device(batch, device)
            target = gpu_batch.get("target_reg")
            if target is None:
                continue
            valid = _valid_mask(gpu_batch, target)
            prediction = _prediction(model, gpu_batch)
            last_value, has_last = _last_values(
                gpu_batch, tuple(target.shape[:2])
            )
            batch_size, future_len = target.shape[:2]
            for row in range(batch_size):
                keep = valid[row]
                if not keep.any():
                    continue
                count = int(keep.sum().item())
                fields["prediction"].append(
                    prediction[row, keep, 0].detach().cpu().numpy()
                )
                fields["target"].append(
                    target[row, keep, 0].detach().cpu().numpy()
                )
                fields["device_id"].append(
                    gpu_batch["query_sensor"][row, keep].detach().cpu().numpy()
                )
                fields["query_time"].append(
                    gpu_batch["query_time"][row, keep].detach().cpu().numpy()
                )
                fields["anchor_time"].append(
                    gpu_batch["anchor_time"][row]
                    .expand(count)
                    .detach()
                    .cpu()
                    .numpy()
                )
                fields["horizon"].append(
                    (
                        gpu_batch["query_time"][row, keep]
                        - gpu_batch["anchor_time"][row]
                    )
                    .detach()
                    .cpu()
                    .numpy()
                )
                fields["last_value"].append(
                    last_value[row, keep].detach().cpu().numpy()
                )
                fields["has_last"].append(
                    has_last[row, keep].detach().cpu().numpy()
                )
                fields["window_id"].append(
                    np.full(count, window_offset + row, dtype=np.int64)
                )
            window_offset += batch_size
    if not fields["prediction"]:
        raise RuntimeError("split produced no valid query values")
    return {key: np.concatenate(value, axis=0) for key, value in fields.items()}


def _reference_stats(csv_path: Path) -> dict[str, dict[str, float]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"offline reference CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    required = {"d_name", "d_value"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"{csv_path} missing {sorted(missing)}")
    values = pd.to_numeric(df["d_value"], errors="coerce")
    frame = pd.DataFrame({"name": df["d_name"].astype(str), "value": values})
    frame = frame[np.isfinite(frame["value"].to_numpy())]
    if frame.empty:
        raise ValueError(f"{csv_path} has no finite d_value rows")
    grouped = frame.groupby("name", sort=True)["value"]
    result: dict[str, dict[str, float]] = {}
    for name, group in grouped:
        array = group.to_numpy(dtype=np.float64)
        mean = float(np.mean(array))
        std = float(np.std(array))
        result[str(name)] = {
            "mean": mean,
            "std": std,
            "n": int(array.size),
        }
    return result


def _reference_denominators(
    names: Iterable[Any],
    reference: Mapping[str, Mapping[str, float]],
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Return per-row train stds and eligibility without inventing denominators."""
    name_list = [str(name) for name in names]
    values = np.full(len(name_list), np.nan, dtype=np.float64)
    eligible = np.zeros(len(name_list), dtype=bool)
    excluded: list[dict[str, Any]] = []
    for name in sorted(set(name_list)):
        positions = np.asarray([index for index, item in enumerate(name_list) if item == name])
        stats = reference.get(name)
        if stats is None:
            reason = "missing_reference"
            std = float("nan")
        else:
            try:
                std = float(stats["std"])
            except (KeyError, TypeError, ValueError):
                std = float("nan")
            if not np.isfinite(std):
                reason = "nonfinite_reference_std"
            elif std <= 1e-8:
                reason = "zero_or_negative_reference_std"
            else:
                reason = ""
        if reason:
            excluded.append(
                {
                    "device_name": name,
                    "reason": reason,
                    "reference_std": None if not np.isfinite(std) else float(std),
                    "num_queries": int(positions.size),
                }
            )
            continue
        values[positions] = std
        eligible[positions] = True
    return values, eligible, excluded


def _metric_summary(
    outputs: Mapping[str, np.ndarray],
    data_module: Any,
    reference: Mapping[str, Mapping[str, float]],
) -> dict[str, Any]:
    ids = outputs["device_id"].astype(np.int64)
    names_by_id = {int(index): name for name, index in data_module.sensor_vocab.items()}
    names = np.asarray(
        [names_by_id.get(int(index), str(index)) for index in ids], dtype=object
    )
    refs, eligible, excluded = _reference_denominators(names, reference)
    prediction_n = data_module.inverse_transform_values(
        outputs["prediction"], ids
    ).astype(np.float64)
    target_n = data_module.inverse_transform_values(
        outputs["target"], ids
    ).astype(np.float64)
    last_n = data_module.inverse_transform_values(
        outputs["last_value"], ids
    ).astype(np.float64)
    error = prediction_n - target_n
    normalized_rows = eligible & np.isfinite(refs)
    normalized_error = error[normalized_rows] / refs[normalized_rows]
    if normalized_error.size == 0:
        raise ValueError(
            "no finite positive train-reference denominator remains for nRMSE; "
            f"excluded_devices={excluded}"
        )

    per_device: dict[str, Any] = {}
    eligible_nrmse: list[float] = []
    for name in sorted(set(names.tolist())):
        selected = names == name
        e = error[selected]
        device_eligible = bool(eligible[selected].all())
        row: dict[str, Any] = {
            "n": int(selected.sum()),
            "rmse": float(np.sqrt(np.mean(np.square(e)))),
            "mae": float(np.mean(np.abs(e))),
            "nrmse": None,
            "reference_std": None,
            "normalized_num_queries": 0,
        }
        if device_eligible:
            device_refs = refs[selected]
            device_error = e / device_refs
            device_nrmse = float(np.sqrt(np.mean(np.square(device_error))))
            row["nrmse"] = device_nrmse
            row["reference_std"] = float(device_refs[0])
            row["normalized_num_queries"] = int(selected.sum())
            eligible_nrmse.append(device_nrmse)
        per_device[str(name)] = row

    change = _change_diagnostics(
        prediction_n,
        target_n,
        last_n,
        outputs["has_last"].astype(bool),
        refs,
        eligible,
    )
    pooled_nrmse = float(np.sqrt(np.mean(np.square(normalized_error))))
    macro_nrmse = float(np.mean(np.asarray(eligible_nrmse, dtype=np.float64)))
    return {
        "n": int(error.size),
        "raw_n": int(error.size),
        "raw_num_points": int(error.size),
        "pooled_nrmse": pooled_nrmse,
        "macro_nrmse": macro_nrmse,
        "pooled_num_points": int(normalized_error.size),
        "macro_num_devices": int(len(eligible_nrmse)),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "mae": float(np.mean(np.abs(error))),
        "reference_devices": int(len(reference)),
        "evaluated_devices": int(len(per_device)),
        "excluded_devices": excluded,
        "per_device": per_device,
        "change_diagnostics": change,
    }


def _change_diagnostics(
    prediction: np.ndarray,
    target: np.ndarray,
    last: np.ndarray,
    has_last: np.ndarray,
    refs: np.ndarray,
    eligible: np.ndarray,
) -> dict[str, Any]:
    selected = eligible & has_last & np.isfinite(last) & np.isfinite(refs)
    if not selected.any():
        return {
            "n_with_last": 0,
            "n_eligible_reference_rows": int(eligible.sum()),
        }
    pred_delta = np.abs(prediction[selected] - last[selected]) / refs[selected]
    true_delta = np.abs(target[selected] - last[selected]) / refs[selected]
    diagnostics: dict[str, Any] = {
        "n_with_last": int(selected.sum()),
        "n_eligible_reference_rows": int(eligible.sum()),
        "pred_abs_delta_mean_sigma": float(np.mean(pred_delta)),
        "true_abs_delta_mean_sigma": float(np.mean(true_delta)),
        "pred_abs_delta_rms_sigma": float(np.sqrt(np.mean(np.square(pred_delta)))),
        "true_abs_delta_rms_sigma": float(np.sqrt(np.mean(np.square(true_delta)))),
        "thresholds_sigma": {},
    }
    for threshold in (0.5, 1.0, 2.0, 3.0):
        pred_jump = pred_delta > threshold
        true_jump = true_delta > threshold
        false_jump = pred_jump & ~true_jump
        missed_jump = true_jump & ~pred_jump
        diagnostics["thresholds_sigma"][str(threshold)] = {
            "pred_jump_rate": float(np.mean(pred_jump)),
            "true_jump_rate": float(np.mean(true_jump)),
            "false_jump_rate": float(np.mean(false_jump)),
            "missed_jump_rate": float(np.mean(missed_jump)),
            "false_jump_count": int(false_jump.sum()),
            "missed_jump_count": int(missed_jump.sum()),
        }
    return diagnostics


def _write_prediction_csv(
    path: Path,
    outputs: Mapping[str, np.ndarray],
    data_module: Any,
    reference: Mapping[str, Mapping[str, float]],
) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = outputs["device_id"].astype(np.int64)
    names_by_id = {int(index): name for name, index in data_module.sensor_vocab.items()}
    names = [names_by_id.get(int(index), str(index)) for index in ids]
    refs, eligible, _ = _reference_denominators(names, reference)
    prediction = data_module.inverse_transform_values(outputs["prediction"], ids)
    target = data_module.inverse_transform_values(outputs["target"], ids)
    last = data_module.inverse_transform_values(outputs["last_value"], ids)
    error = prediction - target
    has_last = outputs["has_last"].astype(bool)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "row_id",
                "window_id",
                "anchor_time",
                "query_time",
                "device_id",
                "device_name",
                "horizon_sec",
                "label",
                "prediction",
                "error",
                "abs_error",
                "last_value",
                "has_last",
                "abs_delta_pred",
                "abs_delta_true",
                "abs_delta_pred_sigma",
                "abs_delta_true_sigma",
                "reference_std",
            ]
        )
        for index in range(error.size):
            writer.writerow(
                [
                    index,
                    int(outputs["window_id"][index]),
                    f"{float(outputs['anchor_time'][index]):.6f}",
                    f"{float(outputs['query_time'][index]):.6f}",
                    int(ids[index]),
                    names[index],
                    f"{float(outputs['horizon'][index]):.6f}",
                    f"{float(target[index]):.8f}",
                    f"{float(prediction[index]):.8f}",
                    f"{float(error[index]):.8f}",
                    f"{float(abs(error[index])):.8f}",
                    "" if not has_last[index] else f"{float(last[index]):.8f}",
                    int(has_last[index]),
                    "" if not has_last[index] else f"{float(abs(prediction[index] - last[index])):.8f}",
                    "" if not has_last[index] else f"{float(abs(target[index] - last[index])):.8f}",
                    (
                        ""
                        if not (has_last[index] and eligible[index])
                        else f"{float(abs(prediction[index] - last[index]) / refs[index]):.8f}"
                    ),
                    (
                        ""
                        if not (has_last[index] and eligible[index])
                        else f"{float(abs(target[index] - last[index]) / refs[index]):.8f}"
                    ),
                    "" if not eligible[index] else f"{float(refs[index]):.8f}",
                ]
            )
    return {"csv": str(path), "num_rows": int(error.size)}


def _prediction_row_order_hash(
    outputs: Mapping[str, np.ndarray],
    data_module: Any,
) -> dict[str, Any]:
    """Hash the canonical target-test query rows for cross-arm equality."""
    ids = outputs["device_id"].astype(np.int64)
    names_by_id = {int(index): name for name, index in data_module.sensor_vocab.items()}
    names = [names_by_id.get(int(index), str(index)) for index in ids]
    labels = data_module.inverse_transform_values(outputs["target"], ids)
    digest = hashlib.sha256()
    for anchor, query, name, label in zip(
        outputs["anchor_time"],
        outputs["query_time"],
        names,
        labels,
    ):
        digest.update(
            (
                f"{float(anchor):.6f}\t{float(query):.6f}\t"
                f"{name}\t{float(label):.8f}\n"
            ).encode("utf-8")
        )
    return {
        "sha256": digest.hexdigest(),
        "rows": int(labels.shape[0]),
        "columns": ["anchor_time", "query_time", "device_name", "label"],
    }


def _evaluate_split(
    model: torch.nn.Module,
    split: str,
    data_module: Any,
    device: torch.device,
    reference: Mapping[str, Mapping[str, float]],
    output_path: Optional[Path] = None,
    eval_batch_size: Optional[int] = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    loader_factory = {
        "val": data_module.val_dataloader,
        "test": data_module.test_dataloader,
    }[split]
    previous_batch_size = None
    if eval_batch_size is not None:
        if not hasattr(data_module, "cfg") or not hasattr(
            data_module.cfg, "batch_size"
        ):
            raise AttributeError(
                "data module does not expose a mutable cfg.batch_size for evaluation"
            )
        previous_batch_size = data_module.cfg.batch_size
        data_module.cfg.batch_size = int(eval_batch_size)
    try:
        loader = loader_factory()
        outputs = _call_with_oom_guard(
            f"{split} evaluation",
            _collect_predictions,
            model,
            loader,
            data_module,
            device,
        )
        metrics = _metric_summary(outputs, data_module, reference)
        if output_path is not None:
            metrics["prediction_csv"] = _write_prediction_csv(
                output_path, outputs, data_module, reference
            )["csv"]
        return metrics, outputs
    finally:
        if eval_batch_size is not None:
            data_module.cfg.batch_size = previous_batch_size


def _source_val_metric(
    model: torch.nn.Module,
    data_module: Any,
    device: torch.device,
    source_reference: Mapping[str, Mapping[str, float]],
    eval_batch_size: Optional[int] = None,
) -> float:
    metrics, _ = _evaluate_split(
        model,
        "val",
        data_module,
        device,
        source_reference,
        output_path=None,
        eval_batch_size=eval_batch_size,
    )
    return float(metrics["pooled_nrmse"])


def _train_g_branch(
    branch: str,
    model: torch.nn.Module,
    discriminator: torch.nn.Module,
    schedule: list[Mapping[str, Any]],
    data_module: Any,
    device: torch.device,
    source_reference: Mapping[str, Mapping[str, float]],
    base_state: Mapping[str, torch.Tensor],
    steps: int,
    lr: float,
    lambda_adv: float,
    eval_every: int,
    grad_clip: float,
    eval_batch_size: int,
    output_dir: Path,
) -> dict[str, Any]:
    model.load_state_dict(base_state, strict=True)
    layer, trainable_names = _freeze_for_g(model)
    discriminator.eval()
    _freeze_d(discriminator)
    optimizer = torch.optim.Adam(layer.parameters(), lr=lr)
    best_val = float("inf")
    best_step = 0
    best_state = _cpu_state_dict(model)
    history: list[dict[str, Any]] = []
    grad_norm_first: Optional[float] = None
    model.eval()
    for step, cpu_batch in enumerate(schedule[:steps], start=1):
        batch = _to_device(cpu_batch, device)
        target = batch.get("target_reg")
        if target is None:
            raise KeyError("batch is missing target_reg")
        valid = _valid_mask(batch, target)
        prediction = _prediction(model, batch)
        mse = _masked_mse(prediction, target, valid)
        if branch == "g3":
            logits = _sequence_logits(discriminator, batch, prediction)
            keep = valid.any(dim=1)
            adv = F.binary_cross_entropy_with_logits(
                logits[keep], torch.ones_like(logits[keep])
            )
            loss = mse + float(lambda_adv) * adv
        elif branch == "mse_continuation":
            adv = prediction.sum() * 0.0
            loss = mse
        else:
            raise ValueError(f"unknown branch {branch}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if step == 1:
            grad_norm_first = float(
                torch.sqrt(
                    sum(
                        parameter.grad.detach().square().sum()
                        for parameter in layer.parameters()
                        if parameter.grad is not None
                    )
                ).detach().cpu()
            )
            if not np.isfinite(grad_norm_first) or grad_norm_first <= 0.0:
                raise RuntimeError(
                    "active projection_layer received no gradient; refusing to "
                    "claim a G3 update"
                )
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(layer.parameters(), max_norm=grad_clip)
        optimizer.step()
        if step == 1 or step % max(1, eval_every) == 0 or step == steps:
            val_nrmse = _source_val_metric(
                model,
                data_module,
                device,
                source_reference,
                eval_batch_size=eval_batch_size,
            )
            record = {
                "step": int(step),
                "mse": float(mse.detach().cpu()),
                "adv": float(adv.detach().cpu()),
                "loss": float(loss.detach().cpu()),
                "source_val_pooled_nrmse": float(val_nrmse),
            }
            history.append(record)
            if val_nrmse < best_val:
                best_val = val_nrmse
                best_step = step
                best_state = _cpu_state_dict(model)
            print(
                f"[{branch}] step {step}/{steps} mse={record['mse']:.5f} "
                f"adv={record['adv']:.5f} source_val_nrmse={val_nrmse:.5f}",
                flush=True,
            )
    final_state = _cpu_state_dict(model)
    torch.save(
        {
            "branch": branch,
            "steps": int(steps),
            "model_state_dict": final_state,
            "trainable_parameters": trainable_names,
            "best_step": int(best_step),
            "best_source_val_pooled_nrmse": float(best_val),
            "history": history,
        },
        output_dir / f"{branch}_final.pt",
    )
    torch.save(
        {
            "branch": branch,
            "steps": int(best_step),
            "model_state_dict": best_state,
            "trainable_parameters": trainable_names,
            "best_step": int(best_step),
            "best_source_val_pooled_nrmse": float(best_val),
            "history": history,
        },
        output_dir / f"{branch}_best.pt",
    )
    return {
        "branch": branch,
        "steps": int(steps),
        "trainable_parameters": trainable_names,
        "best_step": int(best_step),
        "best_source_val_pooled_nrmse": float(best_val),
        "first_projection_grad_norm": grad_norm_first,
        "history": history,
    }


def _checkpoint_reference(
    checkpoint_path: Path, model: torch.nn.Module, base_state: Mapping[str, torch.Tensor]
) -> None:
    torch.save(
        {
            "branch": "original_mse",
            "steps": 0,
            "model_state_dict": base_state,
            "trainable_parameters": [],
            "source_checkpoint": str(checkpoint_path),
        },
        checkpoint_path.parent.parent / "g3_frozen_d_pilot_original_mse.pt",
    )


def _heldout_reference_path(
    cfg: Mapping[str, Any],
    explicit: Optional[str],
) -> Path:
    if explicit:
        return _resolve_path(explicit)
    dataset = cfg.get("dataset", {})
    data_dir = _resolve_path(dataset["data_dir"])
    test_name = str(dataset.get("test_csv", ""))
    match = re.search(r"(hh\d+)", test_name)
    if match:
        candidate = data_dir / f"single_{match.group(1)}_d30_train.csv"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Cannot infer target offline reference CSV; pass --target-reference-csv"
    )


def _save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, default=str)


def main() -> None:
    args = parse_args()
    if args.d_steps <= 0 or args.g_steps <= 0:
        raise ValueError("d_steps and g_steps must be positive")
    if args.batch_size is not None and args.batch_size <= 0:
        raise ValueError("batch-size must be positive")
    if args.eval_batch_size <= 0:
        raise ValueError("eval-batch-size must be positive")
    if args.d_history_cap is not None and args.d_history_cap <= 0:
        raise ValueError("d-history-cap must be positive or omitted")
    if args.eval_every <= 0:
        raise ValueError("eval-every must be positive")

    config_path = _resolve_path(args.config)
    checkpoint_path = _resolve_path(args.checkpoint)
    cfg = prepare_runtime_paths(load_config(str(config_path)))
    _strict_protocol_guard(cfg)
    if args.batch_size is not None:
        cfg.setdefault("dataset", {})["batch_size"] = int(args.batch_size)
        cfg.setdefault("control", {})["batch_size"] = int(args.batch_size)
    if args.num_workers is not None:
        cfg.setdefault("dataset", {})["num_workers"] = int(args.num_workers)
    device = _resolve_device(args.device, cfg)
    set_random_seed(args.seed)

    output_dir = (
        _resolve_path(args.out_dir)
        if args.out_dir
        else checkpoint_path.parent.parent / "g3_frozen_d_pilot"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    data_module = create_data_module(cfg)
    data_module.setup()
    if not data_module.sensor_vocab:
        raise RuntimeError("data module produced an empty sensor vocabulary")
    vocab_names = [
        name
        for name, _ in sorted(data_module.sensor_vocab.items(), key=lambda item: item[1])
    ]
    configured_names = [str(name) for name in cfg["dataset"]["sensor_vocab_names"]]
    if vocab_names != sorted(configured_names):
        raise RuntimeError(
            "strict vocabulary mismatch: data module order does not match metadata "
            "sensor_vocab_names"
        )
    cfg.setdefault("model", {})["num_sensors"] = len(data_module.sensor_vocab)
    cfg["model"]["semantic_device_names"] = vocab_names

    length_audit = _audit_lengths(
        data_module, args.length_audit_limit, args.allow_context_truncation
    )
    semantic_embeddings = _semantic_table(cfg, data_module.sensor_vocab)
    model = create_model(cfg, device)
    checkpoint_info = _load_predictor_checkpoint(model, checkpoint_path, device)
    base_state = _cpu_state_dict(model)
    projection = _projection_layer(model)

    discriminator_module = importlib.import_module("g3_conditional_discriminator")
    discriminator_class = getattr(
        discriminator_module, "ConditionalSequenceDiscriminator", None
    )
    if discriminator_class is None:
        raise ImportError(
            "g3_conditional_discriminator must export ConditionalSequenceDiscriminator"
        )
    discriminator = discriminator_class(
        semantic_embeddings=semantic_embeddings,
        hidden=128,
        nhead=4,
        num_layers=2,
        ff_dim=256,
        dropout=0.1,
        max_history_tokens=args.d_history_cap,
    ).to(device)

    source_train_csv = _resolve_path(
        Path(cfg["dataset"]["data_dir"]) / str(cfg["dataset"]["train_csv"])
    )
    source_reference = _reference_stats(source_train_csv)
    target_reference_path = _heldout_reference_path(
        cfg, args.target_reference_csv
    )

    original_checkpoint = output_dir / "original_mse.pt"
    light_checkpoint_metadata = _light_checkpoint_metadata(checkpoint_info)
    torch.save(
        {
            "branch": "original_mse",
            "steps": 0,
            "model_state_dict": base_state,
            "trainable_parameters": [],
            "source_checkpoint": str(checkpoint_path),
            "checkpoint_metadata": light_checkpoint_metadata,
        },
        original_checkpoint,
    )

    effective = {
        "config_path": str(config_path),
        "checkpoint_path": str(checkpoint_path),
        "output_dir": str(output_dir),
        "seed": int(args.seed),
        "device": str(device),
        "batch_size": int(cfg["dataset"].get("batch_size", 0)),
        "eval_batch_size": int(args.eval_batch_size),
        "d_steps": int(args.d_steps),
        "g_steps": int(args.g_steps),
        "lambda_adv": float(args.lambda_adv),
        "g_lr": float(args.g_lr),
        "d_lr": float(args.d_lr),
        "d_history_cap": args.d_history_cap,
        "length_audit": length_audit,
        "source_train_reference_csv": str(source_train_csv),
        "target_offline_reference_csv": str(target_reference_path),
        "normalization": {
            "strict_source_stats": True,
            "value_normalization": "global",
            "stats_source": str(source_train_csv),
            "data_module_mean": float(data_module.value_mean),
            "data_module_std": float(data_module.value_std),
        },
        "vocabulary": {
            "source": "dataset.sensor_vocab_names metadata",
            "num_sensors": len(vocab_names),
            "names": vocab_names,
            "semantic_asset": str(
                _resolve_path(cfg["model"]["semantic_device_embedding_path"])
            ),
        },
        "frozen_ranges": {
            "g": [
                "all predictor parameters except "
                "context_tower.timemixer_backbone.timemixer.projection_layer"
            ],
            "g_trainable": [],
            "d": "all discriminator parameters after stage 1",
        },
        "discriminator": {},
        "yaml": cfg,
    }
    effective["discriminator"] = discriminator.get_config() if hasattr(
        discriminator, "get_config"
    ) else {
        "name": discriminator.__class__.__name__,
        "hidden": 128,
        "nhead": 4,
        "num_layers": 2,
        "ff_dim": 256,
        "dropout": 0.1,
        "max_history_tokens": args.d_history_cap,
    }
    _save_json(output_dir / "effective_config.json", effective)

    print(f"device={device}; output={output_dir}", flush=True)
    print(
        "G3 guard: D receives complete C/Q and candidate Y only; "
        "target test is not used until final scoring.",
        flush=True,
    )

    # Original MSE source validation is safe before post-training.  The
    # held-out-house reference CSV and target test are intentionally deferred
    # until every source-validation checkpoint choice is complete.
    original_val_metrics, _ = _evaluate_split(
        model,
        "val",
        data_module,
        device,
        source_reference,
        eval_batch_size=args.eval_batch_size,
    )

    d_summary = _call_with_oom_guard(
        "D training",
        _train_discriminator,
        discriminator=discriminator,
        model=model,
        data_module=data_module,
        device=device,
        steps=args.d_steps,
        lr=args.d_lr,
        seed=args.seed + 1000,
    )
    torch.save(
        {
            "stage": "D_pretrain",
            "state_dict": _cpu_state_dict(discriminator),
            "summary": d_summary,
            "config": effective["discriminator"],
        },
        output_dir / "discriminator_stage1.pt",
    )

    # Materialized once so both G branches consume the identical CPU batch objects
    # in identical order. The D stream has the same seed family but is independent.
    schedule = _materialize_schedule(
        data_module, args.g_steps, seed=args.seed + 2000
    )

    branch_summaries = {}
    branch_summaries["mse_continuation"] = _call_with_oom_guard(
        "MSE continuation training",
        _train_g_branch,
        branch="mse_continuation",
        model=model,
        discriminator=discriminator,
        schedule=schedule,
        data_module=data_module,
        device=device,
        source_reference=source_reference,
        base_state=base_state,
        steps=args.g_steps,
        lr=args.g_lr,
        lambda_adv=0.0,
        eval_every=args.eval_every,
        grad_clip=args.grad_clip,
        eval_batch_size=args.eval_batch_size,
        output_dir=output_dir,
    )
    branch_summaries["g3"] = _call_with_oom_guard(
        "G3 training",
        _train_g_branch,
        branch="g3",
        model=model,
        discriminator=discriminator,
        schedule=schedule,
        data_module=data_module,
        device=device,
        source_reference=source_reference,
        base_state=base_state,
        steps=args.g_steps,
        lr=args.g_lr,
        lambda_adv=args.lambda_adv,
        eval_every=args.eval_every,
        grad_clip=args.grad_clip,
        eval_batch_size=args.eval_batch_size,
        output_dir=output_dir,
    )

    # Final evaluation loads source-val-selected checkpoints. The held-out
    # reference CSV is read only now for offline target denominators; target test
    # is deliberately evaluated only after all source-only choices are done.
    target_reference = _reference_stats(target_reference_path)
    evaluation = {"original_mse": {"val": original_val_metrics}}
    test_row_hashes: dict[str, dict[str, Any]] = {}
    for branch in ("mse_continuation", "g3"):
        checkpoint = torch.load(output_dir / f"{branch}_best.pt", map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        selected_val, _ = _evaluate_split(
            model,
            "val",
            data_module,
            device,
            source_reference,
            eval_batch_size=args.eval_batch_size,
            output_path=output_dir / f"{branch}_val_predictions.csv",
        )
        selected_test, selected_test_outputs = _evaluate_split(
            model,
            "test",
            data_module,
            device,
            target_reference,
            eval_batch_size=args.eval_batch_size,
            output_path=output_dir / f"{branch}_test_predictions.csv",
        )
        test_row_hashes[branch] = _prediction_row_order_hash(
            selected_test_outputs, data_module
        )
        selected_test["test_row_order_hash"] = test_row_hashes[branch]
        evaluation[branch] = {"val": selected_val, "test": selected_test}

    # Original raw prediction CSVs are written last but still represent the
    # untouched loaded checkpoint.
    model.load_state_dict(base_state, strict=True)
    original_val_final, _ = _evaluate_split(
        model,
        "val",
        data_module,
        device,
        source_reference,
        eval_batch_size=args.eval_batch_size,
        output_path=output_dir / "original_mse_val_predictions.csv",
    )
    original_test_metrics, original_test_outputs = _evaluate_split(
        model,
        "test",
        data_module,
        device,
        target_reference,
        eval_batch_size=args.eval_batch_size,
        output_path=output_dir / "original_mse_test_predictions.csv",
    )
    test_row_hashes["original_mse"] = _prediction_row_order_hash(
        original_test_outputs, data_module
    )
    original_test_metrics["test_row_order_hash"] = test_row_hashes["original_mse"]
    evaluation["original_mse"]["val"] = original_val_final
    evaluation["original_mse"]["test"] = original_test_metrics
    hash_values = {item["sha256"] for item in test_row_hashes.values()}
    if len(hash_values) != 1:
        raise RuntimeError(
            "three-arm target test query order mismatch: "
            + json.dumps(test_row_hashes, sort_keys=True)
        )
    test_row_order_hash = {
        "assert_equal": True,
        "arms": test_row_hashes,
        "sha256": next(iter(hash_values)),
        "rows": next(iter(test_row_hashes.values()))["rows"],
        "columns": ["anchor_time", "query_time", "device_name", "label"],
    }

    effective["frozen_ranges"]["g_trainable"] = [
        "context_tower.timemixer_backbone.timemixer.projection_layer.weight",
        "context_tower.timemixer_backbone.timemixer.projection_layer.bias",
    ]
    effective["projection_layer"] = {
        "path": "context_tower.timemixer_backbone.timemixer.projection_layer",
        "parameters": int(sum(parameter.numel() for parameter in projection.parameters())),
    }
    effective["test_row_order_hash"] = test_row_order_hash
    effective["training"] = {
        "discriminator": d_summary,
        "branches": branch_summaries,
        "batch_schedule": {
            "seed": int(args.seed + 2000),
            "steps": int(len(schedule)),
            "shared_between": ["mse_continuation", "g3"],
        },
    }
    _save_json(output_dir / "effective_config.json", effective)
    _save_json(
        output_dir / "results.json",
        {
            "protocol": "G3 frozen D pilot",
            "target_test_scored_after_source_val_selection": True,
            "original_mse": evaluation["original_mse"],
            "mse_continuation": evaluation["mse_continuation"],
            "g3": evaluation["g3"],
            "test_row_order_hash": test_row_order_hash,
            "training": effective["training"],
        },
    )
    print(f"saved results: {output_dir / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
