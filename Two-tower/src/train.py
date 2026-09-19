"""
Dual-Tower Cross-Attention 模型训练脚本
"""

import os
import sys
import time
import json
import csv
import math
import random
import argparse
import datetime
import numpy as np
import torch
import yaml
from pathlib import Path

# 添加 src 路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from casas import (
    CasasDataConfig,
    CasasDataModule,
    QueryConfig,
    apply_task_config,
    DualTowerModel,
    DualTowerConfig,
    TSLibAdapterConfig,
    TSLibForecastAdapter,
    MultiTaskLoss,
    LossConfig,
)
from prediction_comparison import save_prediction_artifacts


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(config_path: str) -> dict:
    """加载 YAML 配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def parse_args():
    parser = argparse.ArgumentParser(description="Train Dual-Tower model")
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "config_dual_tower.yml"),
        help="YAML 配置文件路径",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="可选：覆盖配置中的输出目录",
    )
    parser.add_argument(
        "--context-pretrained-ckpt",
        type=str,
        default=None,
        help="可选：加载预训练 context tower checkpoint",
    )
    parser.add_argument(
        "--freeze-context",
        action="store_true",
        help="冻结 context tower，仅训练 query/interaction/head",
    )
    parser.add_argument(
        "--init-checkpoint",
        type=str,
        default=None,
        help="可选：加载完整模型 checkpoint 作为训练初始化（用于 fine-tune）",
    )
    return parser.parse_args()


def resolve_project_path(path_value: str | None) -> str | None:
    if path_value is None:
        return None
    path = Path(path_value)
    if path.is_absolute():
        return str(path)
    return str((PROJECT_ROOT / path).resolve())


def prepare_runtime_paths(cfg: dict) -> dict:
    runtime_cfg = cfg.copy()
    dataset_cfg = dict(runtime_cfg.get("dataset", {}))
    if "data_dir" in dataset_cfg:
        dataset_cfg["data_dir"] = resolve_project_path(dataset_cfg["data_dir"])
    runtime_cfg["dataset"] = dataset_cfg

    checkpoint_cfg = dict(runtime_cfg.get("checkpoint", {}))
    if "dir" in checkpoint_cfg:
        checkpoint_cfg["dir"] = resolve_project_path(checkpoint_cfg["dir"])
    runtime_cfg["checkpoint"] = checkpoint_cfg
    return runtime_cfg


def set_random_seed(seed: int) -> None:
    """设置随机种子，保证单 seed 消融可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def acquire_run_lock(output_dir: Path, config_path: str) -> tuple[Path | None, bool]:
    """Acquire a per-run lock; return (lock_path, should_run)."""
    summary_path = output_dir / "training_summary.json"
    if summary_path.exists():
        print(f"Run already completed, skip: {summary_path}")
        return None, False

    output_dir.mkdir(parents=True, exist_ok=True)
    lock_path = output_dir / ".train.lock"
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            lock_pid = None
            try:
                for line in lock_path.read_text(encoding="utf-8").splitlines():
                    if line.startswith("pid="):
                        lock_pid = int(line.split("=", 1)[1])
                        break
            except Exception:
                lock_pid = None

            if lock_pid is not None and _pid_is_alive(lock_pid):
                print(f"Run locked by active pid {lock_pid}, skip: {output_dir}")
                return None, False

            try:
                lock_path.unlink()
            except FileNotFoundError:
                pass
            continue

        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(f"pid={os.getpid()}\n")
            fh.write(f"config={config_path}\n")
            fh.write(f"started_at={datetime.datetime.now().isoformat()}\n")
        return lock_path, True


def create_query_config(cfg: dict) -> QueryConfig:
    """从配置创建 QueryConfig"""
    qc = cfg.get('query_config', {})
    query_cfg = QueryConfig(
        history_window_sec=qc.get('history_window_sec', 3600),
        context_max_len=qc.get('context_max_len', 256),
        query_max_len=qc.get('query_max_len', 32),
        query_mode=qc.get('query_mode', 'random'),
        count_delta=qc.get('count_delta', 300),
        query_span_sec=qc.get('query_span_sec', None),
        min_queries=qc.get('min_queries', 1),
        anchor_interval_sec=qc.get('anchor_interval_sec', None),
        context_sensors=qc.get('context_sensors', None),
        query_sensors=qc.get('query_sensors', None),
        context_per_device_cap=qc.get('context_per_device_cap', None),
        context_per_device_cap_overrides=qc.get('context_per_device_cap_overrides', None),
        query_per_device_cap=qc.get('query_per_device_cap', None),
        per_device_event_order=qc.get('per_device_event_order', 'time'),
        group_key=qc.get('group_key', None),
        anchor_context_sensors=qc.get('anchor_context_sensors', None),
    )
    return apply_task_config(cfg, query_cfg)


def create_data_module(cfg: dict) -> CasasDataModule:
    """创建数据模块"""
    data_cfg = cfg.get('dataset', {})
    query_cfg = create_query_config(cfg)
    dataset_mode = data_cfg.get('dataset_mode', 'event_query')
    task_cfg = cfg.get('single_device_task', {})

    # 使用不同的变量名避免与类名冲突
    CasasDataConfig_obj = CasasDataConfig(
        data_dir=data_cfg.get('data_dir', 'data'),
        train_csv=data_cfg.get('train_csv', 'train.csv'),
        val_csv=data_cfg.get('val_csv', 'val.csv'),
        test_csv=data_cfg.get('test_csv', 'test.csv'),
        joint_house_mode=str(data_cfg.get('joint_house_mode', 'none')),
        house_csvs=data_cfg.get('house_csvs', None),
        batch_size=data_cfg.get('batch_size', 8),
        num_workers=data_cfg.get('num_workers', 1),
        pin_memory=data_cfg.get('pin_memory', True),
        dataset_mode=dataset_mode,
        dataset_kwargs=task_cfg,
        normalize_values=bool(data_cfg.get('normalize_values', False)),
        value_normalization=str(data_cfg.get('value_normalization', 'global')),
        pad_context_to_max=bool(data_cfg.get('pad_context_to_max', False)),
    )

    return CasasDataModule(CasasDataConfig_obj, query_cfg)


def create_model(cfg: dict, device: torch.device) -> torch.nn.Module:
    """创建模型"""
    model_cfg = cfg.get('model', {})

    if str(model_cfg.get('family', '')).lower() == 'tslib':
        adapter_cfg = TSLibAdapterConfig(
            model_name=model_cfg.get('tslib_model', model_cfg.get('name', 'DLinear')),
            tslib_root=resolve_project_path(model_cfg.get('tslib_root')) or '',
            seq_len=int(model_cfg.get('seq_len', model_cfg.get('context_max_len', 32))),
            pred_len=int(model_cfg.get('pred_len', 4)),
            enc_in=int(model_cfg.get('enc_in', 1)),
            d_model=int(model_cfg.get('d_model', 64)),
            d_ff=int(model_cfg.get('d_ff', 128)),
            e_layers=int(model_cfg.get('e_layers', 2)),
            n_heads=int(model_cfg.get('n_heads', model_cfg.get('attention_heads', 4))),
            dropout=float(model_cfg.get('dropout', 0.1)),
            moving_avg=int(model_cfg.get('moving_avg', 25)),
            top_k=int(model_cfg.get('top_k', 3)),
            num_kernels=int(model_cfg.get('num_kernels', 6)),
            factor=int(model_cfg.get('factor', 3)),
            activation=str(model_cfg.get('activation', 'gelu')),
            embed=str(model_cfg.get('embed', 'fixed')),
            freq=str(model_cfg.get('freq', 'h')),
            channel_independence=bool(model_cfg.get('channel_independence', True)),
            down_sampling_layers=int(model_cfg.get('down_sampling_layers', 3)),
            down_sampling_window=int(model_cfg.get('down_sampling_window', 2)),
            down_sampling_method=str(model_cfg.get('down_sampling_method', 'avg')),
            decomp_method=str(model_cfg.get('decomp_method', 'moving_avg')),
            use_norm=int(model_cfg.get('use_norm', 1)),
            patch_len=int(model_cfg.get('patch_len', 8)),
            patch_stride=int(model_cfg.get('patch_stride', 4)),
            dlinear_individual=bool(model_cfg.get('dlinear_individual', False)),
            context_padding_mode=str(model_cfg.get('context_padding_mode', 'reject')),
        )
        return TSLibForecastAdapter(adapter_cfg).to(device)

    dual_cfg = DualTowerConfig(
        num_sensors=model_cfg.get('num_sensors', 16),
        d_model=model_cfg.get('d_model', 64),
        pred_len=model_cfg.get('pred_len', 96),
        dropout=model_cfg.get('dropout', 0.15),
        attention_heads=model_cfg.get('attention_heads', 4),
        context_layers=model_cfg.get('context_layers', 2),
        context_max_len=model_cfg.get('context_max_len', 256),
        down_sampling_window=model_cfg.get('down_sampling_window', 2),
        down_sampling_layers=model_cfg.get('down_sampling_layers', 3),
        moving_avg=model_cfg.get('moving_avg', 25),
        channel_independence=model_cfg.get('channel_independence', True),
        rff_dim=model_cfg.get('rff_dim', 16),
        rff_scale=model_cfg.get('rff_scale', 0.01),
        query_mlp_layers=model_cfg.get('query_mlp_layers', 2),
        query_mlp_hidden=model_cfg.get('query_mlp_hidden', 64),
        context_backbone=model_cfg.get('context_backbone', 'legacy'),
        timemixer_pred_len=model_cfg.get('timemixer_pred_len', 0),
        tfmixer_num_freqs=int(model_cfg.get('tfmixer_num_freqs', 32)),
        tfmixer_npatch=int(model_cfg.get('tfmixer_npatch', 24)),
        tfmixer_num_queries=int(model_cfg.get('tfmixer_num_queries', 8)),
        tfmixer_layers=int(model_cfg.get('tfmixer_layers', 2)),
        tfmixer_time_scale_sec=float(model_cfg.get('tfmixer_time_scale_sec', 21600.0)),
        tfmixer_ff_mult=int(model_cfg.get('tfmixer_ff_mult', 2)),
        mtan_num_ref_points=int(model_cfg.get('mtan_num_ref_points', 32)),
        mtan_time_scale_sec=float(model_cfg.get('mtan_time_scale_sec', 21600.0)),
        mtan_layers=int(model_cfg.get('mtan_layers', 2)),
        mtan_ff_mult=int(model_cfg.get('mtan_ff_mult', 2)),
        enable_seq_mixing=model_cfg.get('enable_seq_mixing', False),
        seq_mixing_layers=model_cfg.get('seq_mixing_layers', 3),
        use_role_embedding=model_cfg.get('use_role_embedding', True),
        query_tower_mode=model_cfg.get('query_tower_mode', 'auto'),
        query_backbone=model_cfg.get('query_backbone', 'mlp'),
        query_input_mode=model_cfg.get('query_input_mode', 'explicit_future'),
        interaction_mode=model_cfg.get('interaction_mode', 'cross_attention'),
        prediction_mode=model_cfg.get('prediction_mode', 'interaction_head'),
        context_head_input=model_cfg.get('context_head_input', 'context_hidden'),
        head_mode=model_cfg.get('head_mode', 'linear'),
        context_pretrained_ckpt=model_cfg.get('context_pretrained_ckpt', ''),
        freeze_context=bool(model_cfg.get('freeze_context', False)),
        tm_decoder_denorm=bool(model_cfg.get('tm_decoder_denorm', False)),
        timemixer_decoder_scales=model_cfg.get('timemixer_decoder_scales'),
        timemixer_decoder_projection_order=model_cfg.get('timemixer_decoder_projection_order'),
        dual_tower_output_denorm=model_cfg.get('dual_tower_output_denorm', False),
        query_decoder_mode=model_cfg.get('query_decoder_mode', 'bias'),
        query_decoder_delta_scale=float(model_cfg.get('query_decoder_delta_scale', 1.0)),
        metadata_attn_use_value=bool(model_cfg.get('metadata_attn_use_value', False)),
        metadata_attn_concat_query=bool(model_cfg.get('metadata_attn_concat_query', False)),
        metadata_attn_direct_score=bool(model_cfg.get('metadata_attn_direct_score', False)),
        ca_select_init_bias=float(model_cfg.get('ca_select_init_bias', 0.0)),
        ca_select_modulation_alpha=float(model_cfg.get('ca_select_modulation_alpha', 0.1)),
        slot_num=int(model_cfg.get('slot_num', 16)),
        slot_self_attention=bool(model_cfg.get('slot_self_attention', True)),
        slot_query_condition=bool(model_cfg.get('slot_query_condition', True)),
        slot_short_window_sec=float(model_cfg.get('slot_short_window_sec', 3600.0)),
        slot_mid_window_sec=float(model_cfg.get('slot_mid_window_sec', 21600.0)),
        slot_gate_init_bias=float(model_cfg.get('slot_gate_init_bias', -2.0)),
        semantic_slot_sensor_groups=model_cfg.get('semantic_slot_sensor_groups'),
        semantic_slot_time_bins_sec=model_cfg.get('semantic_slot_time_bins_sec'),
        device=device.type,
    )

    return DualTowerModel(dual_cfg).to(device)


def create_scheduler(optimizer, scheduler_cfg: dict):
    """创建学习率调度器；默认保持历史 StepLR 行为。"""
    name = str(scheduler_cfg.get('name', 'StepLR')).lower()
    if name in {'none', 'null', 'off'}:
        return None
    if name == 'steplr':
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=scheduler_cfg.get('step_size', 10),
            gamma=scheduler_cfg.get('gamma', 0.1)
        )
    raise ValueError(f"Unsupported scheduler: {scheduler_cfg.get('name')}")


def apply_epoch_warmup(optimizer, base_lrs: list[float], epoch: int, scheduler_cfg: dict) -> bool:
    """在 epoch 开始前做线性 warmup；返回当前 epoch 是否处于 warmup。"""
    warmup_epochs = int(scheduler_cfg.get('warmup_epochs', 0) or 0)
    if warmup_epochs <= 0 or epoch > warmup_epochs:
        return False

    start_factor = float(scheduler_cfg.get('warmup_start_factor', 0.1))
    start_factor = min(max(start_factor, 0.0), 1.0)
    progress = epoch / max(warmup_epochs, 1)
    factor = start_factor + (1.0 - start_factor) * progress
    for group, base_lr in zip(optimizer.param_groups, base_lrs):
        group['lr'] = base_lr * factor
    return True


def train_one_epoch(
    model,
    dataloader,
    optimizer,
    criterion,
    device,
    epoch: int,
    max_batches: int | None = None,
):
    """训练一个 epoch"""
    model.train()
    total_loss = 0.0
    num_batches = 0
    total_squared_error = 0.0
    total_valid_values = 0
    start_time = time.time()

    for batch_idx, batch in enumerate(dataloader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        # 移动到设备
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(device)

        # 前向传播
        outputs = model(batch)
        prediction = outputs['prediction']  # [B, N, 1]
        target_reg = batch.get('target_reg')  # [B, N, 1]
        mask_reg = batch.get('mask_reg')

        # 计算损失 - 使用字典格式
        if target_reg is not None:
            preds = {"reg": prediction}
            targets = {"target_reg": target_reg}
            masks = {"mask_reg": mask_reg} if mask_reg is not None else {}
            loss, loss_items = criterion(preds, targets, masks)
        else:
            continue

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

        diff = prediction - target_reg
        if mask_reg is not None:
            diff = diff.masked_select(mask_reg.unsqueeze(-1))
        else:
            diff = diff.reshape(-1)

        if diff.numel() > 0:
            total_squared_error += diff.pow(2).sum().item()
            total_valid_values += diff.numel()

        # 打印进度
        if (batch_idx + 1) % 10 == 0:
            elapsed = time.time() - start_time
            eta = elapsed / (batch_idx + 1) * (len(dataloader) - batch_idx - 1)
            print(f"  Epoch {epoch} | Batch {batch_idx+1}/{len(dataloader)} | "
                  f"Loss: {loss.item():.4f} | ETA: {datetime.timedelta(seconds=int(eta))}")

    avg_loss = total_loss / max(num_batches, 1)
    train_rmse = math.sqrt(total_squared_error / total_valid_values) if total_valid_values > 0 else float("nan")
    return {
        "loss": avg_loss,
        "rmse": train_rmse,
    }


def evaluate(model, dataloader, criterion, device, max_batches: int | None = None):
    """评估模型"""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    total_squared_error = 0.0
    total_valid_values = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device)

            outputs = model(batch)
            prediction = outputs['prediction']
            target_reg = batch.get('target_reg')
            mask_reg = batch.get('mask_reg')

            if target_reg is not None:
                preds = {"reg": prediction}
                targets = {"target_reg": target_reg}
                masks = {"mask_reg": mask_reg} if mask_reg is not None else {}
                loss, loss_items = criterion(preds, targets, masks)
                total_loss += loss.item()
                num_batches += 1

                diff = prediction - target_reg
                if mask_reg is not None:
                    diff = diff.masked_select(mask_reg.unsqueeze(-1))
                else:
                    diff = diff.reshape(-1)

                if diff.numel() > 0:
                    total_squared_error += diff.pow(2).sum().item()
                    total_valid_values += diff.numel()

    avg_loss = total_loss / max(num_batches, 1)
    val_rmse = math.sqrt(total_squared_error / total_valid_values) if total_valid_values > 0 else float("nan")
    return {
        "loss": avg_loss,
        "rmse": val_rmse,
    }


def collect_split_predictions(model, dataloader, device, max_batches: int | None = None):
    """收集数据集上的预测值、真实标签与 query 元数据（仅保留有效 mask）。"""
    model.eval()
    predictions = []
    labels = []
    query_times = []
    device_ids = []
    horizons = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device)

            outputs = model(batch)
            prediction = outputs['prediction']
            target_reg = batch.get('target_reg')
            mask_reg = batch.get('mask_reg')

            if target_reg is None:
                continue

            if mask_reg is not None:
                valid_mask = mask_reg
                prediction = prediction.masked_select(valid_mask.unsqueeze(-1))
                target_reg = target_reg.masked_select(valid_mask.unsqueeze(-1))
            else:
                valid_mask = torch.ones(target_reg.shape[:2], dtype=torch.bool, device=target_reg.device)
                prediction = prediction.reshape(-1)
                target_reg = target_reg.reshape(-1)

            if prediction.numel() > 0:
                predictions.append(prediction.detach().cpu())
                labels.append(target_reg.detach().cpu())
                if "query_time" in batch:
                    query_time = batch["query_time"].masked_select(valid_mask)
                    query_times.append(query_time.detach().cpu())
                if "query_sensor" in batch:
                    query_sensor = batch["query_sensor"].masked_select(valid_mask)
                    device_ids.append(query_sensor.detach().cpu())
                if "query_time" in batch and "anchor_time" in batch:
                    horizon = batch["query_time"] - batch["anchor_time"].unsqueeze(1)
                    horizons.append(horizon.masked_select(valid_mask).detach().cpu())

    if not predictions:
        return [], [], {}

    metadata = {}
    if query_times:
        metadata["query_times"] = torch.cat(query_times).tolist()
    if device_ids:
        metadata["device_ids"] = torch.cat(device_ids).tolist()
    if horizons:
        metadata["horizons"] = torch.cat(horizons).tolist()

    return torch.cat(predictions).tolist(), torch.cat(labels).tolist(), metadata


def save_best_model_split_artifacts(
    model,
    dataloader,
    device,
    checkpoint_path: Path,
    output_dir: Path,
    data_module: CasasDataModule,
    prefix: str,
    title: str,
    max_batches: int | None = None,
):
    """加载 best model，在指定数据集上生成预测对比图与 CSV。"""
    if not checkpoint_path.exists():
        return None

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    predictions, labels, metadata = collect_split_predictions(
        model, dataloader, device, max_batches=max_batches
    )
    if not predictions:
        return None

    sensor_indices = metadata.get('device_ids')
    normalized_predictions = np.asarray(predictions, dtype=np.float32)
    normalized_labels = np.asarray(labels, dtype=np.float32)
    predictions = data_module.inverse_transform_values(
        normalized_predictions, sensor_indices
    ).tolist()
    labels = data_module.inverse_transform_values(
        normalized_labels, sensor_indices
    ).tolist()
    device_names = None
    if data_module.sensor_vocab:
        device_names = {idx: name for name, idx in data_module.sensor_vocab.items()}

    artifact = save_prediction_artifacts(
        predictions=predictions,
        labels=labels,
        output_dir=output_dir,
        prefix=prefix,
        title=title,
        query_times=metadata.get("query_times"),
        device_ids=metadata.get("device_ids"),
        horizons=metadata.get("horizons"),
        device_names=device_names,
    )

    if artifact is not None:
        normalized_diff = normalized_predictions - normalized_labels
        artifact['normalized_metrics'] = {
            'rmse': float(np.sqrt(np.mean(normalized_diff ** 2))),
            'mae': float(np.mean(np.abs(normalized_diff))),
            'num_points': int(normalized_diff.size),
        }

    if artifact is not None and sensor_indices:
        import numpy as _np
        preds_arr = _np.asarray(predictions, dtype=_np.float32)
        labels_arr = _np.asarray(labels, dtype=_np.float32)
        sids = _np.asarray(sensor_indices, dtype=_np.int64)
        per_target = {}
        for sidx in _np.unique(sids):
            m = sids == sidx
            if not m.any():
                continue
            diff = preds_arr[m] - labels_arr[m]
            name = device_names.get(int(sidx), str(int(sidx))) if device_names else str(int(sidx))
            per_target[name] = {
                'rmse': float(_np.sqrt(_np.mean(diff ** 2))),
                'mae': float(_np.mean(_np.abs(diff))),
                'num_points': int(m.sum()),
            }
        artifact['per_target_metrics'] = per_target

    return artifact


def main():
    args = parse_args()
    config_path = resolve_project_path(args.config)
    cfg = prepare_runtime_paths(load_config(config_path))
    if args.context_pretrained_ckpt:
        cfg.setdefault('model', {})['context_pretrained_ckpt'] = resolve_project_path(args.context_pretrained_ckpt)
    if args.freeze_context:
        cfg.setdefault('model', {})['freeze_context'] = True
    control_cfg = cfg.get('control', {})
    model_cfg_runtime = cfg.get('model', {})
    model_family = str(model_cfg_runtime.get('family', 'dual_tower')).lower()
    if model_family == 'tslib':
        upstream_name = str(model_cfg_runtime.get('tslib_model', model_cfg_runtime.get('name', 'DLinear')))
        model_label = f"tslib_{upstream_name.lower()}"
        model_display_name = f"TSLib/{upstream_name}"
    else:
        model_label = 'dual_tower'
        model_display_name = 'dual_tower_cross_attention'
    seed = int(control_cfg.get('seed', 0))
    set_random_seed(seed)

    # Acquire the optional run lock before expensive dataset/model setup.
    checkpoint_cfg = cfg.get('checkpoint', {})
    output_dir_value = args.output_dir or checkpoint_cfg.get('dir') or str(PROJECT_ROOT / 'output' / 'dual_tower')
    output_dir = Path(resolve_project_path(output_dir_value))
    output_dir.mkdir(parents=True, exist_ok=True)
    run_lock_path = None
    if bool(control_cfg.get('run_lock', False)):
        run_lock_path, should_run = acquire_run_lock(output_dir, config_path)
        if not should_run:
            return

    print("=" * 60)
    print("Forecasting 模型训练")
    print("=" * 60)
    print(f"配置: {config_path}")
    print(f"模型: {model_display_name}")
    print(f"随机种子: {seed}")
    print(f"预测长度: {cfg['model']['pred_len']}")
    print(f"历史长度上限: {cfg['model']['context_max_len']}")
    print(f"数据模式: {cfg.get('dataset', {}).get('dataset_mode', 'event_query')}")
    print(f"Context backbone: {model_cfg_runtime.get('context_backbone', 'legacy')}")
    print(f"TimeMixer pred_len: {model_cfg_runtime.get('timemixer_pred_len', 0)}")
    print(f"Prediction mode: {model_cfg_runtime.get('prediction_mode', 'interaction_head')}")
    print(f"Query input mode: {model_cfg_runtime.get('query_input_mode', 'explicit_future')}")
    print(f"Query decoder mode: {model_cfg_runtime.get('query_decoder_mode', 'bias')}")
    print(f"Head mode: {model_cfg_runtime.get('head_mode', 'linear')}")
    print()

    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 创建数据模块
    print("\n加载数据集...")
    data_module = create_data_module(cfg)
    data_module.setup()

    train_loader = data_module.train_dataloader()
    val_loader = data_module.val_dataloader()
    test_loader = data_module.test_dataloader()

    print(f"训练集: {len(data_module.train_dataset)} 样本")
    print(f"验证集: {len(data_module.val_dataset)} 样本")
    print(f"测试集: {len(data_module.test_dataset)} 样本")
    if data_module.cfg.normalize_values:
        print(f"数值标准化: enabled (mean={data_module.value_mean:.6f}, std={data_module.value_std:.6f})")
    if data_module.sensor_vocab is not None:
        cfg.setdefault('model', {})['num_sensors'] = len(data_module.sensor_vocab)
        print(f"传感器数量: {len(data_module.sensor_vocab)}")

    # 创建模型
    print("\n创建模型...")
    model = create_model(cfg, device)
    if args.init_checkpoint:
        init_checkpoint = resolve_project_path(args.init_checkpoint)
        print(f"加载完整模型初始化: {init_checkpoint}")
        state = torch.load(init_checkpoint, map_location=device)
        model_state = state.get('model_state_dict', state) if isinstance(state, dict) else state
        missing, unexpected = model.load_state_dict(model_state, strict=False)
        print(f"  初始化完成: missing={len(missing)}, unexpected={len(unexpected)}")

    # 统计参数数量
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    adapter_settings = model.settings() if hasattr(model, 'settings') else None
    print(f"参数数量: {num_params:,}")

    # 优化器
    optimizer_cfg = cfg.get('optimizer', {})
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=optimizer_cfg.get('lr', 0.001),
        weight_decay=optimizer_cfg.get('weight_decay', 0.0)
    )
    base_lrs = [group['lr'] for group in optimizer.param_groups]

    # 调度器
    scheduler_cfg = cfg.get('scheduler', {})
    scheduler = create_scheduler(optimizer, scheduler_cfg)

    # 损失函数
    loss_cfg = cfg.get('loss', {})
    criterion = MultiTaskLoss(LossConfig(
        binary_weight=loss_cfg.get('binary_weight', 0.0),
        count_weight=loss_cfg.get('count_weight', 0.0),
        tte_weight=loss_cfg.get('tte_weight', 0.0),
        reg_weight=loss_cfg.get('reg_weight', 1.0),
        regression_loss=loss_cfg.get('regression_loss', 'mae'),
        use_uncertainty=loss_cfg.get('use_uncertainty', False),
    ))

    # 训练
    train_cfg = cfg.get('train', {})
    epochs = train_cfg.get('epochs', 50)
    early_stop = train_cfg.get('early_stop', False)
    patience = train_cfg.get('patience', 5)

    best_val_loss = float('inf')
    best_val_rmse = float('inf')
    best_val_loss_epoch = None
    best_epoch = None
    patience_counter = 0  # Early stopping 计数器

    # 输出目录与可选 run lock 已在训练前创建。

    # 训练历史 (CSV格式)
    history_csv_path = output_dir / "training_history.csv"
    history_csv_file = open(history_csv_path, 'w', newline='')
    history_csv_writer = csv.writer(history_csv_file)
    history_csv_writer.writerow(['epoch', 'train_loss', 'train_rmse', 'val_loss', 'val_rmse', 'lr', 'epoch_time_sec', 'total_time_sec'])

    # 训练历史 (JSON格式，用于程序读取)
    history_json_path = output_dir / "training_history.json"
    training_history = {
        'config': {
            'model': model_label,
            'model_family': model_family,
            'adapter_settings': adapter_settings,
            'epochs': epochs,
            'seed': seed,
            'd_model': model_cfg_runtime.get('d_model', 64),
            'pred_len': model_cfg_runtime.get('pred_len', 288),
            'num_sensors': model_cfg_runtime.get('num_sensors', 16),
            'context_backbone': model_cfg_runtime.get('context_backbone', 'legacy'),
            'timemixer_pred_len': model_cfg_runtime.get('timemixer_pred_len', 0),
            'prediction_mode': model_cfg_runtime.get('prediction_mode', 'interaction_head'),
            'query_input_mode': model_cfg_runtime.get('query_input_mode', 'explicit_future'),
            'interaction_mode': model_cfg_runtime.get('interaction_mode', 'cross_attention'),
            'head_mode': model_cfg_runtime.get('head_mode', 'linear'),
            'query_decoder_mode': model_cfg_runtime.get('query_decoder_mode', 'bias'),
            'query_decoder_delta_scale': float(model_cfg_runtime.get('query_decoder_delta_scale', 1.0)),
            'lr': optimizer_cfg.get('lr', 0.001),
            'scheduler': scheduler_cfg.get('name', 'StepLR'),
            'warmup_epochs': int(scheduler_cfg.get('warmup_epochs', 0) or 0),
            'warmup_start_factor': float(scheduler_cfg.get('warmup_start_factor', 0.1)),
            'batch_size': cfg.get('dataset', {}).get('batch_size', 64),
            'validation_metric': 'RMSE',
            'normalize_values': data_module.cfg.normalize_values,
            'value_mean': data_module.value_mean,
            'value_std': data_module.value_std,
            'start_time': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        },
        'epochs': []
    }

    # 模型配置
    model_config_path = output_dir / "model_config.json"
    with open(model_config_path, 'w') as f:
        json.dump({
            'seed': seed,
            'model': model_label,
            'model_family': model_family,
            'adapter_settings': adapter_settings,
            'd_model': model_cfg_runtime.get('d_model', 64),
            'num_sensors': model_cfg_runtime.get('num_sensors', 16),
            'pred_len': model_cfg_runtime.get('pred_len', 288),
            'context_layers': model_cfg_runtime.get('context_layers', 2),
            'rff_dim': model_cfg_runtime.get('rff_dim', 16),
            'context_backbone': model_cfg_runtime.get('context_backbone', 'legacy'),
            'timemixer_pred_len': model_cfg_runtime.get('timemixer_pred_len', 0),
            'prediction_mode': model_cfg_runtime.get('prediction_mode', 'interaction_head'),
            'query_input_mode': model_cfg_runtime.get('query_input_mode', 'explicit_future'),
            'interaction_mode': model_cfg_runtime.get('interaction_mode', 'cross_attention'),
            'head_mode': model_cfg_runtime.get('head_mode', 'linear'),
            'query_decoder_mode': model_cfg_runtime.get('query_decoder_mode', 'bias'),
            'query_decoder_delta_scale': float(model_cfg_runtime.get('query_decoder_delta_scale', 1.0)),
            'total_params': num_params,
            'scheduler': scheduler_cfg.get('name', 'StepLR'),
            'warmup_epochs': int(scheduler_cfg.get('warmup_epochs', 0) or 0),
            'warmup_start_factor': float(scheduler_cfg.get('warmup_start_factor', 0.1)),
            'normalize_values': data_module.cfg.normalize_values,
            'value_mean': data_module.value_mean,
            'value_std': data_module.value_std,
        }, f, indent=2)

    print("\n" + "=" * 60)
    print("开始训练...")
    print(f"输出目录: {output_dir}")
    print("=" * 60)

    total_start_time = time.time()

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        in_warmup = apply_epoch_warmup(optimizer, base_lrs, epoch, scheduler_cfg)

        # 训练
        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            epoch,
            max_batches=cfg.get("train", {}).get("max_train_batches"),
        )
        train_loss = train_metrics['loss']
        train_rmse = train_metrics['rmse']

        # 验证
        val_metrics = evaluate(
            model,
            val_loader,
            criterion,
            device,
            max_batches=cfg.get("train", {}).get("max_val_batches"),
        )
        val_loss = val_metrics['loss']
        val_rmse = val_metrics['rmse']

        # 获取当前学习率
        current_lr = optimizer.param_groups[0]['lr']

        # 更新学习率；warmup 期间暂不推进主 scheduler，避免过早 decay。
        if scheduler is not None and not in_warmup:
            scheduler.step()

        epoch_time = time.time() - epoch_start
        total_time = time.time() - total_start_time

        epoch_data = {
            'epoch': epoch,
            'train_loss': train_loss,
            'train_rmse': train_rmse,
            'val_loss': val_loss,
            'val_rmse': val_rmse,
            'lr': current_lr,
            'epoch_time_sec': round(epoch_time, 2),
            'total_time_sec': round(total_time, 2),
        }
        training_history['epochs'].append(epoch_data)

        # 保存 CSV
        history_csv_writer.writerow([
            epoch,
            f"{train_loss:.6f}",
            f"{train_rmse:.6f}",
            f"{val_loss:.6f}",
            f"{val_rmse:.6f}",
            f"{current_lr:.8f}",
            f"{epoch_time:.2f}",
            f"{total_time:.2f}"
        ])
        history_csv_file.flush()

        # 保存 JSON (每个 epoch 更新)
        with open(history_json_path, 'w') as f:
            json.dump(training_history, f, indent=2)

        print(f"\nEpoch {epoch}/{epochs} | "
              f"Train Loss: {train_loss:.4f} | Train RMSE: {train_rmse:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val RMSE: {val_rmse:.4f} | "
              f"Time: {epoch_time:.1f}s | Total: {datetime.timedelta(seconds=int(total_time))}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_loss_epoch = epoch

        # 保存最佳模型（按验证 RMSE）
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_epoch = epoch
            patience_counter = 0  # 重置计数器
            checkpoint_dir = output_dir / 'checkpoints'
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            checkpoint_path = checkpoint_dir / 'best_model.pt'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_rmse': val_rmse,
                'train_loss': train_loss,
                'train_rmse': train_rmse,
            }, checkpoint_path)
            print(f"  → 保存最佳模型: {checkpoint_path}")
        else:
            patience_counter += 1
            print(f"  → 验证 RMSE 未改善: {patience_counter}/{patience}")
            if early_stop and patience_counter >= patience:
                print(f"\n⚠️  Early Stopping! 验证 RMSE 连续 {patience} 个 epoch 未改善")
                break

    # 训练完成，生成摘要报告
    history_csv_file.close()

    best_model_path = output_dir / 'checkpoints' / 'best_model.pt'
    val_prediction_artifacts = save_best_model_split_artifacts(
        model=model,
        dataloader=val_loader,
        device=device,
        checkpoint_path=best_model_path,
        output_dir=output_dir,
        data_module=data_module,
        prefix="best_model_val",
        title=f"{model_display_name} Best Model on Validation",
        max_batches=cfg.get("train", {}).get("max_artifact_batches"),
    )
    test_prediction_artifacts = save_best_model_split_artifacts(
        model=model,
        dataloader=test_loader,
        device=device,
        checkpoint_path=best_model_path,
        output_dir=output_dir,
        data_module=data_module,
        prefix="best_model_test",
        title=f"{model_display_name} Best Model on Test",
        max_batches=cfg.get("train", {}).get("max_artifact_batches"),
    )

    # 保存最终摘要
    actual_epochs = len(training_history['epochs'])
    early_stopped = early_stop and actual_epochs < epochs
    summary = {
        'model': model_label,
        'model_family': model_family,
        'seed': seed,
        'status': 'early_stopped' if early_stopped else 'completed',
        'early_stop': early_stop,
        'patience': patience if early_stop else None,
        'end_time': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'total_epochs': epochs,
        'actual_epochs': actual_epochs,
        'best_val_loss': best_val_loss,
        'best_val_rmse': best_val_rmse,
        'final_train_loss': training_history['epochs'][-1]['train_loss'],
        'final_train_rmse': training_history['epochs'][-1]['train_rmse'],
        'final_val_loss': training_history['epochs'][-1]['val_loss'],
        'final_val_rmse': training_history['epochs'][-1]['val_rmse'],
        'total_time_sec': round(time.time() - total_start_time, 2),
        'best_epoch': best_epoch,
        'best_val_loss_epoch': best_val_loss_epoch,
        'validation_metric': 'RMSE',
        'model_settings': {
            'adapter': adapter_settings,
            'context_backbone': model_cfg_runtime.get('context_backbone', 'legacy'),
            'timemixer_pred_len': model_cfg_runtime.get('timemixer_pred_len', 0),
            'prediction_mode': model_cfg_runtime.get('prediction_mode', 'interaction_head'),
            'query_input_mode': model_cfg_runtime.get('query_input_mode', 'explicit_future'),
            'interaction_mode': model_cfg_runtime.get('interaction_mode', 'cross_attention'),
            'head_mode': model_cfg_runtime.get('head_mode', 'linear'),
            'query_decoder_mode': model_cfg_runtime.get('query_decoder_mode', 'bias'),
            'query_decoder_delta_scale': float(model_cfg_runtime.get('query_decoder_delta_scale', 1.0)),
        },
        'normalization': {
            'enabled': data_module.cfg.normalize_values,
            'mode': data_module.cfg.value_normalization,
            'value_mean': data_module.value_mean,
            'value_std': data_module.value_std,
            'per_device_stats': {
                name: {'mean': mean, 'std': std}
                for name, (mean, std) in sorted(data_module.value_stats_by_sensor.items())
            },
        },
        'output_files': {
            'history_csv': str(history_csv_path),
            'history_json': str(history_json_path),
            'model_config': str(model_config_path),
            'checkpoints': str(output_dir / 'checkpoints'),
        }
    }

    if val_prediction_artifacts is not None:
        summary['val_prediction_metrics'] = {
            'mae': val_prediction_artifacts['mae'],
            'rmse': val_prediction_artifacts['rmse'],
            'num_points': val_prediction_artifacts['num_points'],
        }
        if 'normalized_metrics' in val_prediction_artifacts:
            summary['val_normalized_metrics'] = val_prediction_artifacts['normalized_metrics']
        if 'per_target_metrics' in val_prediction_artifacts:
            summary['val_prediction_metrics']['per_target'] = val_prediction_artifacts['per_target_metrics']
        summary['output_files']['val_predictions_csv'] = val_prediction_artifacts['csv']
    if test_prediction_artifacts is not None:
        summary['test_prediction_metrics'] = {
            'mae': test_prediction_artifacts['mae'],
            'rmse': test_prediction_artifacts['rmse'],
            'num_points': test_prediction_artifacts['num_points'],
        }
        if 'normalized_metrics' in test_prediction_artifacts:
            summary['test_normalized_metrics'] = test_prediction_artifacts['normalized_metrics']
        if 'per_target_metrics' in test_prediction_artifacts:
            summary['test_prediction_metrics']['per_target'] = test_prediction_artifacts['per_target_metrics']
        summary['output_files']['test_predictions_csv'] = test_prediction_artifacts['csv']

    with open(output_dir / 'training_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    if run_lock_path is not None:
        try:
            run_lock_path.unlink()
        except FileNotFoundError:
            pass

    print("\n" + "=" * 60)
    print("训练完成!")
    if early_stopped:
        print(f"⚠️  Early Stop: 验证 RMSE 连续 {patience} 个 epoch 未改善")
    print(f"最佳验证 RMSE: {best_val_rmse:.4f}")
    print(f"最佳验证 Loss: {best_val_loss:.4f}")
    print(f"总时间: {datetime.timedelta(seconds=int(time.time() - total_start_time))}")
    print("=" * 60)


if __name__ == '__main__':
    main()
