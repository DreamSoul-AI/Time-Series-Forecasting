#!/usr/bin/env python3
# pyright: reportMissingImports=false
"""
TimeMixer 模型训练脚本
与 Dual-Tower 模型公平对比实验

使用方法:
    python train_timemixer.py [--config CONFIG_PATH]
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
import yaml
import time
import json
import math
import random
from pathlib import Path
from datetime import datetime
import argparse
import matplotlib.pyplot as plt

# 添加项目路径
REPO_ROOT = Path(__file__).parent.parent.parent
TWO_TOWER_ROOT = Path(__file__).resolve().parents[1]
CURRENT_DIR = Path(__file__).parent.absolute()
sys.path.insert(0, str(CURRENT_DIR))  # 添加 Two-tower/src 到路径
sys.path.insert(0, str(REPO_ROOT / 'src'))

from model.timemixer import timemixer
from casas.dataset import QueryConfig
from casas.task import apply_task_config
from casas.data_module import CasasDataConfig, CasasDataModule
from casas.time_features import TimeFeatureConfig, TimeFeatureEncoder
from prediction_comparison import save_prediction_artifacts

def parse_args():
    parser = argparse.ArgumentParser(description='TimeMixer Training')
    parser.add_argument('--config', type=str, 
                       default=str(TWO_TOWER_ROOT / 'config_timemixer.yml'),
                       help='配置文件路径')
    parser.add_argument('--output_dir', type=str,
                       default=None,
                       help='输出目录；默认使用配置中的 checkpoint.dir')
    return parser.parse_args()

def setup_device(config):
    """设置训练设备"""
    train_cfg = config.get('train', {})
    if torch.cuda.is_available() and train_cfg.get('device', 'cuda') == 'cuda':
        device = torch.device('cuda')
        print(f"✅ 使用 GPU: {torch.cuda.get_device_name(0)}")
        print(f"   GPU 显存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        device = torch.device('cpu')
        print("⚠️ 使用 CPU")
    return device

def load_config(config_path):
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    print(f"✅ 加载配置: {config_path}")
    return config


def set_random_seed(seed: int) -> None:
    """Seed ST initialization, shuffling, and worker seed derivation."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_two_tower_path(path_value):
    path = Path(path_value)
    if path.is_absolute():
        return str(path)
    return str((TWO_TOWER_ROOT / path).resolve())


def _build_query_config(config: dict) -> QueryConfig:
    query_cfg = config.get('query_config', {})
    query_config_obj = QueryConfig(
        history_window_sec=query_cfg.get('history_window_sec', 259200),
        context_max_len=query_cfg.get('context_max_len', 864),
        query_max_len=query_cfg.get('query_max_len', 288),
        query_mode=query_cfg.get('query_mode', 'random'),
        count_delta=query_cfg.get('count_delta', 300),
        query_span_sec=query_cfg.get('query_span_sec', 86400),
        min_queries=query_cfg.get('min_queries', 1),
        context_sensors=query_cfg.get('context_sensors', None),
        query_sensors=query_cfg.get('query_sensors', None),
        context_per_device_cap=query_cfg.get('context_per_device_cap', None),
        query_per_device_cap=query_cfg.get('query_per_device_cap', None),
        per_device_event_order=query_cfg.get('per_device_event_order', 'time'),
        value_key='d_value',
        sensor_key='d_name',
        timestamp_key='ts',
        group_key=query_cfg.get('group_key', None),
        anchor_context_sensors=query_cfg.get('anchor_context_sensors', None),
        seed=int(config.get('control', {}).get('seed', 0)),
    )
    return apply_task_config(config, query_config_obj)

def prepare_data(config, device):
    """准备数据集，使用 CasasDataModule"""
    dataset_cfg = config.get('dataset', {})
    dataset_mode = dataset_cfg.get('dataset_mode', 'event_query')
    single_device_task = config.get('single_device_task', {}) if dataset_mode == 'single_device_forecast' else {}
    
    # 创建 CasasDataConfig
    data_config = CasasDataConfig(
        data_dir=resolve_two_tower_path(dataset_cfg.get('data_dir', './data')),
        batch_size=dataset_cfg.get('batch_size', 64),
        train_csv=dataset_cfg.get('train_csv', 'data.csv'),
        val_csv=dataset_cfg.get('val_csv', 'data.csv'),
        test_csv=dataset_cfg.get('test_csv', 'data.csv'),
        num_workers=dataset_cfg.get('num_workers', 2),
        pin_memory=dataset_cfg.get('pin_memory', True),
        drop_last=False,
        dataset_mode=dataset_mode,
        dataset_kwargs=single_device_task,
        normalize_values=bool(dataset_cfg.get('normalize_values', False)),
        value_normalization=str(dataset_cfg.get('value_normalization', 'global')),
        pad_context_to_max=bool(dataset_cfg.get('pad_context_to_max', dataset_mode == 'event_query')),
    )
    
    # 单 device 任务不需要 QueryConfig
    qcfg = None if dataset_mode == 'single_device_forecast' else _build_query_config(config)
    
    # 创建 DataModule
    dm = CasasDataModule(data_config, qcfg)
    dm.setup()
    
    print(f"\n📊 数据集统计:")
    print(f"   训练集: {len(dm.train_dataset)} 样本")
    print(f"   验证集: {len(dm.val_dataset)} 样本")
    print(f"   测试集: {len(dm.test_dataset)} 样本")
    if dm.cfg.normalize_values:
        print(
            f"   数值标准化: enabled "
            f"({dm.cfg.value_normalization}, mean={dm.value_mean:.6f}, std={dm.value_std:.6f})"
        )
    
    # 获取数据形状 (从配置推断)
    tm_cfg = config.get('timemixer', {})
    seq_len = tm_cfg.get('seq_len')
    if seq_len is None:
        if dataset_mode == 'single_device_forecast':
            seq_len = int(single_device_task.get('context_max_len', 864))
        else:
            seq_len = qcfg.context_max_len
    data_shape = (seq_len, 1)  # 仅保留 value 通道，时间改为外部 embedding
    print(f"   数据形状: {data_shape}")
    
    return dm, data_shape

def create_model(config, data_shape, device):
    """创建 TimeMixer 模型"""
    tm_cfg = config.get('timemixer', {})
    
    # 设置全局配置
    import config as global_config
    global_config.cfg['data_shape'] = data_shape
    global_config.cfg['target_size'] = tm_cfg.get('target_size', 1)
    global_config.cfg['model_debug'] = False
    global_config.cfg['loss_type'] = str(tm_cfg.get('loss_type', 'mse')).lower()
    
    model = timemixer({'timemixer': tm_cfg})
    dropout_p = tm_cfg.get('dropout')
    if dropout_p is not None:
        for module in model.modules():
            if isinstance(module, nn.Dropout):
                module.p = float(dropout_p)
    model.shared_time_encoder = TimeFeatureEncoder(
        TimeFeatureConfig(
            d_model=tm_cfg.get('hidden_size', 64),
            rff_dim=tm_cfg.get('rff_dim', 16),
            rff_scale=tm_cfg.get('rff_scale', 0.01),
            mlp_hidden_dim=tm_cfg.get('hidden_size', 64),
        )
    )
    model = model.to(device)
    
    # 统计参数数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\n🏗️ TimeMixer 模型创建成功:")
    print(f"   参数量: {total_params:,} (可训练: {trainable_params:,})")
    print(f"   隐藏层大小: {tm_cfg.get('hidden_size', 64)}")
    print(f"   序列长度: {tm_cfg.get('seq_len', 864)} -> 预测长度: {tm_cfg.get('pred_len', 288)}")
    print(f"   回归损失: {global_config.cfg['loss_type'].upper()}")
    
    return model


def _pad_or_truncate_tensor(
    tensor,
    length: int,
    *,
    dim: int = 1,
    value=0,
    padding_side: str = "right",
):
    padding_side = str(padding_side).strip().lower()
    if padding_side not in {"left", "right"}:
        raise ValueError("padding_side must be 'left' or 'right'")
    current = tensor.size(dim)
    if current == length:
        return tensor
    if current > length:
        start = current - length
        return tensor.narrow(dim, start, length)

    pad_len = length - current
    pad_shape = list(tensor.shape)
    pad_shape[dim] = pad_len
    pad = torch.full(
        pad_shape,
        value,
        dtype=tensor.dtype,
        device=tensor.device,
    )
    if padding_side == "left":
        return torch.cat([pad, tensor], dim=dim)
    return torch.cat([tensor, pad], dim=dim)


def _target_mask_from_batch(batch, pred_len: int, device):
    mask = batch.get('mask_reg')
    if mask is None:
        target = batch.get('target_reg')
        batch_size = target.size(0) if isinstance(target, torch.Tensor) else 1
        return torch.ones((batch_size, pred_len), dtype=torch.bool, device=device)

    mask = mask.to(device=device, dtype=torch.bool)
    if mask.dim() == 1:
        mask = mask.unsqueeze(0)
    return _pad_or_truncate_tensor(mask, pred_len, dim=1, value=False)


def _masked_regression_loss(prediction, target, mask, loss_type: str):
    if mask is None:
        mask = torch.ones(prediction.shape[:2], dtype=torch.bool, device=prediction.device)
    valid = mask.unsqueeze(-1).expand_as(prediction)
    if not valid.any():
        return None, 0

    pred_valid = prediction.masked_select(valid)
    target_valid = target.masked_select(valid)
    loss_type = str(loss_type or 'mse').lower()
    if loss_type == 'mae':
        loss = torch.nn.functional.l1_loss(pred_valid, target_valid)
    elif loss_type == 'mse':
        loss = torch.nn.functional.mse_loss(pred_valid, target_valid)
    else:
        raise ValueError(f"Unsupported TimeMixer loss_type: {loss_type}")
    return loss, int(pred_valid.numel())


def _masked_squared_error(prediction, target, mask):
    valid = mask.unsqueeze(-1).expand_as(prediction)
    if not valid.any():
        return 0.0, 0
    diff = prediction.masked_select(valid) - target.masked_select(valid)
    return diff.pow(2).sum().item(), int(diff.numel())


def _build_model_io(model, batch, device):
    """构建 TimeMixer 输入，并在可用时附加真实未来目标。"""
    context_value = batch['context_value'].float().to(device)  # [B, T, 1]
    # Preserve timestamp precision until TimeFeatureEncoder has constructed
    # relative/calendar features; the encoder returns float32 embeddings.
    context_time = batch['context_time'].to(device=device, dtype=torch.float64)  # [B, T]
    context_sensor = batch['context_sensor'].to(device)        # [B, T]
    context_mask = batch.get('context_mask')
    if context_mask is not None:
        context_mask = context_mask.to(device)
    else:
        context_mask = torch.zeros(
            context_sensor.shape,
            dtype=torch.bool,
            device=device,
        )

    seq_len = int(model.seq_len)
    context_value = _pad_or_truncate_tensor(
        context_value, seq_len, dim=1, value=0.0, padding_side="left"
    )
    context_time = _pad_or_truncate_tensor(
        context_time, seq_len, dim=1, value=0.0, padding_side="left"
    )
    context_sensor = _pad_or_truncate_tensor(
        context_sensor, seq_len, dim=1, value=0, padding_side="left"
    )
    context_mask = _pad_or_truncate_tensor(
        context_mask.bool(), seq_len, dim=1, value=True, padding_side="left"
    )

    anchor_time = batch.get('anchor_time')
    if anchor_time is not None:
        anchor_time = anchor_time.to(device)

    time_emb = model.shared_time_encoder(
        context_time,
        anchor_time=anchor_time,
        key_padding_mask=context_mask,
    )

    full_sequence = context_value
    target_reg = batch.get('target_reg')
    target_mask = batch.get('mask_reg')
    if target_reg is not None:
        target_reg = target_reg.float().to(device)
        if target_mask is not None:
            target_mask = target_mask.to(device)
            if target_mask.dim() == 2:
                target_reg = target_reg.masked_fill(~target_mask.unsqueeze(-1), 0.0)
        pred_len = model.pred_len
        if target_reg.size(1) < pred_len:
            pad_len = pred_len - target_reg.size(1)
            target_reg = torch.nn.functional.pad(target_reg, (0, 0, 0, pad_len), value=0.0)
        else:
            target_reg = target_reg[:, :pred_len, :]
        full_sequence = torch.cat([context_value, target_reg], dim=1)

    input_data = {
        'data': full_sequence,
        'sensor_ids': context_sensor,
        'sensor_mask': context_mask,
        'time_emb': time_emb,
        'time_mask': context_mask,
    }
    return input_data

def train_epoch(model, dataloader, optimizer, device, grad_clip=1.0):
    """训练一个 epoch"""
    model.train()
    total_loss = 0.0
    num_batches = 0
    total_squared_error = 0.0
    total_valid_values = 0
    
    for batch_idx, batch in enumerate(dataloader):
        input_data = _build_model_io(model, batch, device)
        
        optimizer.zero_grad()
        
        try:
            output = model(input_data)
            target_mask = _target_mask_from_batch(batch, model.pred_len, device)
            loss, valid_values = _masked_regression_loss(
                output['predicted_steps'],
                output['target'],
                target_mask,
                output.get('loss_type', 'mse'),
            )
            if loss is None or valid_values == 0:
                print(f"⚠️ 批次 {batch_idx} 没有有效 query target，跳过")
                continue
            
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"⚠️ 检测到 NaN/Inf 损失，跳过此批次 {batch_idx}")
                continue
            
            loss.backward()
            
            # 梯度裁剪
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            squared_error, valid_count = _masked_squared_error(
                output['predicted_steps'],
                output['target'],
                target_mask,
            )
            total_squared_error += squared_error
            total_valid_values += valid_count
            
            # 打印进度
            if (batch_idx + 1) % 100 == 0:
                print(f"   Batch {batch_idx + 1}/{len(dataloader)} | Loss: {loss.item():.4f}")
            
        except RuntimeError as e:
            print(f"⚠️ 批次 {batch_idx} 训练失败: {e}")
            continue
    
    avg_loss = total_loss / max(num_batches, 1)
    train_rmse = math.sqrt(total_squared_error / total_valid_values) if total_valid_values > 0 else float('nan')
    return {
        'loss': avg_loss,
        'rmse': train_rmse,
    }

def validate(model, dataloader, device):
    """验证模型"""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    total_squared_error = 0.0
    total_valid_values = 0
    
    with torch.no_grad():
        for batch in dataloader:
            input_data = _build_model_io(model, batch, device)
            
            try:
                output = model(input_data)
                target_mask = _target_mask_from_batch(batch, model.pred_len, device)
                loss, valid_values = _masked_regression_loss(
                    output['predicted_steps'],
                    output['target'],
                    target_mask,
                    output.get('loss_type', 'mse'),
                )
                if loss is None or valid_values == 0:
                    continue
                total_loss += loss.item()
                num_batches += 1
                squared_error, valid_count = _masked_squared_error(
                    output['predicted_steps'],
                    output['target'],
                    target_mask,
                )
                total_squared_error += squared_error
                total_valid_values += valid_count
            except RuntimeError as e:
                print(f"⚠️ 验证批次失败: {e}")
                continue
    
    avg_loss = total_loss / max(num_batches, 1)
    val_rmse = math.sqrt(total_squared_error / total_valid_values) if total_valid_values > 0 else float('nan')
    return {
        'loss': avg_loss,
        'rmse': val_rmse,
    }


def collect_split_predictions(model, dataloader, device):
    """收集数据集上的预测值、真实标签与 query 元数据（只保留有效 target）。"""
    model.eval()
    predictions = []
    labels = []
    query_times = []
    device_ids = []
    horizons = []

    with torch.no_grad():
        for batch in dataloader:
            input_data = _build_model_io(model, batch, device)

            try:
                output = model(input_data)
            except RuntimeError as e:
                print(f"⚠️ 验证对比图批次失败: {e}")
                continue

            target_mask = _target_mask_from_batch(batch, model.pred_len, device)
            valid = target_mask.unsqueeze(-1).expand_as(output['predicted_steps'])
            if not valid.any():
                continue

            prediction = output['predicted_steps'].masked_select(valid)
            target = output['target'].masked_select(valid)
            predictions.append(prediction.detach().cpu())
            labels.append(target.detach().cpu())

            query_sensor = batch.get('query_sensor')
            if query_sensor is not None:
                query_sensor = query_sensor.to(device=device, dtype=torch.long)
                if query_sensor.dim() == 1:
                    query_sensor = query_sensor.unsqueeze(0)
                query_sensor = _pad_or_truncate_tensor(query_sensor, model.pred_len, dim=1, value=0)
                device_ids.append(query_sensor[target_mask].detach().cpu())

            query_time = batch.get('query_time')
            if query_time is not None:
                query_time = query_time.to(device=device, dtype=torch.float64)
                if query_time.dim() == 1:
                    query_time = query_time.unsqueeze(0)
                query_time = _pad_or_truncate_tensor(query_time, model.pred_len, dim=1, value=0.0)
                selected_query_time = query_time[target_mask]
                query_times.append(selected_query_time.detach().cpu())

                anchor_time = batch.get('anchor_time')
                if anchor_time is not None:
                    anchor_time = anchor_time.to(device=device, dtype=torch.float64).view(-1, 1)
                    horizon = (query_time - anchor_time)[target_mask]
                    horizons.append(horizon.detach().cpu())

    if not predictions:
        return {
            "predictions": [],
            "labels": [],
            "query_times": None,
            "device_ids": None,
            "horizons": None,
        }

    result = {
        "predictions": torch.cat(predictions).tolist(),
        "labels": torch.cat(labels).tolist(),
        "query_times": torch.cat(query_times).tolist() if query_times else None,
        "device_ids": torch.cat(device_ids).tolist() if device_ids else None,
        "horizons": torch.cat(horizons).tolist() if horizons else None,
    }
    return result


def save_best_model_split_artifacts(
    model,
    dataloader,
    device,
    checkpoint_path: Path,
    output_dir: Path,
    data_module: CasasDataModule,
    prefix: str,
    title: str,
):
    """加载 best model，在指定数据集上生成预测对比图与 CSV。"""
    if not checkpoint_path.exists():
        return None

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    collected = collect_split_predictions(model, dataloader, device)
    predictions = collected["predictions"]
    labels = collected["labels"]
    device_ids = collected["device_ids"]
    if not predictions:
        return None

    predictions = data_module.inverse_transform_values(predictions, device_ids=device_ids).tolist()
    labels = data_module.inverse_transform_values(labels, device_ids=device_ids).tolist()
    device_names = {idx: name for name, idx in (data_module.sensor_vocab or {}).items()}

    return save_prediction_artifacts(
        predictions=predictions,
        labels=labels,
        output_dir=output_dir,
        prefix=prefix,
        title=title,
        query_times=collected["query_times"],
        device_ids=device_ids,
        horizons=collected["horizons"],
        device_names=device_names,
    )

def save_training_history(history, output_dir):
    """保存训练历史"""
    # 保存 CSV
    history_df = pd.DataFrame(history['epochs'])
    csv_path = output_dir / 'training_history.csv'
    history_df.to_csv(csv_path, index=False)
    
    # 保存 JSON
    json_path = output_dir / 'training_history.json'
    with open(json_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"✅ 训练历史已保存: {csv_path}")

def plot_loss_curves(history, output_dir):
    """绘制 Loss 曲线"""
    
    epochs_list = [e['epoch'] for e in history['epochs']]
    train_losses = [e['train_loss'] for e in history['epochs']]
    val_losses = [e['val_loss'] for e in history['epochs']]
    lrs = [e['lr'] for e in history['epochs']]
    loss_type = str(history.get('loss_type', 'loss')).upper()
    
    plt.figure(figsize=(12, 4))
    
    # 1. Train vs Val Loss
    plt.subplot(1, 3, 1)
    plt.plot(epochs_list, train_losses, 'b-', label='Train', linewidth=2, marker='o')
    plt.plot(epochs_list, val_losses, 'r-', label='Val', linewidth=2, marker='s')
    plt.xlabel('Epoch')
    plt.ylabel(f'Loss ({loss_type})')
    plt.title(f'TimeMixer: Train vs Val {loss_type}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. Overfitting Detection
    plt.subplot(1, 3, 2)
    ratios = [v/t if t > 0 else 0 for v, t in zip(val_losses, train_losses)]
    plt.plot(epochs_list, ratios, 'purple', linewidth=2, marker='^')
    plt.axhline(y=1.0, color='red', linestyle='--', alpha=0.7)
    plt.xlabel('Epoch')
    plt.ylabel('Val/Train Ratio')
    plt.title('Overfitting Detection')
    plt.grid(True, alpha=0.3)
    
    # 3. Learning Rate
    plt.subplot(1, 3, 3)
    plt.plot(epochs_list, lrs, 'orange', linewidth=2, marker='d')
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.title('Learning Rate Schedule')
    plt.yscale('log')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    plot_loss_path = output_dir / 'loss_curves.png'
    plt.savefig(plot_loss_path, dpi=150, bbox_inches='tight')
    print(f"✅ Loss 曲线已保存: {plot_loss_path}")
    plt.close()

def main():
    args = parse_args()

    # 加载配置
    config = load_config(resolve_two_tower_path(args.config))
    seed = int(config.get('control', {}).get('seed', 0))
    set_random_seed(seed)
    print(f"随机种子: {seed}")

    # 创建输出目录。默认跟 train.py 一样使用 checkpoint.dir。
    output_dir_value = args.output_dir
    if output_dir_value is None:
        output_dir_value = config.get('checkpoint', {}).get('dir')
    if output_dir_value is None:
        output_dir_value = str(TWO_TOWER_ROOT / 'output' / 'exp' / 'timemixer')
    output_dir = Path(resolve_two_tower_path(output_dir_value))
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"📁 输出目录: {output_dir}")
    
    # 设置设备
    device = setup_device(config)
    
    # 准备数据
    dm, data_shape = prepare_data(config, device)
    
    # 创建模型
    model = create_model(config, data_shape, device)
    
    # 优化器
    opt_cfg = config.get('optimizer', {})
    optimizer = optim.Adam(
        model.parameters(),
        lr=opt_cfg.get('lr', 0.000008),
        weight_decay=opt_cfg.get('weight_decay', 0.01)
    )
    
    # 学习率调度
    sched_cfg = config.get('scheduler', {})
    scheduler = optim.lr_scheduler.StepLR(
        optimizer, 
        step_size=sched_cfg.get('step_size', 10),
        gamma=sched_cfg.get('gamma', 0.1)
    )
    
    # 训练配置
    train_cfg = config.get('train', {})
    epochs = train_cfg.get('epochs', 20)
    grad_clip = train_cfg.get('grad_clip', 1.0)
    early_stop = train_cfg.get('early_stop', True)
    patience = train_cfg.get('patience', 5)
    
    # 训练循环
    print(f"\n{'='*60}")
    print(f"🚀 开始训练 (TimeMixer vs Dual-Tower 对比实验)")
    print(f"{'='*60}")
    
    history = {
        'epochs': [],
        'config': config,
        'model': 'TimeMixer',
        'loss_type': str(config.get('timemixer', {}).get('loss_type', 'mse')).lower(),
        'normalize_values': dm.cfg.normalize_values,
        'value_normalization': dm.cfg.value_normalization,
        'value_mean': dm.value_mean,
        'value_std': dm.value_std,
        'best_val_loss': float('inf'),
        'best_val_rmse': float('inf'),
        'validation_metric': 'RMSE',
        'training_status': 'completed'
    }
    
    best_val_loss = float('inf')
    best_val_rmse = float('inf')
    patience_counter = 0
    total_start_time = time.time()
    
    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        
        # 训练
        train_loader = dm.train_dataloader()
        train_metrics = train_epoch(model, train_loader, optimizer, device, grad_clip)
        train_loss = train_metrics['loss']
        train_rmse = train_metrics['rmse']
        
        # 验证
        val_loader = dm.val_dataloader()
        val_metrics = validate(model, val_loader, device)
        val_loss = val_metrics['loss']
        val_rmse = val_metrics['rmse']
        
        # 更新学习率
        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step()
        
        epoch_time = time.time() - epoch_start
        total_time = time.time() - total_start_time
        
        # 记录历史
        epoch_info = {
            'epoch': epoch,
            'train_loss': train_loss,
            'train_rmse': train_rmse,
            'val_loss': val_loss,
            'val_rmse': val_rmse,
            'lr': current_lr,
            'epoch_time_sec': epoch_time,
            'total_time_sec': total_time
        }
        history['epochs'].append(epoch_info)
        
        # 记录最佳验证损失（MSE）
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            history['best_val_loss'] = val_loss

        # 按验证 RMSE 选择最佳模型
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            history['best_val_rmse'] = val_rmse
            patience_counter = 0

            # 保存最佳模型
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
            print(f"  📌 Epoch {epoch}: 💾 保存最佳模型 (Val RMSE: {val_rmse:.6f})")
        else:
            patience_counter += 1
            print(f"  📌 Epoch {epoch}: 验证 RMSE 未改善 ({patience_counter}/{patience})")
        
        # Early Stopping
        if early_stop and patience_counter >= patience:
            print(f"\n⚠️ Early Stopping! 验证 RMSE 连续 {patience} 个 epoch 未改善")
            history['training_status'] = 'early_stopped'
            break
        
        # 打印进度
        print(f"Epoch {epoch:2d}/{epochs} | Train Loss: {train_loss:.4f} | Train RMSE: {train_rmse:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val RMSE: {val_rmse:.4f} | "
              f"LR: {current_lr:.1e} | Time: {epoch_time:.1f}s | Total: {total_time/3600:.2f}h")
    
    # 保存训练历史
    save_training_history(history, output_dir)
    
    # 绘制 Loss 曲线
    plot_loss_curves(history, output_dir)

    best_model_path = output_dir / 'checkpoints' / 'best_model.pt'
    val_prediction_artifacts = save_best_model_split_artifacts(
        model=model,
        dataloader=dm.val_dataloader(),
        device=device,
        checkpoint_path=best_model_path,
        output_dir=output_dir,
        data_module=dm,
        prefix="best_model_val",
        title="TimeMixer Best Model on Validation",
    )
    test_prediction_artifacts = save_best_model_split_artifacts(
        model=model,
        dataloader=dm.test_dataloader(),
        device=device,
        checkpoint_path=best_model_path,
        output_dir=output_dir,
        data_module=dm,
        prefix="best_model_test",
        title="TimeMixer Best Model on Test",
    )
    
    # 保存模型配置
    model_config_path = output_dir / 'model_config.json'
    with open(model_config_path, 'w') as f:
        json.dump({
            'model': 'TimeMixer',
            'parameters': sum(p.numel() for p in model.parameters()),
            'config': config,
            'loss_type': history['loss_type'],
            'normalize_values': dm.cfg.normalize_values,
            'value_normalization': dm.cfg.value_normalization,
            'value_mean': dm.value_mean,
            'value_std': dm.value_std,
            'best_val_loss': best_val_loss,
            'best_val_rmse': best_val_rmse,
            'training_status': history['training_status'],
            'val_prediction_plot': val_prediction_artifacts['plot'] if val_prediction_artifacts is not None else None,
            'val_predictions_csv': val_prediction_artifacts['csv'] if val_prediction_artifacts is not None else None,
            'test_prediction_plot': test_prediction_artifacts['plot'] if test_prediction_artifacts is not None else None,
            'test_predictions_csv': test_prediction_artifacts['csv'] if test_prediction_artifacts is not None else None,
        }, f, indent=2)
    
    # 生成摘要
    summary = {
        'model': 'TimeMixer',
        'seed': seed,
        'status': history['training_status'],
        'total_epochs': len(history['epochs']),
        'loss_type': history['loss_type'],
        'best_val_loss': best_val_loss,
        'best_val_rmse': best_val_rmse,
        'best_epoch': min(history['epochs'], key=lambda x: x['val_rmse'])['epoch'],
        'validation_metric': 'RMSE',
        'normalization': {
            'enabled': dm.cfg.normalize_values,
            'type': dm.cfg.value_normalization,
            'value_mean': dm.value_mean,
            'value_std': dm.value_std,
            'per_device_count': len(dm.value_stats_by_sensor),
        },
        'final_train_loss': history['epochs'][-1]['train_loss'],
        'final_train_rmse': history['epochs'][-1]['train_rmse'],
        'final_val_loss': history['epochs'][-1]['val_loss'],
        'final_val_rmse': history['epochs'][-1]['val_rmse'],
        'total_time_sec': history['epochs'][-1]['total_time_sec'],
        'parameters': sum(p.numel() for p in model.parameters()),
        'output_dir': str(output_dir)
    }

    if val_prediction_artifacts is not None:
        summary['val_prediction_metrics'] = {
            'mae': val_prediction_artifacts['mae'],
            'rmse': val_prediction_artifacts['rmse'],
            'num_points': val_prediction_artifacts['num_points'],
        }
        summary['val_prediction_plot'] = val_prediction_artifacts['plot']
        summary['val_predictions_csv'] = val_prediction_artifacts['csv']
    if test_prediction_artifacts is not None:
        summary['test_prediction_metrics'] = {
            'mae': test_prediction_artifacts['mae'],
            'rmse': test_prediction_artifacts['rmse'],
            'num_points': test_prediction_artifacts['num_points'],
        }
        summary['test_prediction_plot'] = test_prediction_artifacts['plot']
        summary['test_predictions_csv'] = test_prediction_artifacts['csv']
    
    summary_path = output_dir / 'training_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"📊 TimeMixer 训练完成!")
    print(f"{'='*60}")
    print(f"   训练损失: {history['loss_type'].upper()}")
    print(f"   最佳验证 RMSE: {best_val_rmse:.6f}")
    print(f"   最佳验证损失: {best_val_loss:.6f}")
    print(f"   最佳 Epoch: {summary['best_epoch']}")
    print(f"   总训练时间: {summary['total_time_sec']/3600:.2f} 小时")
    print(f"   模型参数量: {summary['parameters']:,}")
    print(f"   输出目录: {output_dir}")
    if val_prediction_artifacts is not None:
        print(f"   验证集预测明细: {val_prediction_artifacts['csv']}")
        print(f"   验证集预测对比图: {val_prediction_artifacts['plot']}")
    if test_prediction_artifacts is not None:
        print(f"   测试集预测明细: {test_prediction_artifacts['csv']}")
        print(f"   测试集预测对比图: {test_prediction_artifacts['plot']}")
    print(f"{'='*60}")
    
    return summary

if __name__ == '__main__':
    main()
