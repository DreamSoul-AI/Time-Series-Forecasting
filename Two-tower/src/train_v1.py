"""
Dual-Tower V1 (dualtower1) 模型训练脚本 - 用于 R8/R9/R10 实验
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
    DualTowerModelV1,
    DualTowerConfigV1,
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
    parser = argparse.ArgumentParser(description="Train Dual-Tower V1 model (dualtower1)")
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
    return parser.parse_args()


def set_seed(seed: int):
    """设置随机种子保证可复现性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def create_query_config(cfg: dict) -> QueryConfig:
    """创建查询配置"""
    query_cfg = cfg.get('query', {})
    task_cfg = cfg.get('single_device_task', {})
    # 使用 single_device_task 中的参数覆盖 query 配置
    context_max_len = task_cfg.get('context_max_len', query_cfg.get('context_max_len', 32))
    pred_events = task_cfg.get('pred_events', query_cfg.get('query_max_len', 4))
    query_config_obj = QueryConfig(
        history_window_sec=query_cfg.get('history_window_sec', 3600),
        context_max_len=context_max_len,
        query_max_len=pred_events,
        query_mode=query_cfg.get('query_mode', 'random'),
        count_delta=query_cfg.get('count_delta', 300),
        query_span_sec=query_cfg.get('query_span_sec', None),
        min_queries=query_cfg.get('min_queries', 1),
        binary_threshold=query_cfg.get('binary_threshold', 0.0),
        seed=cfg.get('control', {}).get('seed'),
        value_key=query_cfg.get('value_key', 'd_value'),
        sensor_key=query_cfg.get('sensor_key', 'd_name'),
        timestamp_key=query_cfg.get('timestamp_key', 'ts'),
        context_sensors=query_cfg.get('context_sensors', None),
        query_sensors=query_cfg.get('query_sensors', None),
        context_per_device_cap=query_cfg.get('context_per_device_cap', None),
        query_per_device_cap=query_cfg.get('query_per_device_cap', None),
        per_device_event_order=query_cfg.get('per_device_event_order', 'time'),
        group_key=query_cfg.get('group_key', None),
        anchor_context_sensors=query_cfg.get('anchor_context_sensors', None),
    )
    return apply_task_config(cfg, query_config_obj)


def create_data_module(cfg: dict):
    """创建数据模块（与原脚本一致）"""
    data_cfg = cfg.get('dataset', {})
    query_cfg = create_query_config(cfg)
    dataset_mode = data_cfg.get('dataset_mode', 'event_query')
    task_cfg = cfg.get('single_device_task', {})

    data_config = CasasDataConfig(
        data_dir=data_cfg.get('data_dir', 'data'),
        train_csv=data_cfg.get('train_csv', 'train.csv'),
        val_csv=data_cfg.get('val_csv', 'val.csv'),
        test_csv=data_cfg.get('test_csv', 'test.csv'),
        batch_size=data_cfg.get('batch_size', 8),
        num_workers=data_cfg.get('num_workers', 1),
        pin_memory=data_cfg.get('pin_memory', True),
        dataset_mode=dataset_mode,
        dataset_kwargs=task_cfg,
        normalize_values=bool(data_cfg.get('normalize_values', False)),
    )

    return CasasDataModule(data_config, query_cfg)


def create_model(cfg: dict, device: torch.device):
    """创建 DualTower V1 模型"""
    model_cfg = cfg.get('model', {})

    dual_cfg = DualTowerConfigV1(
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
        enable_seq_mixing=model_cfg.get('enable_seq_mixing', False),
        seq_mixing_layers=model_cfg.get('seq_mixing_layers', 3),
        use_role_embedding=model_cfg.get('use_role_embedding', True),
        query_tower_mode=model_cfg.get('query_tower_mode', 'auto'),
        query_input_mode=model_cfg.get('query_input_mode', 'explicit_future'),
        interaction_mode=model_cfg.get('interaction_mode', 'cross_attention'),
        prediction_mode=model_cfg.get('prediction_mode', 'interaction_head'),
        context_head_input=model_cfg.get('context_head_input', 'context_hidden'),
        head_mode=model_cfg.get('head_mode', 'linear'),
        # TM decoder 新增参数
        tm_decoder_input=model_cfg.get('tm_decoder_input', 'context_hidden'),
        use_multiscale=model_cfg.get('use_multiscale', False),
        use_query_conditioning=model_cfg.get('use_query_conditioning', False),
        device=device.type,
    )

    return DualTowerModelV1(dual_cfg).to(device)


def train_epoch(model, dataloader, optimizer, criterion, device, epoch: int):
    """训练一个 epoch"""
    model.train()
    total_loss = 0.0
    total_squared_error = 0.0
    total_valid_values = 0
    num_batches = 0
    start_time = time.time()

    for batch_idx, batch in enumerate(dataloader):
        # 移动到设备
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(device)

        # 前向传播
        optimizer.zero_grad()
        outputs = model(batch)
        prediction = outputs['prediction']
        target_reg = batch.get('target_reg')
        mask_reg = batch.get('mask_reg')

        # 计算损失
        preds = {"reg": prediction}
        targets = {"target_reg": target_reg}
        masks = {"mask_reg": mask_reg} if mask_reg is not None else {}
        loss, losses = criterion(preds, targets, masks)
        loss_dict = {'total_loss': loss}

        # 反向传播
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # 统计
        total_loss += loss.item()
        num_batches += 1

        # RMSE 计算
        if target_reg is not None and mask_reg is not None:
            valid_mask = mask_reg.bool()
            if valid_mask.any():
                pred_vals = prediction.squeeze(-1)[valid_mask]
                target_vals = target_reg.squeeze(-1)[valid_mask]
                squared_error = ((pred_vals - target_vals) ** 2).sum().item()
                total_squared_error += squared_error
                total_valid_values += valid_mask.sum().item()

        if (batch_idx + 1) % 10 == 0:
            elapsed = time.time() - start_time
            print(f"  Epoch {epoch} | Batch {batch_idx + 1}/{len(dataloader)} | Loss: {loss.item():.4f} | Time: {elapsed:.1f}s")

    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    rmse = math.sqrt(total_squared_error / total_valid_values) if total_valid_values > 0 else 0.0

    return avg_loss, rmse


def validate(model, dataloader, criterion, device):
    """验证模型"""
    model.eval()
    total_loss = 0.0
    total_squared_error = 0.0
    total_valid_values = 0
    num_batches = 0

    with torch.no_grad():
        for batch in dataloader:
            # 移动到设备
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device)

            # 前向传播
            outputs = model(batch)
            prediction = outputs['prediction']
            target_reg = batch.get('target_reg')
            mask_reg = batch.get('mask_reg')

            # 计算损失
            preds = {"reg": prediction}
            targets = {"target_reg": target_reg}
            masks = {"mask_reg": mask_reg} if mask_reg is not None else {}
            loss, _ = criterion(preds, targets, masks)
            total_loss += loss.item()
            num_batches += 1

            # RMSE 计算
            if target_reg is not None and mask_reg is not None:
                valid_mask = mask_reg.bool()
                if valid_mask.any():
                    pred_vals = prediction.squeeze(-1)[valid_mask]
                    target_vals = target_reg.squeeze(-1)[valid_mask]
                    squared_error = ((pred_vals - target_vals) ** 2).sum().item()
                    total_squared_error += squared_error
                    total_valid_values += valid_mask.sum().item()

    avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
    rmse = math.sqrt(total_squared_error / total_valid_values) if total_valid_values > 0 else 0.0

    return avg_loss, rmse


def train(config_path: str, output_dir: str | None = None):
    """主训练函数"""
    # 加载配置
    config = load_config(config_path)

    # 设置随机种子
    seed = config.get('control', {}).get('seed', 42)
    set_seed(seed)

    # 输出目录
    if output_dir is None:
        output_dir = config.get('checkpoint', {}).get('dir', 'output/default')
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 保存配置副本
    with open(output_path / 'model_config.json', 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    # 创建设备
    device = torch.device(config.get('train', {}).get('device', 'cuda') if torch.cuda.is_available() else 'cpu')

    # 创建数据模块
    data_module = create_data_module(config)
    data_module.setup()

    train_loader = data_module.train_dataloader()
    val_loader = data_module.val_dataloader()
    test_loader = data_module.test_dataloader()

    # 创建模型 (使用 V1 - dualtower1)
    model = create_model(config, device)

    print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Prediction mode: {model.cfg.prediction_mode}")
    if model.cfg.prediction_mode == 'tm_decoder_head':
        print(f"TM decoder input: {model.cfg.tm_decoder_input}")
        print(f"Use multiscale: {model.cfg.use_multiscale}")

    # 创建损失函数
    loss_cfg = LossConfig(**config.get('loss', {}))
    criterion = MultiTaskLoss(loss_cfg)

    # 创建优化器
    optimizer_cfg = config.get('optimizer', {})
    optimizer_name = optimizer_cfg.get('name', 'Adam')
    lr = optimizer_cfg.get('lr', 0.0001)
    weight_decay = optimizer_cfg.get('weight_decay', 0.01)

    if optimizer_name == 'Adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name == 'AdamW':
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"不支持的优化器: {optimizer_name}")

    # 学习率调度器
    scheduler_cfg = config.get('scheduler', {})
    if scheduler_cfg.get('name') == 'StepLR':
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=scheduler_cfg.get('step_size', 10),
            gamma=scheduler_cfg.get('gamma', 0.1)
        )
    else:
        scheduler = None

    # 训练配置
    train_cfg = config.get('train', {})
    epochs = train_cfg.get('epochs', 20)
    grad_clip = train_cfg.get('grad_clip', 1.0)
    early_stop = train_cfg.get('early_stop', True)
    patience = train_cfg.get('patience', 5)

    # 训练历史
    history = []
    best_val_rmse = float('inf')
    best_epoch = 0
    patience_counter = 0
    best_model_path = output_path / 'checkpoints' / 'best_model.pt'
    best_model_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n开始训练 | 设备: {device} | Epochs: {epochs}")
    print(f"早停: {early_stop} | 耐心: {patience}")
    print("=" * 60)

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        # 训练
        train_loss, train_rmse = train_epoch(model, train_loader, optimizer, criterion, device, epoch)

        # 验证
        val_loss, val_rmse = validate(model, val_loader, criterion, device)

        # 学习率调整
        if scheduler:
            scheduler.step()

        total_time = time.time() - start_time

        # 记录历史
        history.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'train_rmse': train_rmse,
            'val_loss': val_loss,
            'val_rmse': val_rmse,
            'lr': optimizer.param_groups[0]['lr'],
            'time': total_time,
        })

        # 打印进度
        print(f"Epoch {epoch}/{epochs} | Train Loss: {train_loss:.4f} | Train RMSE: {train_rmse:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val RMSE: {val_rmse:.4f} | Total: {total_time:.1f}s")

        # 保存最佳模型
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_epoch = epoch
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_rmse': best_val_rmse,
                'config': config,
            }, best_model_path)
            print(f"  → 保存最佳模型 (Val RMSE: {best_val_rmse:.4f})")
        else:
            patience_counter += 1
            print(f"  → 验证 RMSE 未改善: {patience_counter}/{patience}")

        # 早停检查
        if early_stop and patience_counter >= patience:
            print(f"\n⚠️  Early Stopping! 验证 RMSE 连续 {patience} 个 epoch 未改善")
            break

    total_train_time = time.time() - start_time

    # 加载最佳模型进行测试
    print(f"\n{'='*60}")
    print("加载最佳模型进行测试...")
    checkpoint = torch.load(best_model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])

    test_loss, test_rmse = validate(model, test_loader, criterion, device)
    print(f"Test Loss: {test_loss:.4f} | Test RMSE: {test_rmse:.4f}")

    # 保存预测结果
    print("保存预测结果...")
    save_prediction_artifacts(model, val_loader, device, output_path, 'best_model_val')
    save_prediction_artifacts(model, test_loader, device, output_path, 'best_model_test')

    # 保存训练历史
    with open(output_path / 'training_history.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['epoch', 'train_loss', 'train_rmse', 'val_loss', 'val_rmse', 'lr', 'time'])
        writer.writeheader()
        writer.writerows(history)

    with open(output_path / 'training_history.json', 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2)

    # 保存训练摘要
    summary = {
        'model': 'dual_tower_v1',
        'seed': seed,
        'status': 'early_stopped' if (early_stop and patience_counter >= patience) else 'completed',
        'early_stop': early_stop,
        'patience': patience,
        'best_epoch': best_epoch,
        'best_val_rmse': best_val_rmse,
        'final_train_loss': train_loss,
        'final_train_rmse': train_rmse,
        'final_val_loss': val_loss,
        'final_val_rmse': val_rmse,
        'test_loss': test_loss,
        'test_rmse': test_rmse,
        'total_time_sec': total_train_time,
        'model_settings': {
            'prediction_mode': model.cfg.prediction_mode,
            'tm_decoder_input': model.cfg.tm_decoder_input if hasattr(model.cfg, 'tm_decoder_input') else None,
            'use_multiscale': model.cfg.use_multiscale if hasattr(model.cfg, 'use_multiscale') else None,
        },
    }

    with open(output_path / 'training_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print("训练完成!")
    print(f"最佳验证 RMSE: {best_val_rmse:.4f} (Epoch {best_epoch})")
    print(f"测试 RMSE: {test_rmse:.4f}")
    print(f"总时间: {total_train_time:.1f}s")
    print(f"输出目录: {output_path}")
    print("=" * 60)

    return summary


if __name__ == "__main__":
    args = parse_args()
    train(args.config, args.output_dir)
