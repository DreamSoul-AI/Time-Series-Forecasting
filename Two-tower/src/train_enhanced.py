"""
Dual-Tower 增强版模型训练脚本
支持序列级别混合层
"""

import os
import sys
import time
import json
import csv
import datetime
import torch
import yaml
import numpy as np
from pathlib import Path
from collections import defaultdict

# 添加 src 路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from casas import (
    CasasDataConfig,
    CasasDataModule,
    QueryConfig,
    apply_task_config,
    DualTowerModel,
    DualTowerConfig,
    MultiTaskLoss,
    LossConfig,
    casas_collate_fn,
)


def load_config(config_path: str) -> dict:
    """加载 YAML 配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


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
        context_sensors=qc.get('context_sensors', None),
        query_sensors=qc.get('query_sensors', None),
        context_per_device_cap=qc.get('context_per_device_cap', None),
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

    # 使用不同的变量名避免与类名冲突
    CasasDataConfig_obj = CasasDataConfig(
        data_dir=data_cfg.get('data_dir', 'data'),
        train_csv=data_cfg.get('train_csv', 'train.csv'),
        val_csv=data_cfg.get('val_csv', 'val.csv'),
        test_csv=data_cfg.get('test_csv', 'test.csv'),
        batch_size=data_cfg.get('batch_size', 64),
        num_workers=data_cfg.get('num_workers', 2),
        pin_memory=data_cfg.get('pin_memory', True)
    )

    return CasasDataModule(CasasDataConfig_obj, query_cfg)


def create_model(cfg: dict, device: torch.device) -> DualTowerModel:
    """创建模型"""
    mcfg = cfg.get('model', {})

    # 从配置创建 DualTowerConfig
    model_config = DualTowerConfig(
        num_sensors=mcfg.get('num_sensors', 16),
        d_model=mcfg.get('d_model', 64),
        pred_len=mcfg.get('pred_len', 96),
        dropout=mcfg.get('dropout', 0.15),
        attention_heads=mcfg.get('attention_heads', 4),
        # TimeMixer PDM 参数
        context_layers=mcfg.get('context_layers', 2),
        context_max_len=mcfg.get('context_max_len', 256),
        down_sampling_window=mcfg.get('down_sampling_window', 2),
        down_sampling_layers=mcfg.get('down_sampling_layers', 3),
        moving_avg=mcfg.get('moving_avg', 25),
        channel_independence=mcfg.get('channel_independence', True),
        # 新增：序列级别混合参数
        enable_seq_mixing=mcfg.get('enable_seq_mixing', False),
        seq_mixing_layers=mcfg.get('seq_mixing_layers', 3),
        # RFF 参数
        rff_dim=mcfg.get('rff_dim', 16),
        rff_scale=mcfg.get('rff_scale', 0.01),
        # Query MLP 参数
        query_mlp_layers=mcfg.get('query_mlp_layers', 2),
        query_mlp_hidden=mcfg.get('query_mlp_hidden', 64),
        context_backbone=mcfg.get('context_backbone', 'legacy'),
        device=str(device)
    )

    model = DualTowerModel(model_config)
    return model.to(device)


def create_criterion(cfg: dict):
    """创建损失函数"""
    loss_cfg = cfg.get('loss', {})
    return MultiTaskLoss(LossConfig(
        binary_weight=loss_cfg.get('binary_weight', 0.0),
        count_weight=loss_cfg.get('count_weight', 0.0),
        tte_weight=loss_cfg.get('tte_weight', 0.0),
        reg_weight=loss_cfg.get('reg_weight', 1.0),
        use_uncertainty=loss_cfg.get('use_uncertainty', False),
        regression_type=loss_cfg.get('regression_type', 'mae'),
    ))


def train_epoch(model, loader, device, criterion, epoch, log_interval):
    """训练一个 epoch"""
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch_idx, batch in enumerate(loader):
        # 移动到设备
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(device)

        # 前向传播
        outputs = model(batch)
        prediction = outputs['prediction']  # [B, N, 1]
        target_reg = batch.get('target_reg')  # [B, N, 1]
        mask_reg = batch.get('mask_reg')

        # 计算损失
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
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

        if (batch_idx + 1) % log_interval == 0:
            print(f"   Batch {batch_idx + 1}/{len(loader)} | Loss: {loss.item():.4f}")

    return total_loss / max(num_batches, 1)


def validate(model, loader, device, criterion):
    """验证"""
    model.eval()
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for batch in loader:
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

    return total_loss / max(num_batches, 1)


def save_checkpoint(model, optimizer, scheduler, epoch, val_loss, best_val_loss, output_dir):
    """保存检查点"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'val_loss': val_loss,
        'best_val_loss': best_val_loss
    }
    checkpoint_path = output_dir / 'checkpoint.pt'
    torch.save(checkpoint, checkpoint_path)


def main():
    # 默认使用增强版配置
    config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'config_dual_tower_enhanced.yml')

    # 检查命令行参数
    if len(sys.argv) > 1:
        config_path = sys.argv[1]

    cfg = load_config(config_path)

    print("=" * 60)
    print("Dual-Tower 增强版模型训练")
    print("=" * 60)
    print(f"配置: {config_path}")
    print(f"序列混合: {cfg['model'].get('enable_seq_mixing', False)}")
    print(f"d_model: {cfg['model'].get('d_model', 64)}")
    print(f"context_layers: {cfg['model'].get('context_layers', 2)}")
    print(f"预测长度: {cfg['model']['pred_len']} 步 (24小时)")
    print(f"历史长度: {cfg['model']['context_max_len']} 步 (3天)")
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

    # 创建模型
    print("\n创建模型...")
    model = create_model(cfg, device)

    # 统计参数数量
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"参数数量: {num_params:,}")

    # 创建损失函数
    print("创建损失函数...")
    criterion = create_criterion(cfg)

    # 创建优化器
    opt_cfg = cfg.get('optimizer', {})
    global optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=opt_cfg.get('lr', 0.001),
        weight_decay=opt_cfg.get('weight_decay', 0.0)
    )

    # 创建学习率调度器
    sched_cfg = cfg.get('scheduler', {})
    scheduler = None
    if sched_cfg.get('name') == 'StepLR':
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=sched_cfg.get('step_size', 10),
            gamma=sched_cfg.get('gamma', 0.1)
        )

    # 训练配置
    train_cfg = cfg.get('train', {})
    epochs = train_cfg.get('epochs', 20)
    log_interval = train_cfg.get('log_interval', 10)
    val_interval = train_cfg.get('val_interval', 100)
    early_stop = train_cfg.get('early_stop', False)
    patience = train_cfg.get('patience', 5)

    # 创建输出目录
    output_dir = Path('/root/Smart-Home-Assistant-pushu/Two-tower/src/18ls_enhanced')
    output_dir.mkdir(parents=True, exist_ok=True)

    # 保存配置
    config_copy = output_dir / 'config_used.yml'
    with open(config_copy, 'w') as f:
        yaml.dump(cfg, f)

    # 训练历史
    history = {
        'epochs': [],
        'train_losses': [],
        'val_losses': [],
        'lrs': []
    }

    best_val_loss = float('inf')
    patience_counter = 0

    print("\n" + "=" * 60)
    print("开始训练...")
    print("=" * 60)
    print(f"输出目录: {output_dir}")
    print("=" * 60)

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()

        # 训练
        train_loss = train_epoch(model, train_loader, device, criterion, epoch, log_interval)

        # 学习率调度
        if scheduler:
            scheduler.step()

        current_lr = optimizer.param_groups[0]['lr']

        # 验证
        val_loss = validate(model, val_loader, device, criterion)

        epoch_time = time.time() - epoch_start
        total_time = time.time() - start_time

        # 记录历史
        history['epochs'].append(epoch)
        history['train_losses'].append(train_loss)
        history['val_losses'].append(val_loss)
        history['lrs'].append(current_lr)

        print(f"Epoch {epoch}/{epochs} | Train: {train_loss:.4f} | Val: {val_loss:.4f} | LR: {current_lr:.1e} | Time: {epoch_time:.1f}s | Total: {total_time/3600:.2f}h")

        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0

            # 保存最佳模型
            model_config_path = output_dir / "model_config.json"
            with open(model_config_path, 'w') as f:
                json.dump({
                    'd_model': cfg.get('model', {}).get('d_model', 64),
                    'num_sensors': cfg.get('model', {}).get('num_sensors', 16),
                    'pred_len': cfg.get('model', {}).get('pred_len', 288),
                    'context_layers': cfg.get('model', {}).get('context_layers', 2),
                    'rff_dim': cfg.get('model', {}).get('rff_dim', 16),
                    'interaction_type': 'cross_attention',
                    'total_params': num_params
                }, f, indent=2)

            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss
            }
            torch.save(checkpoint, output_dir / 'best_model.pt')
            print(f"  💾 保存最佳模型 (Val Loss: {val_loss:.6f})")
        else:
            patience_counter += 1
            if early_stop and patience_counter >= patience:
                print(f"\n⚠️  Early Stopping! 验证损失连续 {patience} 个 epoch 未改善")
                break

    # 保存训练历史
    history_csv = output_dir / 'training_history.csv'
    with open(history_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'train_loss', 'val_loss', 'lr', 'epoch_time_sec', 'total_time_sec'])
        for i, epoch in enumerate(history['epochs']):
            writer.writerow([
                epoch,
                history['train_losses'][i],
                history['val_losses'][i],
                history['lrs'][i],
                (time.time() - start_time) / len(history['epochs']) if i == 0 else 0,
                time.time() - start_time
            ])

    # 训练摘要
    summary = {
        'status': 'completed' if patience_counter < patience else 'early_stopped',
        'early_stop': early_stop,
        'patience': patience,
        'end_time': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'total_epochs': epochs,
        'actual_epochs': len(history['epochs']),
        'best_val_loss': best_val_loss,
        'final_train_loss': history['train_losses'][-1] if history['train_losses'] else None,
        'final_val_loss': history['val_losses'][-1] if history['val_losses'] else None,
        'total_time_sec': time.time() - start_time,
        'best_epoch': history['epochs'][history['val_losses'].index(best_val_loss)] if best_val_loss in history['val_losses'] else None,
        'output_files': {
            'history_csv': str(history_csv),
            'model_config': str(model_config_path),
            'checkpoints': str(output_dir / 'best_model.pt')
        }
    }

    summary_path = output_dir / 'training_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("训练完成!")
    print("=" * 60)
    print(f"最佳验证损失: {best_val_loss:.6f}")
    print(f"最佳 Epoch: {summary['best_epoch']}")
    print(f"实际训练轮数: {summary['actual_epochs']}")
    print(f"总训练时间: {summary['total_time_sec']/3600:.2f} 小时")
    print(f"输出目录: {output_dir}")
    print("=" * 60)


if __name__ == '__main__':
    main()
