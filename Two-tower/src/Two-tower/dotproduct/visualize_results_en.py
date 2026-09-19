#!/usr/bin/env python3
"""
Visualize Dual-Tower Model Training Results
"""
import json
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# 读取训练历史
with open('/dkucc/home/sp656/Smart-Home-Assistant-pushu/Two-tower/src/Two-tower/dotproduct/training_history.json', 'r') as f:
    history = json.load(f)

epochs = [e['epoch'] for e in history['epochs']]
train_losses = [e['train_loss'] for e in history['epochs']]
val_losses = [e['val_loss'] for e in history['epochs']]
lrs = [e['lr'] for e in history['epochs']]
times = [e['total_time_sec']/3600 for e in history['epochs']]

# 读取训练摘要
with open('/dkucc/home/sp656/Smart-Home-Assistant-pushu/Two-tower/src/Two-tower/dotproduct/training_summary.json', 'r') as f:
    summary = json.load(f)

# 创建图表
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(f"Dual-Tower Model Training Results (Dot Product)\n"
             f"Best Val Loss: {summary['best_val_loss']:.4f} (Epoch {summary['best_epoch']}) | "
             f"Total Time: {summary['total_time_sec']/3600:.1f} hours", 
             fontsize=14, fontweight='bold')

# 1. 训练/验证损失曲线
ax1 = axes[0, 0]
ax1.plot(epochs, train_losses, 'b-', linewidth=2, label='Train Loss', marker='o', markersize=3)
ax1.plot(epochs, val_losses, 'r-', linewidth=2, label='Val Loss', marker='s', markersize=3)
ax1.axhline(y=summary['best_val_loss'], color='r', linestyle='--', alpha=0.5, 
            label=f'Best Val: {summary["best_val_loss"]:.4f}')
best_epoch = summary['best_epoch']
ax1.axvline(x=best_epoch, color='g', linestyle='--', alpha=0.5, 
            label=f'Best Epoch: {best_epoch}')
ax1.set_xlabel('Epoch', fontsize=12)
ax1.set_ylabel('Loss (MSE)', fontsize=12)
ax1.set_title('Training vs Validation Loss', fontsize=13)
ax1.legend(loc='upper right')
ax1.grid(True, alpha=0.3)
ax1.set_xlim([1, 50])
ax1.fill_between(epochs, train_losses, val_losses, alpha=0.2, color='red', label='Overfitting Gap')

# 2. 学习率曲线
ax2 = axes[0, 1]
ax2.plot(epochs, lrs, 'g-', linewidth=2, marker='o', markersize=3)
ax2.set_xlabel('Epoch', fontsize=12)
ax2.set_ylabel('Learning Rate', fontsize=12)
ax2.set_title('Learning Rate Schedule', fontsize=13)
ax2.set_yscale('log')
ax2.grid(True, alpha=0.3)
ax2.set_xlim([1, 50])

# 3. 训练时间曲线
ax3 = axes[1, 0]
ax3.plot(epochs, times, 'purple', linewidth=2, marker='o', markersize=3)
ax3.set_xlabel('Epoch', fontsize=12)
ax3.set_ylabel('Total Time (Hours)', fontsize=12)
ax3.set_title('Cumulative Training Time', fontsize=13)
ax3.grid(True, alpha=0.3)
ax3.set_xlim([1, 50])

# 4. 损失差距 (过拟合指标)
ax4 = axes[1, 1]
gap = [v - t for t, v in zip(train_losses, val_losses)]
ax4.fill_between(epochs, 0, gap, alpha=0.4, color='orange')
ax4.plot(epochs, gap, 'orange', linewidth=2, marker='o', markersize=3)
ax4.set_xlabel('Epoch', fontsize=12)
ax4.set_ylabel('Val Loss - Train Loss', fontsize=12)
ax4.set_title('Overfitting Gap (Val - Train)', fontsize=13)
ax4.axhline(y=0, color='green', linestyle='--', alpha=0.7, label='No Overfitting')
ax4.grid(True, alpha=0.3)
ax4.set_xlim([1, 50])

plt.tight_layout()
plt.savefig('/dkucc/home/sp656/Smart-Home-Assistant-pushu/Two-tower/src/Two-tower/dotproduct/training_results.png', 
            dpi=150, bbox_inches='tight')
print(f"Chart saved: /dkucc/home/sp656/Smart-Home-Assistant-pushu/Two-tower/src/Two-tower/dotproduct/training_results.png")

# 打印详细统计
print("\n" + "="*60)
print("Training Results Summary")
print("="*60)
print(f"Total Epochs: {summary['total_epochs']}")
print(f"Total Training Time: {summary['total_time_sec']/3600:.2f} hours")
print(f"\n[Best Model]")
print(f"  - Epoch: {summary['best_epoch']}")
print(f"  - Val Loss: {summary['best_val_loss']:.4f}")
print(f"\n[Final Model]")
print(f"  - Train Loss: {summary['final_train_loss']:.4f}")
print(f"  - Val Loss: {summary['final_val_loss']:.4f}")
print(f"  - Overfitting Gap: {summary['final_val_loss'] - summary['final_train_loss']:.4f}")
print("="*60)
