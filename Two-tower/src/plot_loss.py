#!/usr/bin/env python3
"""
训练Loss曲线绘制脚本
用法: python plot_loss.py [output_dir]
默认: /root/Smart-Home-Assistant-pushu/Two-tower/src/18ls
"""

import json
import matplotlib.pyplot as plt
import sys
from pathlib import Path

def plot_loss_curves(output_dir: str = "/root/Smart-Home-Assistant-pushu/Two-tower/src/18ls"):
    """绘制训练和验证loss曲线"""

    output_path = Path(output_dir)
    history_json = output_path / "training_history.json"

    if not history_json.exists():
        print(f"❌ 找不到训练历史文件: {history_json}")
        return

    # 加载数据
    with open(history_json, 'r') as f:
        data = json.load(f)

    epochs = data['epochs']

    # 提取数据
    train_losses = [e['train_loss'] for e in epochs]
    val_losses = [e['val_loss'] for e in epochs]
    lrs = [e['lr'] for e in epochs]
    epoch_nums = [e['epoch'] for e in epochs]

    # 创建图形
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 1. Train vs Validation Loss
    ax1 = axes[0]
    ax1.plot(epoch_nums, train_losses, 'b-', label='Train Loss', linewidth=2, marker='o', markersize=3)
    ax1.plot(epoch_nums, val_losses, 'r-', label='Validation Loss', linewidth=2, marker='s', markersize=3)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss (MSE)', fontsize=12)
    ax1.set_title('Train vs Validation Loss', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([1, len(epochs)])

    # 标记最佳点
    best_epoch = data.get('best_epoch', epochs[val_losses.index(min(val_losses))]['epoch'])
    best_val = min(val_losses)
    ax1.axvline(x=best_epoch, color='green', linestyle='--', alpha=0.7, label=f'Best Epoch {best_epoch}')
    ax1.scatter([best_epoch], [best_val], color='green', s=100, zorder=5, marker='*')

    # 2. Loss Ratio (Val/Train)
    ax2 = axes[1]
    ratios = [v/t if t > 0 else 0 for v, t in zip(val_losses, train_losses)]
    ax2.plot(epoch_nums, ratios, 'purple', linewidth=2, marker='^', markersize=3)
    ax2.axhline(y=1.0, color='red', linestyle='--', alpha=0.7, label='Overfitting Line')
    ax2.fill_between(epoch_nums, 1.0, ratios, where=[r > 1.0 for r in ratios], alpha=0.3, color='red', label='Overfitting')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Val/Train Ratio', fontsize=12)
    ax2.set_title('Overfitting Detection', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([1, len(epochs)])

    # 3. Learning Rate
    ax3 = axes[2]
    ax3.plot(epoch_nums, lrs, 'orange', linewidth=2, marker='d', markersize=3)
    ax3.set_xlabel('Epoch', fontsize=12)
    ax3.set_ylabel('Learning Rate', fontsize=12)
    ax3.set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    ax3.set_yscale('log')
    ax3.set_xlim([1, len(epochs)])

    plt.tight_layout()

    # 保存图形
    output_file = output_path / "loss_curves.png"
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✅ Loss曲线已保存: {output_file}")

    # 打印训练摘要
    print("\n" + "="*60)
    print("📊 训练摘要")
    print("="*60)
    print(f"总训练轮数: {len(epochs)}")
    print(f"最佳验证损失: {best_val:.6f} (Epoch {best_epoch})")
    print(f"最终训练损失: {train_losses[-1]:.6f}")
    print(f"最终验证损失: {val_losses[-1]:.6f}")
    print(f"过拟合比率: {ratios[-1]:.2f}")
    print(f"总训练时间: {epochs[-1]['total_time_sec']/3600:.2f} 小时")
    print("="*60)

    # 保存摘要到文件
    summary_file = output_path / "loss_summary.txt"
    with open(summary_file, 'w') as f:
        f.write("Training Loss Curve Summary\n")
        f.write("="*50 + "\n\n")
        f.write(f"Total Epochs: {len(epochs)}\n")
        f.write(f"Best Val Loss: {best_val:.6f} (Epoch {best_epoch})\n")
        f.write(f"Final Train Loss: {train_losses[-1]:.6f}\n")
        f.write(f"Final Val Loss: {val_losses[-1]:.6f}\n")
        f.write(f"Overfitting Ratio (Val/Train): {ratios[-1]:.2f}\n")
        f.write(f"Total Training Time: {epochs[-1]['total_time_sec']/3600:.2f} hours\n\n")
        f.write("Loss Curve saved to: loss_curves.png\n")
    print(f"📄 摘要已保存: {summary_file}")

    plt.show()

if __name__ == "__main__":
    output_dir = sys.argv[1] if len(sys.argv) > 1 else "/root/Smart-Home-Assistant-pushu/Two-tower/src/18ls"
    plot_loss_curves(output_dir)
